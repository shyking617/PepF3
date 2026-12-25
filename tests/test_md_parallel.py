"""Single-trajectory sharding checks, including on hosts with only one GPU."""

import os
from pathlib import Path
import subprocess
import sys

import jax
import numpy as np
import pytest

from pepf3.md.dynamic import _configure_devices
from pepf3.md.integrate import initialize_dynamics
from pepf3.md.utils import us
from pepf3.utils.input_parser import parse_input


def test_device_selection(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr(jax, "local_devices", lambda backend: [0, 1])
    monkeypatch.setattr(jax.config, "update", lambda *args: None)
    assert _configure_devices("gpu:all") == ("gpu", [0, 1])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3"
    path = tmp_path / "input.fnl"
    path.write_text("device cuda:1,0\n")
    assert _configure_devices(parse_input(path)["device"]) == ("gpu", [0, 1])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,0"
    assert _configure_devices("cuda:1") == ("gpu", [0])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    with pytest.raises(ValueError, match="distinct"):
        _configure_devices("cuda:1,1")
    with pytest.raises(ValueError, match="only 2"):
        _configure_devices("cuda:0,1,2")


def _compare_trajectories():
    examples = Path(__file__).resolve().parent / "fixtures"
    config = parse_input(examples / "watertiny/input.fnl", us=us)
    config["xyz_input/file"] = str(examples / "watertiny/watertiny.xyz")
    config["model_file"] = os.environ["TEST_WATER_MODEL"]
    config.update(estimate_pressure=True, nblist_stride=4, nblist_mult_size=1.25)
    rng = jax.random.PRNGKey(42)
    devices = jax.local_devices()
    assert len(devices) >= 2

    def trajectory(mesh_devices):
        step, _, _, state, conf, system = initialize_dynamics(
            config, "float32", rng, devices=mesh_devices, output_keys=("atomic_energies",)
        )
        assert system["coordinates"].shape == (81, 3)
        yield system
        # Full rebuild, skin reuse, then a forced rebuild as after box wrapping.
        for i in range(1, 4):
            state, system, conf, out = step(i, state, system, conf, force_preprocess=i == 3)
            assert set(out) == {"atomic_energies"}
            assert state["nblist_countdown"] == (3, 2, 3)[i - 1]
            yield system

    for single, multi in zip(trajectory(None), trajectory(devices), strict=True):
        for key in ("epot", "forces", "virial", "coordinates", "vel"):
            value = multi[key]
            assert len(value.addressable_shards) == len(devices)
            for shard in value.addressable_shards:
                np.testing.assert_array_equal(shard.data, value)
            np.testing.assert_allclose(value, single[key], rtol=2e-4, atol=2e-3, err_msg=key)


def test_local_block_indices():
    from pepf3.md.parallel import _local_indices

    # Three shards of width two. Shard 1 has no atoms in this block.
    indices = np.array([0, 1, 4, 5, 5], dtype=np.int32)
    result = _local_indices(indices, natoms=5, count=3)
    np.testing.assert_array_equal(result, [0, 1, 2, 2, 0, 2])


def _compare_percet():
    """Uneven atom split, an empty local block, periodic images and padding."""
    from pepf3 import Potential
    from pepf3.md.parallel import GraphParallelism

    positions = np.array([[0., 0., 0.], [1.1, 0., 0.], [0., 1., 0.],
                          [9.1, 0., 0.], [0.5, 2.6, 0.1]], np.float32)
    cell = np.eye(3, dtype=np.float32)[None] * 10
    raw = dict(coordinates=positions, species=np.array([1, 1, 1, 8, 1], np.int32),
               cells=cell, reciprocal_cells=np.linalg.inv(cell), total_charge=np.float32(0),
               natoms=np.array([5], np.int32), batch_index=np.zeros(5, np.int32),
               flags={"minimum_image": None})
    model = Potential(
        4., modules={
            "embedding": dict(module_name="PERCET", graph_key="short", graph_lode="graph",
                              block_index_key="block_index", dim=8, att_dim=4, scal_heads=2,
                              tens_heads=2, lmax=2, lmax_lode=1, edge_dim=4, update_hidden=[8]),
            "energy": dict(module_name="NEURAL_NET", input_key="embedding", neurons=[1]),
        },
        preprocessing={
            "short": dict(module_name="GRAPH_FILTER", graph_key="short", parent_graph="graph", cutoff=2.2),
            "blocks": dict(module_name="BLOCK_INDEXER"),
        },
        energy_terms=["energy"], example_data=raw, rng_key=jax.random.PRNGKey(123),
    )
    _, data = model.preprocessing(model.preproc_state, raw)
    plan = GraphParallelism(jax.local_devices(), model._graphs_properties)
    flags = {**data["flags"], "recompute_species_index": None}
    plan.prepare_atoms(model, {**data, "flags": flags})
    assert plan.atom_plan is None
    plan.prepare_atoms(model, data)
    assert plan.atom_plan is not None
    grad = model.get_gradient_function("coordinates", "strain", jit=False, variables_as_input=True)

    def evaluate(x, parallel):
        if parallel:
            e, de, out = plan.evaluate(grad, model.variables, x)
        else:
            e, de, out = grad(model.variables, x)
        return e, de["coordinates"], de["strain"], out["embedding"], out["short"]["vec"]

    ref = jax.jit(lambda x: evaluate(x, False))
    dist = jax.jit(lambda x: evaluate(x, True), out_shardings=plan.replicated)
    for delta in (0., 0.03):
        coords = positions.copy()
        coords[0, 1] += delta
        x = {**data, "coordinates": coords}
        expected = ref(x)
        actual = dist(jax.device_put(x, plan.replicated))
        for a, b in zip(actual, expected, strict=True):
            assert np.isfinite(a).all()
            np.testing.assert_allclose(a, b, rtol=2e-4, atol=2e-5)


def test_md_two_devices(tmp_path, water_model):
    # Device count has to be set before any other test initializes the backend.
    env = dict(os.environ, TEST_WATER_MODEL=str(water_model), JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="2")
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, str(Path(__file__).resolve())], cwd=tmp_path,
                   env=env, check=True)


if __name__ == "__main__":
    with jax.default_matmul_precision("highest"):
        _compare_trajectories()
        _compare_percet()
