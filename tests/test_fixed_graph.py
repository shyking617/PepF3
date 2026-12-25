import jax
import numpy as np
import pytest

import pepf3


def test_fixed_graph_fallback(water_model):
    model = pepf3.load(water_model)
    x = model.preprocess(
        species=np.array([8, 1, 1], np.int32),
        coordinates=np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], np.float32),
        natoms=np.array([3], np.int32),
        batch_index=np.zeros(3, np.int32),
    )
    run = model.prepare_inference(x)
    assert run.backend == "jax"
    with pytest.raises(ValueError):
        model.prepare_inference(x, backend="cuda")
    with pytest.raises(ValueError):
        run.energy_and_forces(x["coordinates"][:2])
    with pytest.raises(ValueError):
        model.prepare_inference(dict(x, _fast_lr=None))
    with pytest.raises(TypeError):
        jax.jit(run.energy_and_forces)(x["coordinates"])
    for scale in (1.0, 1.01):
        coords = x["coordinates"] * scale
        with jax.default_matmul_precision("highest"):
            expected = model._energy_and_forces(model.variables, dict(x, coordinates=coords))
        for a, b in zip(expected[:2], run.energy_and_forces(coords)):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1.0e-6)


@pytest.mark.parametrize("name", ["small", "m"])
def test_native_boundaries(name):
    """Exercise padded edges, both switches, and a periodic image on the real models."""
    from pathlib import Path

    filename = Path("models") / f"pepf3-{name}.model"
    if not filename.exists() or "A100" not in jax.devices()[0].device_kind:
        pytest.skip("local weights and A100 required")
    model = pepf3.load(filename)
    xyz = np.array([[0, 0, 0], [1.75, 0, 0], [0, 3.5, 0], [0, 0, 7.5], [19, 0, 0], [4, 2, 1]], "f")
    n = len(xyz)
    x = model.preprocess(
        species=np.array([8, 1, 1, 8, 1, 1], "i"),
        coordinates=xyz,
        natoms=np.array([n], "i"),
        batch_index=np.zeros(n, "i"),
        task=np.zeros(n, "i"),
        fidelity=np.zeros(n, "i"),
        total_charge=np.zeros(1, "f"),
        cells=np.eye(3, dtype="f") * 20,
        flags={"minimum_image": None},
    )
    ref = model.prepare_inference(x, "jax")
    run = model.prepare_inference(x, "cuda")
    for shift in (0.0, 1.0e-5):
        y = xyz.copy()
        y[1, 0] += shift
        e, f = ref.energy_and_forces(y)
        ee, ff = run.energy_and_forces(y)
        assert float(abs(e - ee).max()) * 1000 / n <= 0.001
        df = np.abs(np.asarray(f) - np.asarray(ff)) * 1000
        assert df.mean() <= 0.003 and np.percentile(df, 99) <= 0.015 and df.max() <= 0.05
