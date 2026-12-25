"""Exercise the actual halo collective even on a CPU-only host."""

import os
from pathlib import Path
import subprocess
import sys


def test_spatial_four_devices(tmp_path):
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4")
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, str(Path(__file__).resolve())], cwd=tmp_path,
                   env=env, check=True)


def _compare():
    import jax
    import numpy as np
    from flax.core import FrozenDict

    from pepf3.md.parallel import GraphParallelism
    from pepf3.md.spatial import spatial_plan
    from pepf3.models.preprocessing import GraphGenerator, GraphFilter, PreprocessingChain

    n = 2501
    cell = np.diag(np.array([24, 25, 26], np.float32))[None]
    coords = np.random.default_rng(42).uniform(-2, 2, (n, 3)).astype(np.float32) @ cell[0]
    # Periodic corner and the boundary between two slabs.
    coords[:4] = [[0, 0, 0], [23.9, 24.9, 25.9], [1, 2, 6.4], [1, 2, 6.6]]
    raw = dict(coordinates=coords, natoms=np.array([n], np.int32), cells=cell,
               species=np.ones(n, np.int32), reciprocal_cells=np.linalg.inv(cell),
               batch_index=np.zeros(n, np.int32), flags={"minimum_image": None})
    root = GraphGenerator(2.)
    layers = (root, GraphFilter(cutoff=1., graph_key="short", parent_graph="graph"))
    chain = PreprocessingChain(layers)
    state = FrozenDict(check_input=False, layers_state=(dict(nblist_skin=1.), {}))
    state, ref = chain(state, raw)
    parallel = GraphParallelism(jax.devices(), ["graph", "short"])
    plan = spatial_plan(parallel, layers, ref, 1.)
    assert plan.grid == (8, 8, 8)
    assert spatial_plan(parallel, layers, ref, 0.) is None
    assert spatial_plan(parallel, layers, dict(ref, flags={}), 1.) is None
    assert spatial_plan(parallel, layers, ref, 10.) is None

    def pairs(data, key, suffix=""):
        graph = data[key]
        src, dst = (np.asarray(graph[field + suffix]) for field in ("edge_src", "edge_dst"))
        if key == "short":
            parent = data["graph"]
            indices = graph["filter_indices"][src < n]
            np.testing.assert_array_equal(parent["edge_src"][indices], src[src < n])
            shifts = parent["pbc_shifts"][indices]
        else:
            shifts = graph["pbc_shifts" + suffix][src < n]
        return sorted(zip(src[src < n], dst[src < n], map(tuple, np.asarray(shifts)), strict=True))

    arg = jax.device_put(ref, parallel.replicated)
    rebuild = jax.jit(lambda x, cap: chain.update_skin(plan.rebuild(x, cap)), static_argnums=1)
    cap = plan.capacity(ref)
    actual = rebuild(arg, cap)
    assert not actual["graph"]["overflow"]
    for key, suffix in (("graph", "_skin"), ("graph", ""), ("short", "")):
        assert pairs(actual, key, suffix) == pairs(ref, key, suffix)
    for shard in actual["graph"]["edge_src_skin"].addressable_shards:
        np.testing.assert_array_equal(shard.data, actual["graph"]["edge_src_skin"])

    # A skew cell requires reciprocal face heights for bin counts and the
    # full cell matrix for distance checks. Include a wrapped corner pair.
    tilted = np.array([[[32, 0, 0], [0, 32, 0], [16, 16, 24.5]]], np.float32)
    skew_coords = coords @ np.linalg.inv(cell[0]) @ tilted[0]
    skew_coords[1] = tilted[0].sum(axis=0) - 0.1
    skew = dict(raw, cells=tilted, coordinates=skew_coords,
                reciprocal_cells=np.linalg.inv(tilted))
    _, dense = chain(state, skew)
    slabs = spatial_plan(parallel, layers, dense, 1.)
    assert slabs is not None and not slabs.diagonal
    assert max(slabs.grid) <= 9
    distributed = jax.device_put(dense, parallel.replicated)
    actual = jax.jit(lambda x: chain.update_skin(
        slabs.rebuild(x, slabs.initial_capacity)))(distributed)
    assert not actual["graph"]["overflow"]
    for key, suffix in (("graph", "_skin"), ("graph", ""), ("short", "")):
        assert pairs(actual, key, suffix) == pairs(dense, key, suffix)

    # On one device no sharding collective is needed, even with a tilted cell.
    for expected in (ref, dense):
        single = spatial_plan(None, layers, expected, 1.)
        def local_rebuild(x, capacity, plan=single):
            return chain.update_skin(plan.rebuild(x, capacity))
        local = jax.jit(local_rebuild, static_argnums=1)
        actual = local(expected, single.initial_capacity)
        for key, suffix in (("graph", "_skin"), ("graph", ""), ("short", "")):
            assert pairs(actual, key, suffix) == pairs(expected, key, suffix)
        bad = local(expected, 1)
        assert bad["graph"]["overflow"]
        _, _, recovered, overflow = chain.check_reallocate(state, bad)
        assert overflow
        assert pairs(recovered, "graph", "_skin") == pairs(expected, "graph", "_skin")

    # Neither a crowded bin nor an undersized global buffer may silently truncate.
    tiny = dict(arg, graph=dict(arg["graph"], edge_src_skin=arg["graph"]["edge_src_skin"][:10]))
    for bad in (rebuild(arg, 1), rebuild(tiny, cap)):
        assert bad["graph"]["overflow"]
        _, _, recovered, overflow = chain.check_reallocate(state, bad)
        assert overflow
        assert pairs(recovered, "graph", "_skin") == pairs(ref, "graph", "_skin")


if __name__ == "__main__":
    _compare()
