"""Measure MD graph work on a single frame prepared by frames.py."""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

import pepf3
from pepf3.inference.md import dynamic_csr
from pepf3.md.initial import initialize_preprocessing
from pepf3.md.spatial import spatial_plan


def measure(label, fn, x):
    fn = jax.jit(fn)
    result = jax.block_until_ready(fn(x))
    for _ in range(3):
        jax.block_until_ready(fn(x))
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(10):
            value = fn(x)
        jax.block_until_ready(value)
        samples.append((time.perf_counter() - start) * 100)
    print(label, "ms", np.median(samples))
    return result


def reference(graph, n):
    def rows(key):
        counts = jnp.bincount(key, length=n + 1)
        return jnp.concatenate(
            (jnp.zeros(1, jnp.int32), jnp.cumsum(counts[:n]))
        ), jnp.argsort(key, stable=True)

    return *rows(graph["edge_src"]), *rows(graph["edge_dst"])


def pairs(y, name, suffix=""):
    graph = y[name]
    src, dst = (np.asarray(graph[k + suffix]) for k in ("edge_src", "edge_dst"))
    n = len(y["species"])
    valid = src < n
    assert not bool(graph["overflow"])
    assert np.all(valid == (dst < n))
    ids = src[valid].astype(np.int64) * n + dst[valid]
    if name == "graph":
        shifts = np.asarray(graph["pbc_shifts" + suffix])[valid]
    else:
        shifts = np.asarray(y["graph"]["pbc_shifts"])[
            np.asarray(graph["filter_indices"])[valid]
        ]
    order = np.argsort(ids)
    return ids[order], shifts[order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("frame")
    parser.add_argument("--check-forces", action="store_true")
    parser.add_argument("--skip-dense", action="store_true")
    args = parser.parse_args()
    model = pepf3.load(args.model)
    raw = dict(np.load(args.frame))
    n = len(raw["species"])
    raw["cells"] = raw["cells"][None]
    raw["reciprocal_cells"] = np.linalg.inv(raw["cells"])
    raw["flags"] = {"minimum_image": None}
    state, x = initialize_preprocessing(
        {"nblist_skin": 2.0, "nblist_mult_size": 1.1}, model, raw, {}
    )
    prep = model.preprocessing
    plan = spatial_plan(None, prep.layers, x, 2.0)
    if plan is None:
        raise ValueError("frame does not support single-device cell lists")
    print(n, plan.grid, plan.initial_capacity)
    x = jax.device_put(x)
    updated = measure("update_skin", prep.update_skin, x)
    update = prep.update_skin
    if args.check_forces:
        from pepf3.inference import ops  # noqa: F401
        from pepf3.inference.md import fused_skin

        box = raw["cells"][0]
        diagonal = np.array_equal(box, np.diag(np.diag(box)))

        def update(z):
            return fused_skin(z, diagonal)

        fused = measure("fused_skin", update, x)
        for name, extra in (("graph", "pbc_shifts"), ("graph_embed", "filter_indices")):
            for key in ("edge_src", "edge_dst", "overflow", extra):
                np.testing.assert_array_equal(fused[name][key], updated[name][key])
            np.testing.assert_allclose(
                fused[name]["d12"], updated[name]["d12"], atol=1e-5
            )
    spatial = measure(
        "cell_rebuild_with_update",
        lambda z: update(plan.rebuild(z, plan.initial_capacity)),
        x,
    )
    for name in ("graph", "graph_embed"):
        graph = updated[name]
        print(name, len(graph["edge_src"]))
        measure("original_csr", lambda g: reference(g, n), graph)
        measure(
            "new_csr",
            lambda g, key=name: dynamic_csr(
                g, n, layout="root" if key == "graph" else "filtered"
            ),
            graph,
        )
    dense = (
        x
        if args.skip_dense
        else measure("dense_rebuild", lambda z: prep.process(state, z), x)
    )
    for name, suffix in [("graph", "_skin"), ("graph", ""), ("graph_embed", "")]:
        a, b = pairs(spatial, name, suffix)
        c, d = pairs(dense, name, suffix)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        print("verified", name + suffix, len(a))
    if args.check_forces:
        from bench import error, validate

        from pepf3.inference.md import md_gradient

        fn = md_gradient(model, x, "cuda", eligible=True)
        e, grad, _ = fn(model.variables, spatial)
        reference_ef = jax.jit(lambda v, y: model._energy_and_forces(v, y)[:2])
        metrics = error(reference_ef(model.variables, dense), (e, -grad["coordinates"]))
        print("E+F", metrics)
        validate(metrics)


if __name__ == "__main__":
    main()
