"""Measure one complete mean energy and force evaluation on a cubic fixed graph."""

import argparse
import gzip
import json
import os
import time
from pathlib import Path

import jax
import numpy as np

import pepf3
from pepf3.models.preprocessing import BlockIndexer


def fixed_graph(raw, cutoff=7.5):
    # Single cubic periodic cell. Construct a compact directed graph once,
    # without building the quadratic all-pairs array in the CPU preprocessor.
    from scipy.spatial import cKDTree

    x = raw["coordinates"]
    box = raw["cells"][0, 0]
    if box <= 2 * cutoff or not np.allclose(raw["cells"], np.eye(3) * box):
        raise ValueError("expected a cubic box wider than twice the cutoff")
    pairs = (
        cKDTree(x.astype(np.float64) % box, boxsize=box)
        .query_pairs(cutoff, output_type="ndarray")
        .astype(np.int32)
    )
    ij = np.concatenate((pairs, pairs[:, ::-1]))
    ij = ij[np.argsort(ij[:, 0], kind="stable")]
    src, dst = ij.T
    vec = x[dst] - x[src]
    shifts = -np.rint(vec / box)
    short = np.flatnonzero(np.linalg.norm(vec + shifts * box, axis=1) < 3.5).astype(np.int32)
    return dict(
        raw,
        cells=raw["cells"][None],
        graph={"edge_src": src, "edge_dst": dst, "pbc_shifts": shifts},
        graph_embed={"edge_src": src[short], "edge_dst": dst[short], "filter_indices": short},
    )


def validate(metrics):
    if not np.all(np.asarray(metrics) <= [0.001, 0.003, 0.015, 0.05]):
        raise ValueError(f"E+F regression exceeds tolerance: {metrics}")


def error(a, b):
    e, f = map(np.asarray, a)
    ee, ff = map(np.asarray, b)
    d = np.abs(f.astype(float) - ff) * 1000
    assert np.isfinite(d).all() and np.isfinite([e, ee]).all()
    return [
        float(abs(e - ee).max() * 1000 / len(f)),
        float(d.mean()),
        float(np.percentile(d, 99)),
        float(d.max()),
    ]


def measure(fn, args, n):
    t = time.perf_counter()
    for _ in range(n):
        v = fn(*args)
    jax.block_until_ready(v)
    return (time.perf_counter() - t) * 1000 / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("tags", nargs="+")
    p.add_argument("--frames", nargs="+", required=True)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--groups", type=int, default=5)
    a = p.parse_args()
    out = Path(os.environ["OUT"])
    assert a.tags[0] == "base" and jax.default_backend() == "gpu" and len(jax.devices()) == 1
    m = pepf3.load(a.model)
    m.variables = jax.device_put(m.variables)
    for i, file in enumerate(a.frames):
        graph = fixed_graph(dict(np.load(file)))
        idx = BlockIndexer(split_CNOPSSe=True)
        _, graph = idx(idx.init(), graph)
        x = jax.device_put(graph)
        pool = {}
        results = {}
        print(file, [len(x[k]["edge_src"]) for k in ("graph", "graph_embed")])
        for tag in a.tags:
            t = time.perf_counter()
            if tag == "base":
                fn = jax.jit(lambda v, y: m._energy_and_forces(v, y)[:2])
                args = m.variables, x
            else:
                from pepf3.inference.deploy import prepare

                fn, args = prepare(m, x, tag)
            fn = fn.lower(*args).compile()
            pool[tag] = fn, args
            compile_s = time.perf_counter() - t
            for _ in range(8):
                v = fn(*args)
            jax.block_until_ready(v)
            if tag == "base":
                ref = jax.device_get(v)
                noise = np.max([error(ref, jax.device_get(fn(*args))) for _ in range(20)], axis=0)
                print("noise", noise)
            err = error(ref, v)
            validate(err)
            results[tag] = {
                "err": err,
                "compile_s": compile_s,
                "temp": fn.memory_analysis().temp_size_in_bytes,
                "ms": [],
                "sync": [],
            }
            print(tag, err, results[tag]["temp"])
        for g in range(a.groups):
            for k in a.tags[:: 1 if g % 2 == 0 else -1]:
                results[k]["ms"].append(measure(*pool[k], 24))
                results[k]["sync"].append(
                    float(np.median([measure(*pool[k], 1) for _ in range(5)]))
                )
        for k, r in results.items():
            print(k, np.median(r["ms"]), np.median(r["sync"]))
        with open(out / "records.jsonl", "a") as f:
            print(json.dumps({"file": file, "noise": noise.tolist(), "results": results}), file=f)
        if a.profile and not i:
            for k, (fn, args) in pool.items():
                with gzip.open(out / (k + ".hlo.gz"), "wt") as f:
                    f.write(fn.as_text())
                with jax.profiler.trace(str(out / k)):
                    for j in range(12):
                        jax.block_until_ready(fn(*args))
        jax.clear_caches()


if __name__ == "__main__":
    main()
