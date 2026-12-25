"""Validate real frames with fresh neighbor lists padded to common edge capacities."""

import json
import os
import sys
from pathlib import Path

import jax
import numpy as np
from bench import error, fixed_graph

import pepf3
from pepf3.inference import DEFAULT_TAG
from pepf3.inference.deploy import attach
from pepf3.models.preprocessing import BlockIndexer


def padded(raw, capacity):
    x = fixed_graph(raw)
    for key, cap in capacity.items():
        graph = x[key]
        count = cap - len(graph["edge_src"])
        if count < 0:
            raise ValueError("insufficient edge capacity")
        for k, a in graph.items():
            fill = capacity["graph"] if k == "filter_indices" else len(x["species"])
            if k == "pbc_shifts":
                graph[k] = np.pad(a, ((0, count), (0, 0)))
            else:
                graph[k] = np.pad(a, (0, count), constant_values=fill)
    idx = BlockIndexer(split_CNOPSSe=True)
    return jax.device_put(idx(idx.init(), x)[1])


def main(model, *files):
    m = pepf3.load(model)
    m.variables = jax.device_put(m.variables)
    first = fixed_graph(dict(np.load(files[0])))
    cap = {k: int(1.05 * len(first[k]["edge_src"])) + 1 for k in ("graph", "graph_embed")}
    print(cap)
    ref = jax.jit(lambda v, y: m._energy_and_forces(v, y)[:2])
    for i, file in enumerate(files):
        x = padded(dict(np.load(file)), cap)
        if not i:
            run = m.prepare_inference(x, backend="cuda")
            value = run.energy_and_forces(x["coordinates"])
        else:
            y = attach(m, x, set(DEFAULT_TAG.split("+")))
            value = run._fn(run._variables, y)
        err = error(ref(m.variables, x), value)
        print(file, err)
        with open(Path(os.environ["OUT"]) / "trajectory.jsonl", "a") as f:
            print(json.dumps({"file": Path(file).name, "err": err}), file=f)
        if np.any(np.array(err) > [0.001, 0.003, 0.015, 0.05]):
            raise ValueError(f"{file} failed tolerances")


if __name__ == "__main__":
    main(*sys.argv[1:])
