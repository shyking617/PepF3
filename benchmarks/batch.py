"""Validate fixed-capacity batches. Supply a trusted local list of (record, fidelity) pairs."""

import os
import pickle
import sys
from pathlib import Path

import jax
import numpy as np

import pepf3
from pepf3.models.preprocessing import AtomPadding


def batches(rows, model):
    groups = [rows[i : i + 12] for i in range(0, len(rows), 12)]
    capacity = max(sum(len(r["species"]) for r, _ in g) for g in groups) + 1
    state = model.preproc_state
    inputs = []
    for g in groups:
        n = np.array([len(r["species"]) for r, _ in g], np.int32)
        x = {
            "natoms": n,
            "species": np.concatenate([r["species"] for r, _ in g]).astype("i"),
            "coordinates": np.concatenate([r["coordinates"] for r, _ in g]).astype("f"),
            "batch_index": np.repeat(np.arange(len(n), dtype="i"), n),
            "total_charge": np.array([np.ravel(r["total_charge"])[0] for r, _ in g], "f"),
            "task": np.zeros(n.sum(), "i"),
            "fidelity": np.repeat(np.array([f for _, f in g], "i"), n),
        }
        _, x = AtomPadding()({"prev_nat": capacity, "prev_nsys": 12}, x)
        state, _ = model.preprocessing(state, x)
        inputs.append((x, n))
    for x, n in inputs:
        _, y = model.preprocessing(state, x)
        yield jax.device_put(y), n


model, tag, source = sys.argv[1:]
m = pepf3.load(model)
m.variables = jax.device_put(m.variables)
with open(source, "rb") as stream:
    rows = pickle.load(stream)
energies = []
forces = []
for i, (x, n) in enumerate(batches(rows, m)):
    if i == 0:
        if tag == "base":
            fn = jax.jit(lambda v, z: m._energy_and_forces(v, z)[:2])
            v = m.variables
        else:
            from pepf3.inference.deploy import attach, prepare

            fn, (v, x) = prepare(m, x, tag)
        fn = fn.lower(v, x).compile()
    elif tag != "base":
        x = attach(m, x, set(tag.split("+")))
    e, f = jax.device_get(fn(v, x))
    energies.extend(e.reshape(-1)[: len(n)])
    forces.extend(f[: n.sum()])
    print(i, len(forces))
energies = np.array(energies)
forces = np.array(forces)
assert np.isfinite(energies).all() and np.isfinite(forces).all()
np.savez(Path(os.environ["OUT"]) / "pred.npz", e=energies, f=forces)
print("MAE", np.abs(forces - np.concatenate([r["forces"] for r, _ in rows])).mean())
