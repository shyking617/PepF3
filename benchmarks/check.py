"""Compare identical single-system padded graphs on CPU and GPU."""

import os
import sys
from pathlib import Path

import jax
import numpy as np
from bench import error, validate

import pepf3

model, tag, *cases = sys.argv[1:]
m = pepf3.load(model)
m.variables = jax.device_put(m.variables)
for file in cases:
    raw = dict(np.load(file))
    if "cells" in raw:
        raw["flags"] = {"minimum_image": None}
    state = m.preproc_state
    layers = tuple(s.copy({"nblist_mult_size": 1.10}) for s in state["layers_state"])
    _, x = m.preprocessing(state.copy({"layers_state": layers}), raw)
    x = jax.device_put(x)

    def original(v, y):
        return m._energy_and_forces(v, y)[:2]

    if tag == "base":
        fn, args = jax.jit(original), (m.variables, x)
    else:
        from pepf3.inference.deploy import prepare

        fn, args = prepare(m, x, tag)
    e, f = jax.device_get(fn(*args))
    assert np.isfinite(e).all() and np.isfinite(f).all()
    name = Path(file).stem
    k = (12, 0) if name == "pep60" else (min(21, len(f) - 1), 2)
    print(name, e, f[k])
    np.savez(Path(os.environ["OUT"]) / (name + ".npz"), e=e, f=f)
    if os.getenv("REF"):
        ref = np.load(Path(os.environ["REF"]) / (name + ".npz"))
        metrics = error((ref["e"], ref["f"]), (e, f))
        print("error", metrics)
        validate(metrics)
    if jax.default_backend() == "cpu":
        h = 0.002
        vals = [
            fn(args[0], dict(x, coordinates=x["coordinates"].at[k].add(s * h)))[0] for s in [-1, 1]
        ]
        print("FD", float((vals[0] - vals[1]).sum() / (2 * h)), "AD", f[k])
