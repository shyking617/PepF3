"""Time 200 integrated MD steps on a cubic NPZ frame from frames.py."""

import argparse
import os
import time
from pathlib import Path

import jax
import numpy as np
from ase.data import chemical_symbols

from pepf3.md.integrate import initialize_dynamics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("frame")
    parser.add_argument("--backend", choices=["auto", "jax", "cuda"], default="auto")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--nve", action="store_true")
    parser.add_argument("--capacity", type=float, default=1.10)
    args = parser.parse_args()
    model = args.model.resolve()
    raw = dict(np.load(args.frame))
    os.chdir(os.environ["OUT"])
    with open("box.xyz", "x") as stream:
        print(len(raw["species"]), "box", sep="\n", file=stream)
        for z, r in zip(raw["species"], raw["coordinates"], strict=True):
            print(chemical_symbols[z], *r, file=stream)
    params = {
        "model_file": str(model),
        "system_name": "box",
        "xyz_input/file": "box.xyz",
        "cell": raw["cells"].ravel().tolist(),
        "minimum_image": True,
        "wrap_box": False,
        "estimate_pressure": False,
        "temperature": 300.0,
        "dt": 0.0005,
        "gamma": 10.0,
        "thermostat": "NVE" if args.nve else "LGV",
        "nblist_skin": 2.0,
        "nblist_stride": 10,
        "nblist_mult_size": args.capacity,
        "additional_keys": {
            "task": int(raw["task"][0]),
            "fidelity": int(raw["fidelity"][0]),
        },
        "total_charge": int(raw["total_charge"][0]),
        "nsteps": 200,
        "inference_backend": args.backend,
        "spatial_neighbors": not args.dense,
    }
    key = jax.random.split(jax.random.PRNGKey(1234))[1]
    step, _, _, state, x, system = initialize_dynamics(
        params, np.float32, key, output_keys=()
    )
    jax.block_until_ready(system)
    np.savez("initial.npz", e=system["epot"], f=system["forces"], vel=system["vel"])
    times = []
    for w in range(5):
        count = 0
        start = time.perf_counter()
        for k in range(40):
            count += int(state["nblist_countdown"] <= 0)
            state, system, x, out = step(w * 40 + k + 1, state, system, x)
        jax.block_until_ready((system, x, out))
        ms = (time.perf_counter() - start) * 25
        if not np.isfinite(float(system["epot"]) + float(system["ek"])):
            raise ValueError("Nonfinite MD energy")
        print("window", w, ms, "ms/step", count, "rebuilds")
        times.append(ms)
        np.savez(
            f"w{w}.npz",
            e=system["epot"],
            ek=system["ek"],
            f=system["forces"],
            r=x["coordinates"],
        )
    if args.profile:
        with jax.profiler.trace(os.environ["OUT"]):
            for i in range(10):
                state, system, x, out = step(201 + i, state, system, x)
                jax.block_until_ready((system, x, out))
    median = np.median(times[1:])
    print("median", median, "ms/step", 43.2 / median, "ns/day")


if __name__ == "__main__":
    main()
