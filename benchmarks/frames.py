"""Convert an ASE-readable trajectory with a fixed cubic box to benchmark frames."""

import argparse
from pathlib import Path

import numpy as np
from ase.io import iread

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("trajectory")
p.add_argument("prefix")
p.add_argument("--box", type=float, required=True, help="cubic side length in angstroms")
p.add_argument("--charge", type=int, default=0)
p.add_argument("--fidelity", type=int, default=0)
p.add_argument("--count", type=int, default=6)
args = p.parse_args()
if args.box <= 15:
    p.error("box must be larger than twice the cutoff")
for i, atoms in enumerate(iread(args.trajectory, index=slice(0, args.count))):
    n = len(atoms)
    with Path(f"{args.prefix}{i}.npz").open("xb") as f:
        np.savez(
            f,
            species=atoms.numbers.astype("i"),
            coordinates=atoms.positions.astype("f"),
            natoms=np.array([n], "i"),
            batch_index=np.zeros(n, "i"),
            total_charge=np.array([args.charge], "f"),
            task=np.zeros(n, "i"),
            fidelity=np.full(n, args.fidelity, "i"),
            cells=np.eye(3, dtype="f") * args.box,
        )
