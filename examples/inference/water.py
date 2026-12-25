"""Compute energy and forces for a water molecule with PepF3-small."""
import sys
import jax
import numpy as np
import pepf3


def evaluate(model):
    inputs = dict(
        species=np.array([8, 1, 1], np.int32),
        coordinates=np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], np.float32),
        natoms=np.array([3], np.int32),
        batch_index=np.zeros(3, np.int32),
        total_charge=np.zeros(1, np.float32),
        task=np.zeros(3, np.int32),
        fidelity=np.zeros(3, np.int32),
    )
    with jax.default_matmul_precision("highest"):
        return model.energy_and_forces(**inputs)


if __name__ == "__main__":
    model = pepf3.load(sys.argv[1] if len(sys.argv) > 1 else "models/pepf3-small.model")
    energy, forces, _ = evaluate(model)
    print("Energy (eV)", energy)
    print("Forces (eV/Å)", forces)
