"""Prepare a two-batch CPU example with synthetic labels for testing the CLI."""

import pickle
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import yaml


def sample(i):
    # A toy harmonic O-H bond, with energy in eV and forces in eV/Å.
    delta = 0.005 * i
    return {
        "species": np.array([8, 1, 1], np.int32),
        "coordinates": np.array(
            [[0, 0, 0], [0.96 + delta, 0, 0], [-0.24, 0.93, 0]], np.float32
        ),
        "total_charge": 0.0,
        "shifted_energy": np.float32(0.5 * delta**2),
        "forces": np.array([[delta, 0, 0], [-delta, 0, 0], [0, 0, 0]], np.float32),
    }


def main():
    config = yaml.safe_load(Path(__file__).with_name("small.yaml").read_text())
    Path("runs").mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="demo-", dir="runs")).resolve()
    config.update(device="cpu", output_directory=str(folder / "output"))
    training = config["training"]
    training.update(
        batch_size=2,
        nbatch_per_epoch=2,
        nbatch_per_validation=1,
        max_epochs=1,
        nblist_add_atoms=3,
        padder_add_sys=2,
        init_lr=1e-5,
        lr=1e-5,
    )
    for i, entry in enumerate(training["dspath"]):
        dataset = folder / f"toy-{i}.pkl"
        with dataset.open("xb") as stream:
            pickle.dump(
                {
                    "training": [sample(-1 - i), sample(1 + i)],
                    "validation": [sample(-3 - i), sample(3 + i)],
                },
                stream,
            )
        entry["path"] = str(dataset)
    path = folder / "demo.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(path)


if __name__ == "__main__":
    main()
