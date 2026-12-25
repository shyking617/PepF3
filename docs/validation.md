# Initial CPU checks

The local reference run on 2026-12-21 used Python 3.12, JAX 0.8.2 and Flax 0.12.2. The SHA-256 of the PepF3-small checkpoint before and after import was `d708e5627b4ab46cbf5cbc3a122d7985d1a25e9687481adfbff77e4263924119`.

- With the geometry in `examples/inference/water.py`, task and fidelity zero, FP32 and highest matrix precision, the outputs agreed exactly with the previous local MD branch for energy, force components, charges and both 64-member energy arrays. The energy was 0.02717003 eV. A save and reload also preserved energy and forces.
- The two-fidelity training preset was initialized with the training CLI's fidelity configuration step. The parameter tree and tensor shapes matched the reference checkpoint. No training datasets or optimization steps were used.
- The ten-step CPU MD example completed. This is a smoke test, not a stability measurement.
- The CPU test suite reported 82 passes and two NVIDIA-only skips. GPU execution and speed were not evaluated as part of the repository migration.

## Medium checkpoint and training smoke test

The PepF3-M reference was the best checkpoint of the mid2 run, SHA-256 `19792480b69b374726da21a753816ce7bd05ed07f46a858142ad311b911fa039`. It contains 7,642,481 parameters. The imported checkpoint returned 0.02859071 eV for the water inference example.

The small and medium presets preserve their original model and training settings apart from dataset locations, output directories and device selection. For a separate CPU smoke test, the medium architecture ran on synthetic water samples with two fidelity labels, batch size two, two batches per epoch, reduced padding and a short validation schedule. After the first epoch, the run was resumed with a limit of two epochs. The recorded epoch and global step pairs were (1, 2) and (2, 4). Initial, latest, best, periodic and final weights used the .model extension. The optimizer restart file remained a pickle. This checks the training and serialization paths only. It does not establish accuracy or validate the complete original datasets.
