# PepF3

PepF3 is a machine learning force field (MLFF) designed for quantum-chemical accuracy in atomistic simulations of peptides. It predicts potential energies and obtains conservative forces by differentiating the energy with respect to atomic coordinates.

PepF3 provides pretrained Small and Medium model weights, a JAX inference backend for molecular dynamics (MD), and examples for [energy and force prediction](#predict-energy-and-forces), [simulation](#run-molecular-dynamics), and [training and fine-tuning](#train-or-finetune-a-model).

## Get started

Clone the repository, create a Python environment and install PepF3.

```bash
git clone https://github.com/shyking617/PepF3.git
cd PepF3
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Download a checkpoint from [Releases](https://github.com/shyking617/PepF3/releases/tag/v1.0.0) and save it under `models/`. The training datasets are separate.

| Model | Parameters | Download |
| --- | ---: | --- |
| PepF3-S | 5,583,533 | [pepf3-small.model](https://github.com/shyking617/PepF3/releases/download/v1.0.0/pepf3-small.model) |
| PepF3-M | 7,642,481 | [pepf3-m.model](https://github.com/shyking617/PepF3/releases/download/v1.0.0/pepf3-m.model) |

To download both and verify their checksums on Linux, run the following commands from the repository root.

```bash
mkdir -p models
release=https://github.com/shyking617/PepF3/releases/download/v1.0.0
for file in pepf3-small.model pepf3-m.model SHA256SUMS; do
    curl -fL "$release/$file" -o "models/$file" || break
done
(cd models && sha256sum -c SHA256SUMS)
```

Try your first prediction with PepF3-S. To use PepF3-M, substitute its checkpoint path.

```bash
python examples/inference/water.py models/pepf3-small.model
```

Without a checkpoint, you can still try the [CPU training example](#train-or-finetune-a-model) or run the installation checks with locally generated test weights.

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests/test_checkpoint.py tests/test_ase_inference.py
```

## System Requirements

Python 3.11 or newer is required. The examples were tested on Linux with Python 3.12, JAX 0.8.2 and Flax 0.12.2. The base installation supports CPU inference and MD.

| Workflow | Requirements | Installation |
| --- | --- | --- |
| GPU inference and MD | NVIDIA GPU and CUDA 12 compatible driver | `python -m pip install -e '.[cuda]'` |
| Optimized MD | One visible A100, CUDA 12 toolkit with `nvcc`, and G++ | [Build the native kernels](#accelerate-md-on-one-a100) |
| CPU training and fine-tuning | PyTorch and training dependencies | `python -m pip install -e '.[train]'` |
| GPU training and fine-tuning | Training dependencies and CUDA 12 | `python -m pip install -e '.[train,cuda]'` |

## Predict energy and forces

Read an isolated molecule from an XYZ file with ASE. Replace [water.xyz](examples/md/water.xyz) with your structure and set its net charge in units of the elementary charge.

```python
import jax
import numpy as np
from ase.io import read
import pepf3

atoms = read("examples/md/water.xyz")
n = len(atoms)
model = pepf3.load("models/pepf3-small.model")

with jax.default_matmul_precision("highest"):
    energy, forces, _ = model.energy_and_forces(
        species=atoms.numbers.astype(np.int32),
        coordinates=atoms.positions.astype(np.float32),
        natoms=np.array([n], np.int32),
        batch_index=np.zeros(n, np.int32),
        total_charge=np.array([0.0], np.float32),
        task=np.zeros(n, np.int32),
        fidelity=np.zeros(n, np.int32),
    )

print("Energy (eV)", energy)
print("Forces (eV/Å)", forces)
```

Coordinates are in Å. The output contains one energy per molecule and three force components per atom. For the reference checkpoints, use task 0 and set the same [fidelity ID](#use-your-own-data) for all atoms in a molecule.

## Run molecular dynamics

Run the [10-step example](examples/md/water.yaml) with PepF3-S on the CPU. It simulates an isolated water molecule at a target temperature of 300 K with a 0.5 fs time step.

```bash
mkdir -p runs
run_dir=$(mktemp -d runs/water-XXXXXX)
(cd "$run_dir" && pepf3-md ../../examples/md/water.yaml)
ls "$run_dir"
```

The run writes the trajectory to `water.arc` and restart data to `water.dyn.restart`. The MD log reports energy per atom in kcal/mol.

For your own simulation, copy the YAML and change `model_file`, `xyz_input.file`, `system_name`, `total_charge` and `additional_keys`. Paths in the YAML are relative to the directory where you launch `pepf3-md`. Use absolute paths if you move the run directory. For periodic systems, supply the simulation cell and appropriate neighbor settings.

## Accelerate MD on one A100

**Acceleration is enabled by default** for compatible fixed-cell PepF3-S and PepF3-M runs on one visible A100. Install GPU support and build the native kernels once from the repository root. Set `CUDA_HOME` if `nvcc` is outside your `PATH`.

```bash
python -m pip install -e '.[cuda]'
bash src/pepf3/inference/native/build.sh
```

Run the same example on an A100. Replace `0` with your GPU index, or omit `CUDA_VISIBLE_DEVICES=0` if your scheduler already exposes one A100.

```bash
mkdir -p runs
run_dir=$(mktemp -d runs/a100-XXXXXX)
(cd "$run_dir" && CUDA_VISIBLE_DEVICES=0 PEPF3_DEVICE=cuda:all pepf3-md ../../examples/md/water.yaml)
```

Look for `Using CUDA MD` in the log. The default `inference_backend: auto` selects the kernels for FP32 mean energy and force calculations with `matmul_prec: highest` and `estimate_pressure: false`. It falls back to standard JAX when the extension is unavailable or the requested calculation is unsupported. Set `inference_backend: cuda` to require acceleration.

### MD throughput on one A100 80 GB

| Periodic system | Atoms | PepF3-S (ns/day) | PepF3-M (ns/day) |
| --- | ---: | ---: | ---: |
| Water box | 9,810 | 3.894 | 2.663 |
| DHFR in water | 23,558 | 1.776 | 1.178 |

Throughput includes neighbor updates, energy and force evaluation, and integration. Each 200-step run used a 0.5 fs step, Langevin dynamics at 300 K, a 2 Å neighbor skin and a full rebuild every 10 steps. Values are projected from the median of four 40-step windows after 40 warm-up steps. Compilation and trajectory I/O are excluded.

### Water-box scaling on one A100 80 GB

For 301,323 atoms, PepF3-S reached **0.293 ns/day** and PepF3-M reached **0.193 ns/day**. Peak memory in use by the JAX allocator was 39.3 GiB and 61.6 GiB, respectively. These figures show ten periodic water boxes from 774 to 301,323 atoms.

| MD throughput | Cost per atom per step | Peak JAX memory |
| :---: | :---: | :---: |
| [![MD throughput in ns/day versus atom count](docs/figures/throughput.svg)](docs/figures/throughput.svg) | [![Cost in microseconds per atom per step versus atom count](docs/figures/cost.svg)](docs/figures/cost.svg) | [![Peak JAX memory in GiB versus atom count](docs/figures/memory.svg)](docs/figures/memory.svg) |

Each 10 ps run used FP32, a 1 fs step, and Langevin dynamics at 300 K. We timed the final 8 ps after 2 ps of warm-up, including neighbor-list updates, energy and force evaluation, and integration. The memory plot reports peak JAX allocations during setup and simulation. Total GPU process memory can be higher.

The 201,876- and 301,323-atom runs used a benchmark build with 64-bit offsets for large edge tensors. The v1.0.0 release retains the original edge limit.

## Train or finetune a model

### Try two training batches on CPU

The [demo](examples/training/prepare_demo.py) creates a fresh run directory, a Small configuration and synthetic water data with a toy harmonic bond. Use it to check the workflow. The resulting weights are unsuitable for scientific simulations.

```bash
python -m pip install -e '.[train]'
config=$(python examples/training/prepare_demo.py)
pepf3-train "$config"
ls "$(dirname "$config")/output"
```

To try **fine-tuning**, start a separate run from the pretrained Small weights. The file check prevents accidentally starting from random weights if the checkpoint is missing.

```bash
config=$(python examples/training/prepare_demo.py)
weights=models/pepf3-small.model
test -f "$weights" && pepf3-train "$config" --model_file "$weights"
```

### Use your own data

Training datasets are not included in this repository. In the [Small](examples/training/small.yaml) or [Medium](examples/training/medium.yaml) preset, set each `path` under `training.dspath` to your local file. Keep the following order when fine-tuning the pretrained models.

| Fidelity ID | Reference label | Example path |
| ---: | --- | --- |
| 0 | `def2tzvppd` | `/path/to/fidelity_0.pkl` |
| 1 | `def2tzvpd` | `/path/to/fidelity_1.pkl` |

Use trusted pickle files with `training` and `validation` lists. Each sample in the demo contains `species`, `coordinates`, `total_charge`, `shifted_energy` and `forces`. Match the energy reference, units and fidelity labels of your checkpoint.

Both presets target GPU 0 and specify 3,300 epochs with a batch size of 128. Choose a fresh `output_directory` for each run. For fine-tuning, adjust the learning rate and schedule to your dataset.

| Action | Example command |
| --- | --- |
| Train Small from scratch | `pepf3-train examples/training/small.yaml` |
| Fine-tune Medium with a new optimizer | `test -f models/pepf3-m.model && pepf3-train examples/training/medium.yaml --model_file models/pepf3-m.model` |
| Resume a saved Small run | `pepf3-train runs/small/` |

Follow `train.log` in the output directory. Training saves weights as `.model` files. Keep `config.yaml`, `latest_model.model` and `restart_checkpoint.pkl` together to resume with the optimizer state.

## License

PepF3 is distributed under [LGPL v3](LICENSE). See [NOTICE](NOTICE) for attribution and [checkpoint compatibility](docs/migration.md) for details on importing existing weights.
