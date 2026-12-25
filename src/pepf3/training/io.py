import os, io, sys
import numpy as np
from scipy.spatial.transform import Rotation
from collections import defaultdict
import pickle
import glob
from flax import traverse_util
from typing import Dict, List, Tuple, Union, Optional, Callable, Sequence
from .databases import DBDataset, H5Dataset
from ..models.preprocessing import AtomPadding
import re
import json
import yaml

try:
    import tomlkit
except ImportError:
    tomlkit = None

try:
    from torch.utils.data import DataLoader
except ImportError:
    raise ImportError(
        "PyTorch is required for training models. Install the CPU version following instructions at https://pytorch.org/get-started/locally/"
    )

from ..models import Potential


def load_configuration(config_file: str) -> Dict[str, any]:
    if config_file.endswith(".json"):
        parameters = json.load(open(config_file))
    elif config_file.endswith(".yaml") or config_file.endswith(".yml"):
        parameters = yaml.load(open(config_file), Loader=yaml.FullLoader)
    elif tomlkit is not None and config_file.endswith(".toml"):
        parameters = tomlkit.loads(open(config_file).read())
    else:
        supported_formats = [".json", ".yaml", ".yml"]
        if tomlkit is not None:
            supported_formats.append(".toml")
        raise ValueError(
            f"Unknown config file format. Supported formats: {supported_formats}"
        )
    return parameters


def load_dataset(
    dspath,
    batch_size: int,
    batch_size_val: Optional[int] = None,
    rename_refs: dict = {},
    infinite_iterator: bool = False,
    atom_padding: bool = False,
    ref_keys: Optional[Sequence[str]] = None,
    split_data_inputs: bool = False,
    np_rng: Optional[np.random.Generator] = None,
    train_val_split: bool = True,
    training_parameters: dict = {},
    add_flags: Sequence[str] = ["training"],
    fprec: str = "float32",
):
    """
    Load a dataset from a pickle file and return two iterators for training and validation batches.

    Args:
        dspath: str or list. Path to the pickle file containing the dataset, or a list of dicts
            for multi-dataset training. Each dict should have 'path' and optionally 'task_id' keys.
            Example for multi-dataset:
                - path: /path/to/dataset1.pkl
                  task_id: 0  # optional, auto-assigned if not provided
                - path: /path/to/dataset2.pkl
                  task_id: 1
        training_parameters (dict): A dictionary with the following keys:
            - 'dspath': str. Path to the pickle file containing the dataset.
            - 'batch_size': int. Number of samples per batch.
        rename_refs (list, optional): A list of strings with the names of the reference properties to rename.
            Default is an empty list.

    Returns:
        tuple: A tuple of two infinite iterators, one for training batches and one for validation batches.
            For each element in the batch, we expect a "species" key with the atomic numbers of the atoms in the system. Arrays are concatenated along the first axis and the following keys are added to distinguish between the systems:
            - 'natoms': np.ndarray. Array with the number of atoms in each system.
            - 'batch_index': np.ndarray. Array with the index of the system to which each atom
            - 'task': np.ndarray. Array with the task ID of each atom (for multi-dataset training).
            if the keys "forces", "total_energy", "atomic_energies" or any of the elements in rename_refs are present, the keys are renamed by prepending "true_" to the key name.
    """

    assert isinstance(
        training_parameters, dict
    ), "training_parameters must be a dictionary."
    assert isinstance(
        rename_refs, dict
    ), "rename_refs must be a dictionary with the keys to rename."

    # Check for multi-dataset mode
    multi_dataset_mode = isinstance(dspath, list) and len(dspath) > 0 and isinstance(dspath[0], dict)
    if multi_dataset_mode:
        print(f"Multi-dataset mode enabled with {len(dspath)} datasets:")
        for i, ds in enumerate(dspath):
            task_id = ds.get("task_id", i)
            fidelity_id = ds.get("fidelity_id", 0)
            fidelity_name = ds.get("fidelity", fidelity_id)
            print(
                f"  - Dataset {i}: {ds['path']} "
                f"(task_id={task_id}, fidelity={fidelity_name}, fidelity_id={fidelity_id})"
            )

    pbc_training = training_parameters.get("pbc_training", False)
    minimum_image = training_parameters.get("minimum_image", False)

    coordinates_ref_key = training_parameters.get("coordinates_ref_key", None)

    input_keys = [
        "species",
        "coordinates",
        "natoms",
        "batch_index",
        "fidelity",
        "total_charge",
        "flags",
        "task",  # Add task key for multi-dataset training
    ]
    if pbc_training:
        input_keys += ["cells", "reciprocal_cells"]
    if atom_padding:
        input_keys += ["true_atoms", "true_sys"]
    if coordinates_ref_key is not None:
        input_keys += ["system_index", "system_sign"]

    flags = {f: None for f in add_flags}
    if minimum_image and pbc_training:
        flags["minimum_image"] = None

    additional_input_keys = set(training_parameters.get("additional_input_keys", []))
    additional_input_keys_ = set()
    for key in additional_input_keys:
        if key not in input_keys:
            additional_input_keys_.add(key)
    additional_input_keys = additional_input_keys_

    all_inputs = set(input_keys + list(additional_input_keys))

    extract_all_keys = ref_keys is None
    if ref_keys is not None:
        ref_keys = set(ref_keys)
        ref_keys_ = set()
        for key in ref_keys:
            if key not in all_inputs:
                ref_keys_.add(key)

    random_rotation = training_parameters.get("random_rotation", False)
    if random_rotation:
        assert np_rng is not None, "np_rng must be provided for adding noise."

        apply_rotation = {
            1: lambda x, r: x @ r,
            -1: lambda x, r: np.einsum("...kn,kj->...jn", x, r),
            2: lambda x, r: np.einsum("li,...lk,kj->...ij", r, x, r),
        }
        def rotate_2f(x,r):
            assert x.shape[-1]==6
            # select from 6 components (xx,yy,zz,xy,xz,yz) to form the 3x3 tensor
            indices = np.array([0,3,4,3,1,5,4,5,2])
            x=x[...,indices].reshape(*x.shape[:-1],3,3)
            x=np.einsum("li,...lk,kj->...ij", r, x, r)
            # select back the 6 components
            indices = np.array([[0,0],[1,1],[2,2],[0,1],[0,2],[1,2]])
            x=x[...,indices[:,0],indices[:,1]]
            return x
        apply_rotation[-2]=rotate_2f

        valid_rotations = tuple(apply_rotation.keys())
        rotated_keys = {
            "coordinates": 1,
            "forces": 1,
            "virial_tensor": 2,
            "stress_tensor": 2,
            "virial": 2,
            "stress": 2,
        }
        if pbc_training:
            rotated_keys["cells"] = 1
        user_rotated_keys = dict(training_parameters.get("rotated_keys", {}))
        for k, v in user_rotated_keys.items():
            assert (
                v in valid_rotations
            ), f"Invalid rotation type for key {k}. Valid values are {valid_rotations}"
            rotated_keys[k] = v

        # rotated_vector_keys = set(
        #     ["coordinates", "forces"]
        #     + list(training_parameters.get("rotated_vector_keys", []))
        # )
        # if pbc_training:
        #     rotated_vector_keys.add("cells")

        # rotated_tensor_keys = set(
        #     ["virial_tensor", "stress_tensor", "virial", "stress"]
        #     + list(training_parameters.get("rotated_tensor_keys", []))
        # )
        # assert rotated_vector_keys.isdisjoint(
        #     rotated_tensor_keys
        # ), "Rotated vector keys and rotated tensor keys must be disjoint."
        # rotated_keys = rotated_vector_keys.union(rotated_tensor_keys)

        print(
            "Applying random rotations to the following keys if present:",
            list(rotated_keys.keys()),
        )

        def apply_random_rotations(output, nbatch):
            euler_angles = np_rng.uniform(0.0, 2 * np.pi, (nbatch, 3))
            r = [
                Rotation.from_euler("xyz", euler_angles[i]).as_matrix().T
                for i in range(nbatch)
            ]
            for k, l in rotated_keys.items():
                if k in output:
                    for i in range(nbatch):
                        output[k][i] = apply_rotation[l](output[k][i], r[i])

    else:

        def apply_random_rotations(output, nbatch):
            pass

    flow_matching = training_parameters.get("flow_matching", False)
    if flow_matching:
        if ref_keys is not None:
            ref_keys.add("flow_matching_target")
            if "flow_matching_target" in ref_keys_:
                ref_keys_.remove("flow_matching_target")
        all_inputs.add("flow_matching_time")

        def add_flow_matching(output, nbatch):
            ts = np_rng.uniform(0.0, 1.0, (nbatch,))
            targets = []
            for i in range(nbatch):
                x1 = output["coordinates"][i]
                com = x1.mean(axis=0, keepdims=True)
                x1 = x1 - com
                x0 = np_rng.normal(0.0, 1.0, x1.shape)
                xt = (1 - ts[i]) * x0 + ts[i] * x1
                output["coordinates"][i] = xt
                targets.append(x1 - x0)
            output["flow_matching_target"] = targets
            output["flow_matching_time"] = [np.array(t) for t in ts]

    else:

        def add_flow_matching(output, nbatch):
            pass

    if pbc_training:
        print("Periodic boundary conditions are active.")
        length_nopbc = training_parameters.get("length_nopbc", 1000.0)

        def add_cell(d, output):
            if "cell" not in d:
                cell = np.asarray(
                    [
                        [length_nopbc, 0.0, 0.0],
                        [0.0, length_nopbc, 0.0],
                        [0.0, 0.0, length_nopbc],
                    ],
                    dtype=fprec,
                )
            else:
                cell = np.asarray(d["cell"], dtype=fprec)
            output["cells"].append(cell.reshape(1, 3, 3))

    else:

        def add_cell(d, output):
            if "cell" in d:
                print(
                    "Warning: 'cell' found in dataset but not training with pbc. Activate pbc_training to use periodic boundary conditions."
                )

    if extract_all_keys:

        def add_other_keys(d, output, atom_shift):
            for k, v in d.items():
                if k in ("cell", "total_charge"):
                    continue
                v_array = np.array(v)
                # Shift atom number if necessary
                if k.endswith("_atidx"):
                    mask = (v_array > 0).astype(int)
                    v_array = v_array + atom_shift*mask
                output[k].append(v_array)

    else:

        def add_other_keys(d, output, atom_shift):
            output["species"].append(np.asarray(d["species"]))
            output["coordinates"].append(np.asarray(d["coordinates"], dtype=fprec))
            for k in additional_input_keys:
                v_array = np.array(d[k])
                # Shift atom number if necessary
                if k.endswith("_atidx"):
                    mask = (v_array > 0).astype(int)
                    v_array =v_array + atom_shift*mask
                output[k].append(v_array)
            for k in ref_keys_:
                v_array = np.array(d[k])
                # Shift atom number if necessary
                if k.endswith("_atidx"):
                    mask = (v_array > 0).astype(int)
                    v_array =v_array + atom_shift*mask
                output[k].append(v_array)
                if k + "_mask" in d:
                    output[k + "_mask"].append(np.asarray(d[k + "_mask"]))

    def add_keys(d, output, atom_shift, batch_index, task_id=0, fidelity_id=0):
        nat = d["species"].shape[0]

        output["natoms"].append(np.asarray([nat]))
        output["batch_index"].append(np.asarray([batch_index] * nat))
        output["fidelity"].append(np.asarray([fidelity_id] * nat, dtype=np.int32))
        output["task"].append(np.asarray([task_id] * nat, dtype=np.int32))  # Add task ID
        if "total_charge" not in d:
            total_charge = np.asarray(0.0, dtype=fprec)
        else:
            total_charge = np.asarray(d["total_charge"], dtype=fprec)
        output["total_charge"].append(total_charge)

        add_cell(d, output)
        add_other_keys(d, output, atom_shift)

        return atom_shift + nat

    def collate_fn_(batch, task_id=0, fidelity_id=0):
        output = defaultdict(list)
        atom_shift = 0
        batch_index = 0

        for d in batch:
            atom_shift = add_keys(
                d, output, atom_shift, batch_index, task_id, fidelity_id
            )
            batch_index += 1

            if coordinates_ref_key is not None:
                output["system_index"].append(np.asarray([batch_index - 1]))
                output["system_sign"].append(np.asarray([1]))
                if coordinates_ref_key in d:
                    dref = {**d, "coordinates": d[coordinates_ref_key]}
                    atom_shift = add_keys(
                        dref, output, atom_shift, batch_index, task_id, fidelity_id
                    )
                    output["system_index"].append(np.asarray([batch_index - 1]))
                    output["system_sign"].append(np.asarray([-1]))
                    batch_index += 1

        nbatch_ = len(output["natoms"])
        apply_random_rotations(output,nbatch_)
        add_flow_matching(output,nbatch_)

        # Stack and concatenate the arrays
        for k, v in output.items():
            if v[0].ndim == 0:
                v = np.stack(v)
            else:
                v = np.concatenate(v, axis=0)
            if np.issubdtype(v.dtype, np.floating):
                v = v.astype(fprec)
            output[k] = v

        if "cells" in output and pbc_training:
            output["reciprocal_cells"] = np.linalg.inv(output["cells"])

        # Rename necessary keys
        # for key in rename_refs:
        #     if key in output:
        #         output["true_" + key] = output.pop(key)
        for kold, knew in rename_refs.items():
            assert (
                knew not in output
            ), f"Cannot rename key {kold} to {knew}. Key {knew} already present."
            if kold in output:
                output[knew] = output.pop(kold)

        output["flags"] = flags
        return output

    collate_layers_train = [collate_fn_]
    collate_layers_valid = [collate_fn_]

    ### collate preprocessing
    # add noise to the training data
    noise_sigma = training_parameters.get("noise_sigma", None)
    if noise_sigma is not None:
        assert isinstance(noise_sigma, dict), "noise_sigma should be a dictionary"

        for sigma in noise_sigma.values():
            assert sigma >= 0, "Noise sigma should be a positive number"

        print("Adding noise to the training data:")
        for key, sigma in noise_sigma.items():
            print(f"  - {key} with sigma = {sigma}")

        assert np_rng is not None, "np_rng must be provided for adding noise."

        def collate_with_noise(batch):
            for key, sigma in noise_sigma.items():
                if key in batch and sigma > 0:
                    batch[key] += np_rng.normal(0, sigma, batch[key].shape).astype(
                        batch[key].dtype
                    )
            return batch

        collate_layers_train.append(collate_with_noise)

    if atom_padding:
        padder = AtomPadding(add_sys=training_parameters.get("padder_add_sys", 0))
        padder_state = padder.init()

        def collate_with_padding(batch):
            padder_state_up, output = padder(padder_state, batch)
            padder_state.update(padder_state_up)
            return output

        collate_layers_train.append(collate_with_padding)
        collate_layers_valid.append(collate_with_padding)

    if split_data_inputs:

        # input_keys += additional_input_keys
        # input_keys = set(input_keys)
        print("Input keys:", all_inputs)
        print("Ref keys:", ref_keys)

        def collate_split(batch):
            inputs = {}
            refs = {}
            for k, v in batch.items():
                if k in all_inputs:
                    inputs[k] = v
                if k in ref_keys:
                    refs[k] = v
                if k.endswith("_mask") and k[:-5] in ref_keys:
                    refs[k] = v
            return inputs, refs

        collate_layers_train.append(collate_split)
        collate_layers_valid.append(collate_split)

    ### apply all collate preprocessing
    if len(collate_layers_train) == 1:
        collate_fn_train = collate_layers_train[0]
    else:

        def collate_fn_train(batch, task_id=0, fidelity_id=0):
            for layer in collate_layers_train:
                if layer is collate_fn_:
                    batch = layer(batch, task_id, fidelity_id)
                else:
                    batch = layer(batch)
            return batch

    if len(collate_layers_valid) == 1:
        collate_fn_valid = collate_layers_valid[0]
    else:

        def collate_fn_valid(batch, task_id=0, fidelity_id=0):
            for layer in collate_layers_valid:
                if layer is collate_fn_:
                    batch = layer(batch, task_id, fidelity_id)
                else:
                    batch = layer(batch)
            return batch

    def _load_single_dataset(path):
        """Load a single dataset file and return the dataset dict."""
        if not os.path.exists(path):
            raise ValueError(f"Dataset file '{path}' not found.")

        print(f"Loading dataset from {path}...", end="")
        if path.endswith(".db"):
            dataset = {}
            if train_val_split:
                dataset["training"] = DBDataset(path, table="training")
                dataset["validation"] = DBDataset(path, table="validation")
            else:
                dataset = DBDataset(path)
        elif path.endswith(".h5") or path.endswith(".hdf5"):
            dataset = {}
            if train_val_split:
                dataset["training"] = H5Dataset(path, table="training")
                dataset["validation"] = H5Dataset(path, table="validation")
            else:
                dataset = H5Dataset(path)
        elif path.endswith(".pkl") or path.endswith(".pickle"):
            with open(path, "rb") as f:
                dataset = pickle.load(f)
            if not train_val_split and isinstance(dataset, dict):
                dataset = dataset["training"]
        elif os.path.isdir(path):
            if train_val_split:
                dataset = {}
                val_file = path + "/validation.pkl"
                if os.path.exists(val_file):
                    with open(val_file, "rb") as f:
                        dataset["validation"] = pickle.load(f)
            else:
                dataset = None
            # Check for sharded training
            shard_files = sorted(glob.glob(path + "/training_*.pkl"))
            if len(shard_files) > 0:
                return {"_sharded": shard_files}
        else:
            raise ValueError(
                f"Unknown dataset format. Supported formats: '.db', '.h5', '.pkl', '.pickle'"
            )
        print(" done.")
        return dataset

    # Handle multi-dataset mode
    if multi_dataset_mode:
        datasets = []
        validation_datasets = []
        for i, ds_config in enumerate(dspath):
            path = ds_config["path"]
            task_id = ds_config.get("task_id", i)
            fidelity_id = ds_config.get("fidelity_id", 0)
            ds = _load_single_dataset(path)
            if isinstance(ds, dict) and "_sharded" in ds:
                # Sharded dataset - store for later processing
                datasets.append(
                    {
                        "_sharded": ds["_sharded"],
                        "task_id": task_id,
                        "fidelity_id": fidelity_id,
                    }
                )
            else:
                datasets.append(
                    {"data": ds, "task_id": task_id, "fidelity_id": fidelity_id}
                )
                if train_val_split:
                    validation_datasets.append(
                        {
                            "data": ds["validation"],
                            "task_id": task_id,
                            "fidelity_id": fidelity_id,
                        }
                    )

        # Build multi-dataset dataloaders
        shuffle = training_parameters.get("shuffle_dataset", True)

        class MultiDatasetLoader:
            """DataLoader that combines multiple datasets with task IDs."""
            def __init__(self, datasets, batch_size, shuffle, collate_fn, train=True):
                self.datasets = datasets
                self.batch_size = batch_size
                self.shuffle = shuffle
                self.collate_fn = collate_fn
                self.train = train

            def __iter__(self):
                # Create a list of (dataloader, task_id) pairs
                dataloaders = []
                for ds_info in self.datasets:
                    task_id = ds_info["task_id"]
                    fidelity_id = ds_info.get("fidelity_id", 0)
                    if "_sharded" in ds_info:
                        # Handle sharded dataset
                        shard_files = ds_info["_sharded"]
                        for shard_file in shard_files:
                            print(f"# Loading shard {shard_file}...", end="")
                            with open(shard_file, "rb") as f:
                                shard_data = pickle.load(f)
                            print(" done.")
                            dl = DataLoader(
                                shard_data,
                                batch_size=self.batch_size,
                                shuffle=self.shuffle,
                                collate_fn=lambda b, tid=task_id, fid=fidelity_id: self.collate_fn(
                                    b, tid, fid
                                ),
                            )
                            dataloaders.append((dl, task_id))
                    else:
                        ds = ds_info["data"]
                        if self.train and isinstance(ds, dict):
                            ds = ds.get("training", ds)
                        dl = DataLoader(
                            ds,
                            batch_size=self.batch_size,
                            shuffle=self.shuffle,
                            collate_fn=lambda b, tid=task_id, fid=fidelity_id: self.collate_fn(
                                b, tid, fid
                            ),
                        )
                        dataloaders.append((dl, task_id))

                # Yield batches from all dataloaders (interleaved) using
                # persistent iterators. When one iterator is exhausted, reset only
                # that iterator so task interleaving stays stable across training.
                if len(dataloaders) == 0:
                    return

                iterators = [iter(dl) for dl, _ in dataloaders]
                while True:
                    indices = list(range(len(dataloaders)))
                    if self.shuffle and np_rng is not None:
                        np_rng.shuffle(indices)

                    for idx in indices:
                        try:
                            batch = next(iterators[idx])
                        except StopIteration:
                            dl, _ = dataloaders[idx]
                            iterators[idx] = iter(dl)
                            batch = next(iterators[idx])
                        yield batch

        dataloader_training = MultiDatasetLoader(
            datasets, batch_size, shuffle, collate_fn_train, train=True
        )

        if train_val_split:
            # Simple combined validation loader
            class CombinedValidationLoader:
                def __init__(self, datasets, batch_size, shuffle, collate_fn, infinite=True):
                    self.loaders = []
                    self.shuffle = shuffle
                    self.infinite = infinite
                    for ds_info in datasets:
                        task_id = ds_info["task_id"]
                        fidelity_id = ds_info.get("fidelity_id", 0)
                        if "_sharded" not in ds_info:
                            dl = DataLoader(
                                ds_info["data"],
                                batch_size=batch_size,
                                shuffle=shuffle,
                                collate_fn=lambda b, tid=task_id, fid=fidelity_id: collate_fn(
                                    b, tid, fid
                                ),
                            )
                            self.loaders.append((dl, task_id))

                def __iter__(self):
                    if len(self.loaders) == 0:
                        return
                    iterators = [iter(dl) for dl, _ in self.loaders]
                    if self.infinite:
                        while True:
                            indices = list(range(len(self.loaders)))
                            if self.shuffle and np_rng is not None:
                                np_rng.shuffle(indices)
                            for idx in indices:
                                dl, _ = self.loaders[idx]
                                try:
                                    batch = next(iterators[idx])
                                except StopIteration:
                                    iterators[idx] = iter(dl)
                                    batch = next(iterators[idx])
                                yield batch
                    else:
                        active_indices = list(range(len(self.loaders)))
                        while len(active_indices) > 0:
                            indices = list(active_indices)
                            if self.shuffle and np_rng is not None:
                                np_rng.shuffle(indices)
                            next_active = []
                            for idx in indices:
                                try:
                                    batch = next(iterators[idx])
                                except StopIteration:
                                    continue
                                yield batch
                                next_active.append(idx)
                            active_indices = next_active

            dataloader_validation = CombinedValidationLoader(
                validation_datasets,
                batch_size_val or batch_size,
                shuffle,
                collate_fn_valid,
                infinite=infinite_iterator,
            )

    else:
        # Single dataset mode (original logic)
        if not os.path.exists(dspath):
            raise ValueError(f"Dataset file '{dspath}' not found.")
        print(f"Loading dataset from {dspath}...", end="")
        sharded_training = False
        if dspath.endswith(".db"):
            dataset = {}
            if train_val_split:
                dataset["training"] = DBDataset(dspath, table="training")
                dataset["validation"] = DBDataset(dspath, table="validation")
            else:
                dataset = DBDataset(dspath)
        elif dspath.endswith(".h5") or dspath.endswith(".hdf5"):
            dataset = {}
            if train_val_split:
                dataset["training"] = H5Dataset(dspath, table="training")
                dataset["validation"] = H5Dataset(dspath, table="validation")
            else:
                dataset = H5Dataset(dspath)
        elif dspath.endswith(".pkl") or dspath.endswith(".pickle"):
            with open(dspath, "rb") as f:
                dataset = pickle.load(f)
            if not train_val_split and isinstance(dataset, dict):
                dataset = dataset["training"]
        elif os.path.isdir(dspath):
            if train_val_split:
                dataset = {}
                val_file = dspath + "/validation.pkl"
                if os.path.exists(val_file):
                    with open(val_file, "rb") as f:
                        dataset["validation"] = pickle.load(f)
            else:
                dataset = None

            shard_files = sorted(glob.glob(dspath + "/training_*.pkl"))
            nshards = len(shard_files)
            if nshards == 0:
                raise ValueError("No dataset shards found.")
            elif nshards == 1:
                with open(shard_files[0], "rb") as f:
                    if train_val_split:
                        dataset["training"] = pickle.load(f)
                    else:
                        dataset = pickle.load(f)
            else:
                print(f"Found {nshards} dataset shards.")
                sharded_training = True

        else:
            raise ValueError(
                f"Unknown dataset format. Supported formats: '.db', '.h5', '.pkl', '.pickle'"
            )
        print(" done.")

        ### BUILD DATALOADERS
        shuffle = training_parameters.get("shuffle_dataset", True)
        if train_val_split:
            if batch_size_val is None:
                batch_size_val = batch_size
            dataloader_validation = DataLoader(
                dataset["validation"],
                batch_size=batch_size_val,
                shuffle=shuffle,
                collate_fn=collate_fn_valid,
            )

        if sharded_training:

            def iterate_sharded_dataset():
                indices = np.arange(nshards)
                if shuffle:
                    assert np_rng is not None, "np_rng must be provided for shuffling."
                    np_rng.shuffle(indices)
                for i in indices:
                    filename = shard_files[i]
                    print(f"# Loading dataset shard from {filename}...", end="")
                    with open(filename, "rb") as f:
                        dataset = pickle.load(f)
                    print(" done.")
                    dataloader = DataLoader(
                        dataset,
                        batch_size=batch_size,
                        shuffle=shuffle,
                        collate_fn=collate_fn_train,
                    )
                    for batch in dataloader:
                        yield batch

            class DataLoaderSharded:
                def __iter__(self):
                    return iterate_sharded_dataset()

            dataloader_training = DataLoaderSharded()
        else:
            dataloader_training = DataLoader(
                dataset["training"] if train_val_split else dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                collate_fn=collate_fn_train,
            )

    if not infinite_iterator:
        if train_val_split:
            return dataloader_training, dataloader_validation
        return dataloader_training

    def next_batch_factory(dataloader):
        while True:
            for batch in dataloader:
                yield batch

    training_iterator = next_batch_factory(dataloader_training)
    if train_val_split:
        validation_iterator = next_batch_factory(dataloader_validation)
        return training_iterator, validation_iterator
    return training_iterator


def load_model(
    parameters: Dict[str, any],
    model_file: Optional[str] = None,
    rng_key: Optional[str] = None,
) -> Potential:
    """
    Load a Potential model from a file or create a new one.

    Args:
        parameters (dict): A dictionary of parameters for the model.
        model_file (str, optional): The path to a saved model file to load.

    Returns:
        Potential: A Potential model object.
    """
    print_model = parameters["training"].get("print_model", False)
    if model_file is None:
        model_file = parameters.get("model_file", None)
    if model_file is not None and os.path.exists(model_file):
        model = Potential.load(model_file, use_atom_padding=False)
        if print_model:
            print(model.summarize())
        print(f"Restored model from '{model_file}'.")
    else:
        assert (
            rng_key is not None
        ), "rng_key must be specified if model_file is not provided."
        model_params = parameters["model"]
        if isinstance(model_params, str):
            assert os.path.exists(
                model_params
            ), f"Model file '{model_params}' not found."
            model = Potential.load(model_params, use_atom_padding=False)
            print(f"Restored model from '{model_params}'.")
        else:
            model = Potential(**model_params, rng_key=rng_key, use_atom_padding=False)
        if print_model:
            print(model.summarize())
    return model


def copy_parameters(variables, variables_ref, params=[".*"]):
    def merge_params(full_path_, v, v_ref):
        full_path = "/".join(full_path_[1:]).lower()
        # status = (False, "")
        for path in params:
            if re.match(path.lower(), full_path):
            # if full_path.startswith(path.lower()) and len(path) > len(status[1]):
                return v_ref
        return v
        # return v_ref if status[0] else v

    flat = traverse_util.flatten_dict(variables, keep_empty_nodes=False)
    flat_ref = traverse_util.flatten_dict(variables_ref, keep_empty_nodes=False)
    return traverse_util.unflatten_dict(
        {
            k: merge_params(k, v, flat_ref[k]) if k in flat_ref else v
            for k, v in flat.items()
        }
    )


class TeeLogger(object):
    def __init__(self, name):
        self.file = io.TextIOWrapper(open(name, "wb"), write_through=True)
        self.stdout = None

    def __del__(self):
        self.close()

    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)
        self.flush()

    def close(self):
        self.file.close()

    def flush(self):
        self.file.flush()

    def bind_stdout(self):
        if isinstance(sys.stdout, TeeLogger):
            raise ValueError("stdout already bound to a Tee instance.")
        if self.stdout is not None:
            raise ValueError("stdout already bound.")
        self.stdout = sys.stdout
        sys.stdout = self

    def unbind_stdout(self):
        if self.stdout is None:
            raise ValueError("stdout is not bound.")
        sys.stdout = self.stdout
