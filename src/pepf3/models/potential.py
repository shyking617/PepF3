from typing import Any, Sequence, Callable, Union, Optional, Tuple, Dict
from copy import deepcopy
import dataclasses
from collections import OrderedDict

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from flax import serialization
from flax.core.frozen_dict import freeze, unfreeze, FrozenDict
from ..utils.atomic_units import au

from .preprocessing import (
    GraphGenerator,
    PreprocessingChain,
    JaxConverter,
    atom_unpadding,
    check_input,
    convert_to_jax,
    convert_to_numpy,
)
from .modules import MODULES, PREPROCESSING, PotentialModules


@dataclasses.dataclass
class Potential:
    """
    Static wrapper for Potential models

    The underlying model is a `pepf3.models.modules.PotentialModules` built from the `modules` dictionary
    which references registered modules in `pepf3.models.modules.MODULES` and provides the parameters for initialization.

    Since the model is static and contains variables, it must be initialized right away with either
    `example_data`, `variables` or `rng_key`. If `variables` is provided, it is used directly. If `example_data`
    is provided, the model is initialized with `example_data` and the resulting variables are stored
    in the wrapper. If only `rng_key` is provided, the model is initialized with a dummy system and the resulting.

    Multi-head support:
    For multi-dataset training, set `num_heads` > 1 and provide `task_key` to specify the input field
    containing task IDs. Each head has independent parameters in the output layers (e.g., MultiHeadEnergyNet).
    The model architecture (encoder) is shared across all heads.
    """

    cutoff: Union[float, None]
    modules: PotentialModules
    variables: Dict
    preprocessing: PreprocessingChain
    _apply: Callable[[Dict, Dict], Dict]
    _total_energy: Callable[[Dict, Dict], Tuple[jnp.ndarray, Dict]]
    _energy_and_forces: Callable[[Dict, Dict], Tuple[jnp.ndarray, jnp.ndarray, Dict]]
    _input_args: Dict
    _graphs_properties: Dict
    preproc_state: Dict
    energy_terms: Optional[Sequence[str]] = None
    _initializing: bool = True
    use_atom_padding: bool = False
    num_heads: int = 1
    """Number of independent energy heads for multi-dataset training."""
    task_key: Optional[str] = None
    """Key in input data for task assignment (per-sample task ID for multi-head mode)."""

    def __init__(
        self,
        cutoff: float,
        modules: OrderedDict,
        preprocessing: OrderedDict = OrderedDict(),
        example_data=None,
        rng_key: Optional[jax.random.PRNGKey] = None,
        variables: Optional[dict] = None,
        energy_terms: Optional[Sequence[str]] = None,
        use_atom_padding: bool = False,
        graph_config: Dict = {},
        energy_unit: str = "Ha",
        num_heads: int = 1,
        task_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Initialize the Potential model

        Arguments:
        ----------
        cutoff: float
            The cutoff radius for the model
        modules: OrderedDict
            The dictionary defining the sequence of PepF3 modules and their parameters.
        preprocessing: OrderedDict
            The dictionary defining the sequence of preprocessing modules and their parameters.
        example_data: dict
            Example data to initialize the model. If not provided, a dummy system is generated.
        rng_key: jax.random.PRNGKey
            The random key to initialize the model. If not provided, jax.random.PRNGKey(0) is used (should be avoided).
        variables: dict
            The variables of the model (i.e. weights, biases and all other tunable parameters).
            If not provided, the variables are initialized (usually at random)
        energy_terms: Sequence[str]
            The energy terms in the model output that will be summed to compute the total energy.
            If None, the total energy is always zero (useful for non-PES models).
        use_atom_padding: bool
            If True, the model will use atom padding for the input data.
            This is useful when one plans to frequently change the number of atoms in the system (for example during training).
        graph_config: dict
            Edit the graph configuration. Mostly used to change a long-range cutoff as a function of a simulation box size.
        num_heads: int
            Number of independent energy heads for multi-dataset training. Default is 1 (single head).
            When num_heads > 1, use MultiHeadEnergyNet or MultiHeadLinear in modules config for independent head parameters.
        task_key: str
            Key in input data for task assignment. Required when num_heads > 1.
            The value should be an integer array of task IDs (0 to num_heads-1) per system or per atom.

        """
        self._input_args = {
            "cutoff": cutoff,
            "modules": OrderedDict(modules),
            "preprocessing": OrderedDict(preprocessing),
            "energy_unit": energy_unit,
            "num_heads": num_heads,
            "task_key": task_key,
        }
        self.energy_unit = energy_unit
        self.Ha_to_model_energy = au.get_multiplier(energy_unit)
        self.cutoff = cutoff
        self.energy_terms = energy_terms
        self.use_atom_padding = use_atom_padding
        self.num_heads = num_heads
        self.task_key = task_key
        self.default_task = None  # Default task ID for inference (set via set_default_task)
        self.default_fidelity = None  # Default fidelity ID for inference

        # add non-differentiable/non-jittable modules
        preprocessing = deepcopy(preprocessing)
        if cutoff is None:
            preprocessing_modules = []
        else:
            prep_keys = list(preprocessing.keys())
            graph_params = {"cutoff": cutoff, "graph_key": "graph"}
            if len(prep_keys) > 0 and prep_keys[0] == "graph":
                graph_params = {
                    **graph_params,
                    **preprocessing.pop("graph"),
                }
            graph_params = {**graph_params, **graph_config}

            preprocessing_modules = [
                GraphGenerator(**graph_params),
            ]

        for name, params in preprocessing.items():
            key = str(params.pop("module_name")) if "module_name" in params else name
            key = str(params.pop("FID")) if "FID" in params else key
            mod = PREPROCESSING[key.upper()](**freeze(params))
            preprocessing_modules.append(mod)

        self.preprocessing = PreprocessingChain(
            tuple(preprocessing_modules), use_atom_padding
        )
        graphs_properties = self.preprocessing.get_graphs_properties()
        self._graphs_properties = freeze(graphs_properties)
        # add preprocessing modules that should be differentiated/jitted
        mods = [(JaxConverter, {})] + self.preprocessing.get_processors()
        # mods = self.preprocessing.get_processors(return_list=True)

        # build the model
        modules = deepcopy(modules)
        modules_names = []
        for name, params in modules.items():
            key = str(params.pop("module_name")) if "module_name" in params else name
            key = str(params.pop("FID")) if "FID" in params else key
            if name in modules_names:
                raise ValueError(f"Module {name} already exists")
            modules_names.append(name)
            params["name"] = name
            mod = MODULES[key.upper()]
            fields = [f.name for f in dataclasses.fields(mod)]
            if "_graphs_properties" in fields:
                params["_graphs_properties"] = graphs_properties
            if "_energy_unit" in fields:
                params["_energy_unit"] = energy_unit
            mods.append((mod, params))

        self.modules = PotentialModules(mods)

        self.__apply = self.modules.apply
        self._apply = jax.jit(self.modules.apply)

        self.set_energy_terms(energy_terms)

        # initialize the model

        inputs, rng_key = self.reinitialize_preprocessing(rng_key, example_data)

        if variables is not None:
            self.variables = variables
        elif rng_key is not None:
            self.variables = self.modules.init(rng_key, inputs)
        else:
            raise ValueError(
                "Either variables or a jax.random.PRNGKey must be provided for initialization"
            )

        self._initializing = False

    def set_energy_terms(
        self, energy_terms: Union[Sequence[str], None], jit: bool = True
    ) -> None:
        """Set the energy terms to be computed by the model and prepare the energy and force functions."""
        object.__setattr__(self, "energy_terms", energy_terms)
        if isinstance(energy_terms, str):
            energy_terms = [energy_terms]

        if energy_terms is None or len(energy_terms) == 0:

            def total_energy(variables, data):
                out = self.__apply(variables, data)
                coords = out["coordinates"]
                nsys = out["natoms"].shape[0]
                nat = coords.shape[0]
                dtype = coords.dtype
                e = jnp.zeros(nsys, dtype=dtype)
                eat = jnp.zeros(nat, dtype=dtype)
                out["total_energy"] = e
                out["atomic_energies"] = eat
                return e, out

            def energy_and_forces(variables, data):
                e, out = total_energy(variables, data)
                f = jnp.zeros_like(out["coordinates"])
                out["forces"] = f
                return e, f, out

            def energy_and_forces_and_virial(variables, data):
                e, f, out = energy_and_forces(variables, data)
                v = jnp.zeros(
                    (out["natoms"].shape[0], 3, 3), dtype=out["coordinates"].dtype
                )
                out["virial_tensor"] = v
                return e, f, v, out

        else:
            # build the energy and force functions
            def total_energy(variables, data):
                out = self.__apply(variables, data)
                atomic_energies = 0.0
                system_energies = 0.0
                species = out["species"]
                nsys = out["natoms"].shape[0]
                for term in self.energy_terms:
                    e = out[term]
                    if e.ndim > 1 and e.shape[-1] == 1:
                        e = jnp.squeeze(e, axis=-1)
                    if e.shape[0] == nsys and nsys != species.shape[0]:
                        system_energies += e
                        continue
                    assert e.shape == species.shape
                    atomic_energies += e
                # atomic_energies = jnp.squeeze(atomic_energies, axis=-1)
                if isinstance(atomic_energies, jnp.ndarray):
                    if "true_atoms" in out:
                        atomic_energies = jnp.where(
                            out["true_atoms"], atomic_energies, 0.0
                        )
                    atomic_energies = atomic_energies.flatten()
                    assert atomic_energies.shape == out["species"].shape
                    out["atomic_energies"] = atomic_energies
                    energies = jax.ops.segment_sum(
                        atomic_energies,
                        data["batch_index"],
                        num_segments=len(data["natoms"]),
                    )
                else:
                    energies = 0.0

                if isinstance(system_energies, jnp.ndarray):
                    if "true_sys" in out:
                        system_energies = jnp.where(
                            out["true_sys"], system_energies, 0.0
                        )
                    out["system_energies"] = system_energies

                out["total_energy"] = energies + system_energies
                return out["total_energy"], out

            def energy_and_forces(variables, data):
                def _etot(variables, coordinates):
                    energy, out = total_energy(
                        variables, {**data, "coordinates": coordinates}
                    )
                    return energy.sum(), out

                de, out = jax.grad(_etot, argnums=1, has_aux=True)(
                    variables, data["coordinates"]
                )
                out["forces"] = -de

                return out["total_energy"], out["forces"], out

            # def energy_and_forces_and_virial(variables, data):
            #     x = data["coordinates"]
            #     batch_index = data["batch_index"]
            #     if "cells" in data:
            #         cells = data["cells"]
            #         ## cells is a nbatchx3x3 matrix which lines are cell vectors (i.e. cells[0,0,:] is the first cell vector of the first system)

            #         def _etot(variables, coordinates, cells):
            #             reciprocal_cells = jnp.linalg.inv(cells)
            #             energy, out = total_energy(
            #                 variables,
            #                 {
            #                     **data,
            #                     "coordinates": coordinates,
            #                     "cells": cells,
            #                     "reciprocal_cells": reciprocal_cells,
            #                 },
            #             )
            #             return energy.sum(), out

            #         (dedx, dedcells), out = jax.grad(_etot, argnums=(1, 2), has_aux=True)(
            #             variables, x, cells
            #         )
            #         f= -dedx
            #         out["forces"] = f
            #     else:
            #         _,f,out = energy_and_forces(variables, data)

            #     vir = -jax.ops.segment_sum(
            #         f[:, :, None] * x[:, None, :],
            #         batch_index,
            #         num_segments=len(data["natoms"]),
            #     )

            #     if "cells" in data:
            #         # dvir = jax.vmap(jnp.matmul)(dedcells, cells.transpose(0, 2, 1))
            #         dvir = jnp.einsum("...ki,...kj->...ij", dedcells, cells)
            #         nsys = data["natoms"].shape[0]
            #         if cells.shape[0]==1 and nsys>1:
            #             dvir = dvir / nsys
            #         vir = vir + dvir

            #     out["virial_tensor"] = vir

            #     return out["total_energy"], f, vir, out

            def energy_and_forces_and_virial(variables, data):
                x = data["coordinates"]
                scaling = jnp.asarray(
                    np.eye(3)[None, :, :].repeat(data["natoms"].shape[0], axis=0)
                )
                def _etot(variables, coordinates, scaling):
                    batch_index = data["batch_index"]
                    coordinates = jax.vmap(jnp.matmul)(
                        coordinates, scaling[batch_index]
                    )
                    inputs = {**data, "coordinates": coordinates}
                    if "cells" in data:
                        ## cells is a nbatchx3x3 matrix which lines are cell vectors (i.e. cells[0,0,:] is the first cell vector of the first system)
                        cells = jax.vmap(jnp.matmul)(data["cells"], scaling)
                        reciprocal_cells = jnp.linalg.inv(cells)
                        inputs["cells"] = cells
                        inputs["reciprocal_cells"] = reciprocal_cells
                    energy, out = total_energy(variables, inputs)
                    return energy.sum(), out

                (dedx, vir), out = jax.grad(_etot, argnums=(1, 2), has_aux=True)(
                    variables, x, scaling
                )
                f = -dedx
                out["forces"] = f
                out["virial_tensor"] = vir

                return out["total_energy"], f, vir, out

        object.__setattr__(self, "_total_energy_raw", total_energy)
        if jit:
            object.__setattr__(self, "_total_energy", jax.jit(total_energy))
            object.__setattr__(self, "_energy_and_forces", jax.jit(energy_and_forces))
            object.__setattr__(
                self,
                "_energy_and_forces_and_virial",
                jax.jit(energy_and_forces_and_virial),
            )
        else:
            object.__setattr__(self, "_total_energy", total_energy)
            object.__setattr__(self, "_energy_and_forces", energy_and_forces)
            object.__setattr__(
                self, "_energy_and_forces_and_virial", energy_and_forces_and_virial
            )

    def get_gradient_function(
        self,
        *gradient_keys: Sequence[str],
        jit: bool = True,
        variables_as_input: bool = False,
    ):
        """Return a function that computes the energy and the gradient of the energy with respect to the keys in gradient_keys"""

        def _energy_gradient(variables, data):
            def _etot(variables, inputs):
                if "strain" in inputs:
                    scaling = inputs["strain"]
                    batch_index = data["batch_index"]
                    coordinates = inputs["coordinates"] if "coordinates" in inputs else data["coordinates"]
                    coordinates = jax.vmap(jnp.matmul)(
                        coordinates, scaling[batch_index]
                    )
                    inputs = {**inputs, "coordinates": coordinates}
                    if "cells" in inputs or "cells" in data:
                        cells = inputs["cells"] if "cells" in inputs else data["cells"]
                        cells = jax.vmap(jnp.matmul)(cells, scaling)
                        inputs["cells"] = cells
                if "cells" in inputs:
                    reciprocal_cells = jnp.linalg.inv(inputs["cells"])
                    inputs = {**inputs, "reciprocal_cells": reciprocal_cells}
                energy, out = self._total_energy_raw(variables, {**data, **inputs})
                return energy.sum(), out

            if "strain" in gradient_keys and "strain" not in data:
                data = {**data, "strain": jnp.array(np.eye(3)[None, :, :].repeat(data["natoms"].shape[0], axis=0))}
            inputs = {k: data[k] for k in gradient_keys}
            de, out = jax.grad(_etot, argnums=1, has_aux=True)(variables, inputs)

            return (
                out["total_energy"],
                de,
                {**out, **{"dEd_" + k: de[k] for k in gradient_keys}},
            )

        if variables_as_input:
            energy_gradient = _energy_gradient
        else:

            def energy_gradient(data):
                return _energy_gradient(self.variables, data)

        if jit:
            return jax.jit(energy_gradient)
        else:
            return energy_gradient

    def _expand_integer_conditioning(
        self, inputs: Dict[str, Any], key: str
    ) -> Dict[str, Any]:
        """Expand integer conditioning labels to per-atom arrays when needed."""
        if key not in inputs or "species" not in inputs:
            return inputs

        value = inputs[key]
        nat = inputs["species"].shape[0]
        batch_index = inputs.get("batch_index", None)

        if np.isscalar(value):
            inputs[key] = jnp.full(nat, int(value), dtype=jnp.int32)
            return inputs

        value = jnp.asarray(value, dtype=jnp.int32)
        if value.ndim == 0:
            inputs[key] = jnp.full(nat, int(value), dtype=jnp.int32)
        elif value.shape[0] != nat and batch_index is not None:
            inputs[key] = value[batch_index]
        else:
            inputs[key] = value
        return inputs

    def _get_num_fidelities(self) -> Optional[int]:
        """Return the configured number of fidelities if present in the model config."""
        for name, params in self._input_args["modules"].items():
            if not isinstance(params, dict):
                continue
            module_id = str(params.get("FID", params.get("module_name", name))).upper()
            if module_id == "FIDELITY_TAG_ENCODING":
                num_fidelities = params.get("num_fidelities", None)
                return None if num_fidelities is None else int(num_fidelities)
        return None

    def preprocess(self,use_gpu=False, verbose=False,**inputs) -> Dict[str, Any]:
        """apply preprocessing to the input data

        !!! This is not a pure function => do not apply jax transforms !!!

        Integer conditioning handling:
        - For multi-head models, 'task' defaults to 0 unless a default task is set.
        - If 'task' or 'fidelity' is given as an integer, it is expanded to per-atom IDs.
        - If 'task' or 'fidelity' is given per-system (shape: [nsys]), it is expanded
          to per-atom using batch_index.
        """
        default_task = getattr(self, "default_task", None)
        default_fidelity = getattr(self, "default_fidelity", None)

        if self.num_heads > 1 and "task" not in inputs:
            if default_task is not None:
                inputs["task"] = default_task
            else:
                inputs["task"] = 0
        if default_fidelity is not None and "fidelity" not in inputs:
            inputs["fidelity"] = default_fidelity

        if "task" in inputs:
            inputs = self._expand_integer_conditioning(inputs, "task")
        if "fidelity" in inputs:
            inputs = self._expand_integer_conditioning(inputs, "fidelity")

        if self.preproc_state is None:
            out, _ = self.reinitialize_preprocessing(example_data=inputs)
        elif use_gpu:
            do_check_input = self.preproc_state.get("check_input", True)
            if do_check_input:
                inputs = check_input(inputs)
            preproc_state, inputs = self.preprocessing.atom_padding(
                self.preproc_state, inputs
            )
            inputs = self.preprocessing.process(preproc_state, inputs)
            preproc_state, state_up, out, overflow = (
                self.preprocessing.check_reallocate(
                    preproc_state, inputs
                )
            )
            if verbose and overflow:
                print("GPU preprocessing: nblist overflow => reallocating nblist")
                print("size updates:", state_up)
        else:
            preproc_state, out = self.preprocessing(self.preproc_state, inputs)

        object.__setattr__(self, "preproc_state", preproc_state)
        return out

    def reinitialize_preprocessing(
        self, rng_key: Optional[jax.random.PRNGKey] = None, example_data=None
    ) -> None:
        ### TODO ###
        if rng_key is None:
            rng_key_pre = jax.random.PRNGKey(0)
        else:
            rng_key, rng_key_pre = jax.random.split(rng_key)

        if example_data is None:
            rng_key_sys, rng_key_pre = jax.random.split(rng_key_pre)
            example_data = self.generate_dummy_system(rng_key_sys, n_atoms=10)

        preproc_state, inputs = self.preprocessing.init_with_output(example_data)
        object.__setattr__(self, "preproc_state", preproc_state)
        return inputs, rng_key

    def __call__(self, variables: Optional[dict] = None, gpu_preprocessing=False,**inputs) -> Dict[str, Any]:
        """Apply the Potential model (preprocess + modules)

        !!! This is not a pure function => do not apply jax transforms !!!
        if you want to apply jax transforms, use  self._apply(variables, inputs) which is pure and preprocess the input using self.preprocess

        Integer conditioning inference:
        - 'task' supports explicit input, default_task, or implicit task 0 in multi-head mode.
        - 'fidelity' supports explicit input or default_fidelity.
        """
        if variables is None:
            variables = self.variables

        inputs = self.preprocess(use_gpu=gpu_preprocessing,**inputs)
        output = self._apply(variables, inputs)
        if self.use_atom_padding:
            output = atom_unpadding(output)
        return output

    def set_default_task(self, task_id: int) -> None:
        """Set the default task ID for inference.

        Args:
            task_id: The task ID to use for all subsequent inference calls.
                     Must be in range [0, num_heads-1].
        """
        if self.num_heads == 1:
            print("Warning: set_default_task has no effect for single-head models (num_heads=1)")
            return
        assert 0 <= task_id < self.num_heads, f"task_id must be in [0, {self.num_heads-1}]"
        object.__setattr__(self, "default_task", task_id)

    def with_task(self, task_id: int):
        """Return a context for inference with a specific task ID.

        Usage:
            with model.with_task(1):
                e, f, out = model.energy_and_forces(**data)

        Args:
            task_id: The task ID to use for inference.

        Returns:
            A context manager that sets the default task for the duration.
        """
        from contextlib import contextmanager

        @contextmanager
        def task_context():
            old_task = getattr(self, "default_task", None)
            self.set_default_task(task_id)
            try:
                yield
            finally:
                if old_task is not None:
                    object.__setattr__(self, "default_task", old_task)
                elif hasattr(self, "default_task"):
                    delattr(self, "default_task")

        return task_context()

    def set_default_fidelity(self, fidelity_id: int) -> None:
        """Set the default fidelity ID for subsequent inference calls."""
        num_fidelities = self._get_num_fidelities()
        if num_fidelities is not None:
            assert 0 <= fidelity_id < num_fidelities, (
                f"fidelity_id must be in [0, {num_fidelities - 1}]"
            )
        object.__setattr__(self, "default_fidelity", int(fidelity_id))

    def with_fidelity(self, fidelity_id: int):
        """Return a context for inference with a specific fidelity ID."""
        from contextlib import contextmanager

        @contextmanager
        def fidelity_context():
            old_fidelity = getattr(self, "default_fidelity", None)
            self.set_default_fidelity(fidelity_id)
            try:
                yield
            finally:
                if old_fidelity is not None:
                    object.__setattr__(self, "default_fidelity", old_fidelity)
                elif hasattr(self, "default_fidelity"):
                    delattr(self, "default_fidelity")

        return fidelity_context()

    def total_energy(
        self, variables: Optional[dict] = None, unit: Union[float, str] = None, gpu_preprocessing=False,**inputs
    ) -> Tuple[jnp.ndarray, Dict]:
        """compute the total energy of the system

        !!! This is not a pure function => do not apply jax transforms !!!
        if you want to apply jax transforms, use self._total_energy(variables, inputs) which is pure and preprocess the input using self.preprocess
        """
        if variables is None:
            variables = self.variables
        inputs = self.preprocess(use_gpu=gpu_preprocessing,**inputs)
        # def print_shape(path,value):
        #     if isinstance(value,jnp.ndarray):
        #         print(path,value.shape)
        #     else:
        #         print(path,value)
        # jax.tree_util.tree_map_with_path(print_shape,inputs)
        _, output = self._total_energy(variables, inputs)
        if self.use_atom_padding:
            output = atom_unpadding(output)
        e = output["total_energy"]
        if unit is not None:
            model_energy_unit = self.Ha_to_model_energy
            if isinstance(unit, str):
                unit = au.get_multiplier(unit)
            e = e * (unit / model_energy_unit)
        return e, output

    def prepare_inference(self, preprocessed_inputs, backend="auto"):
        """Freeze a preprocessed graph for mean energy and forces at fixed connectivity."""
        from ..inference import FixedGraph

        return FixedGraph(self, preprocessed_inputs, backend)

    def energy_and_forces(
        self, variables: Optional[dict] = None, unit: Union[float, str] = None,gpu_preprocessing=False,**inputs
    ) -> Tuple[jnp.ndarray, jnp.ndarray, Dict]:
        """compute the total energy and forces of the system

        !!! This is not a pure function => do not apply jax transforms !!!
        if you want to apply jax transforms, use  self._energy_and_forces(variables, inputs) which is pure and preprocess the input using self.preprocess
        """
        if variables is None:
            variables = self.variables
        inputs = self.preprocess(use_gpu=gpu_preprocessing,**inputs)
        _, _, output = self._energy_and_forces(variables, inputs)
        if self.use_atom_padding:
            output = atom_unpadding(output)
        e = output["total_energy"]
        f = output["forces"]
        if unit is not None:
            model_energy_unit = self.Ha_to_model_energy
            if isinstance(unit, str):
                unit = au.get_multiplier(unit)
            e = e * (unit / model_energy_unit)
            f = f * (unit / model_energy_unit)
        return e, f, output

    def energy_and_forces_and_virial(
        self, variables: Optional[dict] = None, unit: Union[float, str] = None,gpu_preprocessing=False, **inputs
    ) -> Tuple[jnp.ndarray, jnp.ndarray, Dict]:
        """compute the total energy and forces of the system

        !!! This is not a pure function => do not apply jax transforms !!!
        if you want to apply jax transforms, use  self._energy_and_forces_and_virial(variables, inputs) which is pure and preprocess the input using self.preprocess
        """
        if variables is None:
            variables = self.variables
        inputs = self.preprocess(use_gpu=gpu_preprocessing,**inputs)
        _, _, _, output = self._energy_and_forces_and_virial(variables, inputs)
        if self.use_atom_padding:
            output = atom_unpadding(output)
        e = output["total_energy"]
        f = output["forces"]
        v = output["virial_tensor"]
        if unit is not None:
            model_energy_unit = self.Ha_to_model_energy
            if isinstance(unit, str):
                unit = au.get_multiplier(unit)
            e = e * (unit / model_energy_unit)
            f = f * (unit / model_energy_unit)
            v = v * (unit / model_energy_unit)
        return e, f, v, output

    def remove_atom_padding(self, output):
        """remove atom padding from the output"""
        return atom_unpadding(output)

    def get_model(self) -> Tuple[PotentialModules, Dict]:
        """return the model and its variables"""
        return self.modules, self.variables

    def get_preprocessing(self) -> Tuple[PreprocessingChain, Dict]:
        """return the preprocessing chain and its state"""
        return self.preprocessing, self.preproc_state

    def __setattr__(self, __name: str, __value: Any) -> None:
        if __name == "variables":
            if __value is not None:
                if not (
                    isinstance(__value, dict)
                    or isinstance(__value, OrderedDict)
                    or isinstance(__value, FrozenDict)
                ):
                    raise ValueError(f"{__name} must be a dict")
                object.__setattr__(self, __name, JaxConverter()(__value))
            else:
                raise ValueError(f"{__name} cannot be None")
        elif __name == "preproc_state":
            if __value is not None:
                if not (
                    isinstance(__value, dict)
                    or isinstance(__value, OrderedDict)
                    or isinstance(__value, FrozenDict)
                ):
                    raise ValueError(f"{__name} must be a FrozenDict")
                object.__setattr__(self, __name, freeze(JaxConverter()(__value)))
            else:
                raise ValueError(f"{__name} cannot be None")

        elif self._initializing:
            object.__setattr__(self, __name, __value)
        else:
            raise ValueError(f"{__name} attribute of Potential model is immutable.")

    def generate_dummy_system(
        self, rng_key: jax.random.PRNGKey, box_size=None, n_atoms: int = 10
    ) -> Dict[str, Any]:
        """
        Generate dummy system for initialization
        """
        if box_size is None:
            box_size = 2 * self.cutoff
            for g in self._graphs_properties.values():
                cutoff = g["cutoff"]
                if cutoff is not None:
                    box_size = min(box_size, 2 * g["cutoff"])
        coordinates = np.array(
            jax.random.uniform(rng_key, (n_atoms, 3), maxval=box_size), dtype=np.float64
        )
        species = np.ones((n_atoms,), dtype=np.int32)
        batch_index = np.zeros((n_atoms,), dtype=np.int32)
        fidelity = np.zeros((n_atoms,), dtype=np.int32)
        natoms = np.array([n_atoms], dtype=np.int32)
        return {
            "species": species,
            "coordinates": coordinates,
            # "graph": graph,
            "batch_index": batch_index,
            "fidelity": fidelity,
            "natoms": natoms,
        }

    def summarize(
        self, rng_key: jax.random.PRNGKey = None, example_data=None, **kwargs
    ) -> str:
        """Summarize the model architecture and parameters"""
        if rng_key is None:
            head = "Summarizing with example data:\n"
            rng_key = jax.random.PRNGKey(0)
        if example_data is None:
            head = "Summarizing with dummy 10 atoms system:\n"
            rng_key, rng_key_sys = jax.random.split(rng_key)
            example_data = self.generate_dummy_system(rng_key_sys, n_atoms=10)
        rng_key, rng_key_pre = jax.random.split(rng_key)
        _, inputs = self.preprocessing.init_with_output(example_data)
        return head + nn.tabulate(self.modules, rng_key, **kwargs)(inputs)

    def to_dict(self,convert_numpy=False):
        """return a dictionary representation of the model"""
        if convert_numpy:
            variables = convert_to_numpy(self.variables)
        else:
            variables = deepcopy(self.variables)
        return {
            **self._input_args,
            "energy_terms": self.energy_terms,
            "variables": variables,
            "num_heads": self.num_heads,
            "task_key": self.task_key,
        }

    def save(self, filename):
        """Write a portable MessagePack checkpoint with a .model extension."""
        if not str(filename).endswith(".model"):
            raise ValueError("Expected a .model output path")
        state_dict = self.to_dict(convert_numpy=False)
        state_dict["preprocessing"] = [
            [k, v] for k, v in state_dict["preprocessing"].items()
        ]
        state_dict["modules"] = [[k, v] for k, v in state_dict["modules"].items()]
        with open(filename, "wb") as f:
            f.write(serialization.msgpack_serialize(state_dict))

    @classmethod
    def load(
        cls,
        filename,
        use_atom_padding=False,
        graph_config={},
    ):
        """load a model from a file"""
        filename_str = str(filename)
        do_pickle = filename_str.endswith(".pkl") or filename_str.endswith(".pickle")
        if do_pickle:
            import pickle
            with open(filename, "rb") as f:
                state_dict = pickle.load(f)
                state_dict["variables"] = convert_to_jax(state_dict["variables"])
        else:
            with open(filename, "rb") as f:
                state_dict = serialization.msgpack_restore(f.read())
        state_dict["preprocessing"] = {k: v for k, v in state_dict["preprocessing"]}
        state_dict["modules"] = {k: v for k, v in state_dict["modules"]}
        return cls(
            **state_dict,
            graph_config=graph_config,
            use_atom_padding=use_atom_padding,
        )
