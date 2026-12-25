from functools import partial

import ase
import ase.calculators.calculator
import ase.units
import numpy as np
import jax.numpy as jnp
from . import Potential
from .models.preprocessing import convert_to_jax
from typing import Sequence, Union, Optional
from ase.stress import full_3x3_to_voigt_6_stress
import jax
from .utils.atomic_units import au


@partial(jax.jit, static_argnums=0)
def _properties_only(evaluate, variables, inputs):
    *properties, output = evaluate(variables, inputs)
    mask = {"true_atoms": output["true_atoms"]} if "true_atoms" in output else {}
    return (*properties, mask)


class PepF3Calculator(ase.calculators.calculator.Calculator):
    """Potential calculator for ASE.

    Arguments:
    ----------
    model: str or Potential
        The path to the model or the model itself.
    use_atom_padding: bool, default=False
        Whether to use atom padding or not. Atom padding is useful to prevent recompiling the model if the number of atoms changes. If the number of atoms is expected to be fixed, it is recommended to set this to False.
    gpu_preprocessing: bool, default=False
        Whether to preprocess the data on the GPU or not. This is useful for large systems, but may not be necessary (or even slower) for small systems.
    atoms: ase.Atoms, default=None
        The atoms object to be used for the calculation. If provided, the calculator will be initialized with the atoms object.
    verbose: bool, default=False
        Whether to print nblist update information or not.
    energy_terms: list of str, default=None
        The energy terms to include in the total energy. If None, this will default to the energy terms defined in the model.
    """

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        model: Union[str, Potential],
        gpu_preprocessing: bool = False,
        atoms: Optional[ase.Atoms] = None,
        verbose: bool = False,
        energy_terms: Optional[Sequence[str]] = None,
        use_float64: bool = False,
        matmul_prec: Optional[str] = None,
        save_raw_output: bool = False,
        **kwargs
    ):
        super().__init__()
        if use_float64:
            jax.config.update("jax_enable_x64", True)
        if matmul_prec is not None:
            assert matmul_prec in [
                "default",
                "high",
                "highest",
            ], "matmul_prec should be one of 'default', 'high', 'highest'"
            jax.config.update("jax_default_matmul_precision", matmul_prec)

        if isinstance(model, Potential):
            self.model = model
        else:
            self.model = Potential.load(model, **kwargs)
        if energy_terms is not None:
            self.model.set_energy_terms(energy_terms)
        self.dtype = "float64" if use_float64 else "float32"
        self.gpu_preprocessing = gpu_preprocessing
        self.verbose = verbose
        self._pepf3_inputs = None
        self._raw_inputs = None
        self.save_raw_output = save_raw_output

        model_unit = au.get_multiplier(self.model.energy_unit)
        self.energy_conv = ase.units.Hartree / model_unit
        if atoms is not None:
            self.preprocess(atoms)

    def calculate(
        self,
        atoms=None,
        properties=["energy"],
        system_changes=ase.calculators.calculator.all_changes,
    ):
        super().calculate(atoms, properties, system_changes)
        inputs = self.preprocess(self.atoms, system_changes=system_changes)
        total_charge = self.atoms.get_initial_charges().sum()
        inputs["total_charge"] = int(total_charge)

        def evaluate(fn):
            if self.save_raw_output:
                return fn(self.model.variables, inputs)
            return _properties_only(fn, self.model.variables, inputs)

        results = {}
        if "stress" in properties:
            e, f, virial, output = evaluate(self.model._energy_and_forces_and_virial)
            volume = self.atoms.get_volume()
            stress = np.asarray(virial)[0] * self.energy_conv / volume
            results["stress"] = full_3x3_to_voigt_6_stress(stress)
            results["forces"] = np.asarray(f) * self.energy_conv
        elif "forces" in properties:
            e, f, output = evaluate(self.model._energy_and_forces)
            results["forces"] = np.asarray(f) * self.energy_conv
        else:
            e, output = evaluate(self.model._total_energy)

        results["energy"] = float(np.asarray(e)[0]) * self.energy_conv
        if self.model.use_atom_padding and "forces" in results:
            mask = np.asarray(output["true_atoms"])
            results["forces"] = results["forces"][mask]

        if self.save_raw_output:
            results["raw_output"] = output

        self.results.update(results)

    def preprocess(self, atoms, system_changes=ase.calculators.calculator.all_changes):

        arrays = jnp if self.gpu_preprocessing else np
        force_cpu_preprocessing = False
        if self._raw_inputs is None:
            force_cpu_preprocessing = True
            cell = np.asarray(atoms.get_cell(complete=True).array, dtype=self.dtype)
            pbc = np.asarray(atoms.get_pbc(), dtype=bool)
            if np.all(pbc):
                use_pbc = True
            elif np.any(pbc):
                raise NotImplementedError("PBC should be activated in all directions.")
            else:
                use_pbc = False

            species = np.asarray(atoms.get_atomic_numbers(), dtype=np.int32)
            coordinates = np.asarray(atoms.get_positions(), dtype=self.dtype)
            natoms = np.array([len(species)], dtype=np.int32)
            batch_index = np.array([0] * len(species), dtype=np.int32)

            inputs = {
                "species": species,
                "coordinates": coordinates,
                "natoms": natoms,
                "batch_index": batch_index,
            }
            if use_pbc:
                reciprocal_cell = np.linalg.inv(cell)
                inputs["cells"] = cell.reshape(1, 3, 3)
                inputs["reciprocal_cells"] = reciprocal_cell.reshape(1, 3, 3)
            self._raw_inputs = convert_to_jax(inputs) if self.gpu_preprocessing else inputs
        else:
            if "cell" in system_changes:
                pbc = np.asarray(atoms.get_pbc(), dtype=bool)
                if np.all(pbc):
                    use_pbc = True
                elif np.any(pbc):
                    raise NotImplementedError(
                        "PBC should be activated in all directions."
                    )
                else:
                    use_pbc = False
                if use_pbc:
                    cell = np.asarray(
                        atoms.get_cell(complete=True).array, dtype=self.dtype
                    )
                    reciprocal_cell = np.linalg.inv(cell)
                    self._raw_inputs["cells"] = arrays.asarray(cell.reshape(1, 3, 3))
                    self._raw_inputs["reciprocal_cells"] = arrays.asarray(
                        reciprocal_cell.reshape(1, 3, 3)
                    )
                elif "cells" in self._raw_inputs:
                    del self._raw_inputs["cells"]
                    del self._raw_inputs["reciprocal_cells"]
            if "numbers" in system_changes:
                self._raw_inputs["species"] = arrays.asarray(
                    atoms.get_atomic_numbers(), dtype=jnp.int32
                )
                self._raw_inputs["natoms"] = arrays.array(
                    [len(self._raw_inputs["species"])], dtype=np.int32
                )
                self._raw_inputs["batch_index"] = arrays.array(
                    [0] * len(self._raw_inputs["species"]), dtype=np.int32
                )
                force_cpu_preprocessing = True
            if "positions" in system_changes:
                self._raw_inputs["coordinates"] = arrays.asarray(
                    atoms.get_positions(), dtype=self.dtype
                )

        if self.gpu_preprocessing and not force_cpu_preprocessing:
            _, inputs = self.model.preprocessing.atom_padding(
                self.model.preproc_state, self._raw_inputs
            )
            inputs = {**self._pepf3_inputs, **inputs}

            inputs = self.model.preprocessing.process(self.model.preproc_state, inputs)
            self.model.preproc_state, state_up, inputs, overflow = (
                self.model.preprocessing.check_reallocate(
                    self.model.preproc_state, inputs
                )
            )
            self._pepf3_inputs = inputs
            if self.verbose and overflow:
                print("Potential nblist overflow => reallocating nblist")
                print("  size updates:", state_up)
        else:
            self._pepf3_inputs = self.model.preprocess(**self._raw_inputs)

        return self._pepf3_inputs
