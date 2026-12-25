from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from pepf3 import Potential
from pepf3.ase import PepF3Calculator


@pytest.mark.parametrize("padding,accelerated_graph", [(True, False), (False, True)])
def test_ase_properties_match_raw_output(padding, accelerated_graph, water_model):
    checkpoint = water_model
    model = Potential.load(checkpoint, use_atom_padding=padding)
    atoms = Atoms("OH2", positions=[[0., 0., 0.], [.96, 0., 0.], [-.24, .93, 0.]],
                  cell=[12., 12., 12.], pbc=True)
    compact, full = [
        PepF3Calculator(model, gpu_preprocessing=accelerated_graph, save_raw_output=raw,
                         matmul_prec="highest") for raw in (False, True)
    ]
    for property_name in ("energy", "forces", "stress"):
        atoms.positions[1, 0] += .001
        for calculator in (compact, full):
            atoms.calc = calculator
            calculator.get_property(property_name, atoms)
        assert "raw_output" not in compact.results
        assert "graph" in full.results["raw_output"]
        for key in compact.results:
            np.testing.assert_allclose(compact.results[key], full.results[key],
                                       rtol=1.e-5, atol=2.e-5)
        if property_name != "energy":
            assert compact.results["forces"].shape == (len(atoms), 3)
