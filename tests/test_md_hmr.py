import numpy as np
import pytest

from pepf3.md.initial import repartition_hydrogen_mass
from pepf3.md.utils import load_dynamics_restart, save_dynamics_restart


def test_bonded_hmr(tmp_path):
    path = tmp_path / "bonds.txt"
    path.write_text("2 0\n1 0\n4 3\n")
    mass = np.array([16., 1., 1., 12., 1., 23., 35.])
    species = np.array([8, 1, 1, 6, 1, 11, 17])
    new = repartition_hydrogen_mass(mass, species, 2., path)
    np.testing.assert_array_equal(new, [12., 3., 3., 10., 3., 23., 35.])
    assert new[:3].sum() == mass[:3].sum()
    assert new[3:5].sum() == mass[3:5].sum()
    data = dict(name=str(tmp_path / "test"), nat=len(mass), species=species, hmr_masses=new)
    save_dynamics_restart(data, dict(coordinates=None),
                          dict(preproc_state={}, dt=1., istep=1, start_time_ps=0.), dict(vel=None))
    load_dynamics_restart(data)
    del data["hmr_masses"]
    with pytest.raises(ValueError, match="HMR"):
        load_dynamics_restart(data)


@pytest.mark.parametrize("pairs", ["1 0", "1 0\n1 0", "1 0\n2 1", "1 0\n2 -1",
                                   "1 0\n2 3", "1 0\n2 0.1", "1 0\n2 nan"])
def test_invalid_bonds(tmp_path, pairs):
    path = tmp_path / "bonds.txt"
    path.write_text(pairs)
    with pytest.raises(ValueError):
        repartition_hydrogen_mass(np.array([16., 1., 1.]), np.array([8, 1, 1]), 2., path)


def test_nonpositive_mass(tmp_path):
    path = tmp_path / "bonds.txt"
    path.write_text("1 0\n2 0")
    with pytest.raises(ValueError, match="nonpositive"):
        repartition_hydrogen_mass(np.array([16., 1., 1.]), np.array([8, 1, 1]), 8., path)
