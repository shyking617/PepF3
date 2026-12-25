from pathlib import Path

import jax
import numpy as np
import pytest
from flax import serialization

from pepf3 import load
from pepf3.checkpoint import import_model


def test_model_roundtrip(water_model, tmp_path):
    original = load(water_model)
    with pytest.raises(ValueError, match="model"):
        original.save(tmp_path / "wrong.bin")
    path = tmp_path / "roundtrip.model"
    original.save(path)
    restored = load(path)
    assert original.energy_terms == restored.energy_terms
    assert jax.tree.structure(original.variables) == jax.tree.structure(restored.variables)
    for a, b in zip(jax.tree.leaves(original.variables), jax.tree.leaves(restored.variables)):
        np.testing.assert_array_equal(a, b)


def test_import_is_lossless_and_exclusive(water_model, tmp_path):
    source = tmp_path / "checkpoint.msgpack"
    source.write_bytes(water_model.read_bytes())
    path = import_model(source, tmp_path / "weights" / "imported.model")
    assert source.read_bytes() == path.read_bytes()
    with pytest.raises(FileExistsError):
        import_model(source, path)
    source.write_bytes(serialization.msgpack_serialize({"unrelated": 7}))
    with pytest.raises(ValueError):
        import_model(source, tmp_path / "invalid.model")
    assert not (tmp_path / "invalid.model").exists()


def test_reference_tables():
    import pepf3
    physics = Path(pepf3.__file__).parent / "models" / "physics"
    assert (physics / "nlh_coeffs.dat").is_file()
    with np.load(physics / "ref_data_d3.npz", allow_pickle=False) as data:
        assert data["REF_C6"].shape == (104, 104, 7, 7)
