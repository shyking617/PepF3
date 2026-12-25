"""Resume boundaries for the optional training package."""
import shutil

import jax
import pytest

pytest.importorskip("torch")
from pepf3.training.training import train


def test_completed_run_does_not_repeat_last_epoch(tmp_path, water_model):
    checkpoint = {"training": {"epoch": 2, "restore_count": 0}}
    kwargs = dict(
        rng=jax.random.PRNGKey(0),
        parameters={"training": {"max_epochs": 2}},
        output_directory=str(tmp_path),
        restart_checkpoint=checkpoint,
    )
    with pytest.raises(FileNotFoundError, match="latest_model.model"):
        train(**kwargs)
    shutil.copyfile(water_model, tmp_path / "latest_model.model")
    _, path = train(**kwargs)
    assert path == str(tmp_path / "final_model.model")
    assert (tmp_path / "final_model.model").exists()
    assert not (tmp_path / "metrics.traj").exists()
