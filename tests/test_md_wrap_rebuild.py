from pathlib import Path

from pepf3.md import dynamic
from pepf3.md.utils import us
from pepf3.utils.input_parser import parse_input


def test_md_wrap_requests_one_rebuild(monkeypatch, tmp_path, water_model):
    examples = Path(__file__).resolve().parent / "fixtures"
    water = examples / "watersmall"
    lines = (water / "watersmall.xyz").read_text().splitlines()
    xyz = tmp_path / "water.xyz"
    xyz.write_text("\n".join(["9", *lines[1:10], ""]))
    config = parse_input(water / "input.fnl", us=us)
    config["xyz_input/file"] = str(xyz)
    config["model_file"] = str(water_model)
    config.update(wrap_box=True, nsteps=5, nprint=1, nsummary=5, random_seed=42,
                  nblist_stride=20, tdump=2 * config["dt"])
    initialize = dynamic.initialize_dynamics
    rebuild_requests = []

    def observe_steps(*args, **kwargs):
        step, *rest = initialize(*args, **kwargs)

        def observed(i, state, system, conformation, force_preprocess=False):
            rebuild_requests.append(force_preprocess)
            return step(i, state, system, conformation, force_preprocess)
        return (observed, *rest)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dynamic, "initialize_dynamics", observe_steps)
    dynamic.dynamic(config, "cpu", "float32")
    assert rebuild_requests == [False, False, True, False, True]
