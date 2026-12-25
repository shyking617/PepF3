from io import StringIO

import numpy as np

from pepf3.utils.io import (
    write_extxyz_frame,
    write_velocity_xyz_frame,
    write_xyz_frame,
)


def test_travis_velocity_and_position_xyz_frames_are_synchronized():
    symbols = ["H", "O"]
    positions = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    velocities = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])
    velocity_file = StringIO()
    position_file = StringIO()

    write_velocity_xyz_frame(
        velocity_file,
        symbols,
        velocities,
        properties={"Time_ps": 1.25, "vel_unit": "Angstrom/ps"},
    )
    write_xyz_frame(
        position_file,
        symbols,
        positions,
        properties={"Time_ps": 1.25},
    )

    velocity_lines = velocity_file.getvalue().splitlines()
    position_lines = position_file.getvalue().splitlines()
    assert velocity_lines[:2] == [
        "2",
        "Time_ps=1.25 vel_unit=Angstrom/ps",
    ]
    assert position_lines[:2] == ["2", "Time_ps=1.25"]
    assert len(velocity_lines) == len(position_lines) == 4


def test_extxyz_can_include_velocities():
    output = StringIO()
    write_extxyz_frame(
        output,
        ["H"],
        np.array([[1.0, 2.0, 3.0]]),
        velocities=np.array([[0.1, 0.2, 0.3]]),
        pbc=True,
    )

    lines = output.getvalue().splitlines()
    assert 'pbc="T T T"' in lines[1]
    assert "Properties=species:S:1:pos:R:3:vel:R:3" in lines[1]
    assert len(lines[2].split()) == 7
