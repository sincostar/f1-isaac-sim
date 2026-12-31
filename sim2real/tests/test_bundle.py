"""Model and replay inputs that must work in a source-only checkout."""
from __future__ import annotations

import json

import numpy as np
import pytest

from sim2real.model import DATA, Kinematics
from sim2real.policy import FLAPS, ShadowCarton
from sim2real.projection import align_depth, intrinsics
from . import replay_check


@pytest.mark.parametrize("live", [True, False])
def test_bundled_fk_and_camera_signs(live):
    robot = Kinematics(live=live)
    q = robot.joint_positions()
    q[robot.names.index("head_joint_3")] = 0.3
    camera = robot.fk(q, camera=True)
    normal = robot.fk(q)
    assert not np.allclose(camera["Head_link"], normal["Head_link"])
    q[robot.names.index("head_joint_3")] = -0.3
    np.testing.assert_allclose(camera["Head_link"], robot.fk(q)["Head_link"])
    for side in "lr":
        wrist = robot.links[robot.wrist[side]]
        np.testing.assert_allclose(camera[wrist], normal[wrist])


@pytest.mark.parametrize("case", ["f5", "f4", "f2s"])
def test_shadow_angles_only_need_json(case):
    path = DATA / "replay" / case / "replay.json"
    phases = json.loads(path.read_text(encoding="utf8"))["phases"]
    replay = ShadowCarton(None, phases)
    assert set(replay.angles) == set(FLAPS)
    initial = replay.angles.copy()
    for phase, data in phases.items():
        replay.advance(phase)
        for flap, value in data["angles"].items():
            assert replay.angle(flap) == value
    assert replay.angles != initial


def test_missing_optional_recording_explains_next_step(capsys):
    with pytest.raises(SystemExit) as exc:
        replay_check.main(["stabilized", "--frames-dir", str(DATA / "absent")])
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert "90-head.jpg" in message and "--frames-dir" in message
    assert "pytest sim2real/tests" in message


def test_projection_uses_nearest_valid_z_and_pixel_centers():
    depth = dict(k=[100, 0, 0, 0, 100, 0, 0, 0, 1], d=[0] * 5, distortion_model="plumb_bob")
    color = dict(depth, k=[1, 0, 0, 0, 1, 0, 0, 0, 1], width=2, height=1)
    z = np.array([[1.5, 0.75, np.nan, 0]], np.float32)
    out = align_depth(z, depth, color, np.eye(4))
    np.testing.assert_allclose(out, [[0.75, 0.0]])
    assert intrinsics(color)[0] == (1.0, 1.0, 0.5, 0.5)
