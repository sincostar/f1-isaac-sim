"""Body collision cases using the checked deployment bundle and measured FK."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cap.robot.interface import ReachabilityError
from sim2real.planning import SequenceModel
from sim2real.model import MAPPING
from cap.robot.policy_f1_free import StabilizedOpening, FLAPS


HEAD = [-81.373, 108.389, 51.26, 123.085, 2.067, -50, -80]
POSES = {
    "upright": ([-152.908, -18.991, 43.254, 134.846, -63.212, -50, -80],
                [-86.111, -34.585, 117.445, 134.846, 7.516, -50, -80]),
    "crank_605": ([-18.745, 102.955, -14.708, 134.846, 83.869, -50, -80],
                  [-6.823, 119.846, 62.848, 76.152, -71.549, -50, -80]),
    "yaw_twisted": ([-56.805, 40.089, 32.672, 134.846, -76.546, -50, -80],
                    [-27.756, 119.846, 48.524, 81.04, -74.781, -50, -80]),
}


def model_at(posture):
    model = SequenceModel(live=True)
    if posture != "upright":
        for i, degrees in enumerate((-1., -21.4105, 23.4105), start=1):
            model.q[model.names.index(f"body_joint_{i}")] = np.deg2rad(degrees)
    if posture == "yaw_twisted":
        for name, radians in (("body_joint_4", .28), ("body_joint_5", -.34), ("head_joint_3", -.13)):
            model.q[model.names.index(name)] = radians
    return model


@pytest.mark.parametrize("posture", POSES)
@pytest.mark.parametrize("obstacle", ("Head_link", "body_link_5", "body_link_4"))
@pytest.mark.parametrize("mode", ("single", "single_extended", "bimanual"))
def test_joint_sweep_rejects_exact_body_link(monkeypatch, posture, obstacle, mode):
    model = model_at(posture)
    targets = dict(zip(("Head_link", "body_link_5", "body_link_4"), (HEAD, *POSES[posture])))

    def solve(phase, side, goal, q, transforms, *, preflight, state, diagnostics, **options):
        diagnostics.append((0., 0., 5.))
        return np.deg2rad(targets[obstacle]) if side == "l" else q[model.arm[side]]

    monkeypatch.setattr(model, "_arm_solution", solve)
    goals = {s: (*model.pose(s), 0.) for s in "lr"}
    side, goal = ("lr", goals) if mode == "bimanual" else ("l", goals["l"])
    floor = {"table_z": 0.} if mode == "single_extended" else {}
    with pytest.raises(ReachabilityError) as caught:
        model.preflight_sequence([("synthetic", side, goal, 20)], [], **floor)
    evidence = caught.value.details
    assert (evidence["reason"], evidence["obstacle"]) == ("swept_collision", obstacle)
    assert model.profile.side_of_link(evidence["link"]) == "l"
    assert 0 < evidence["sample_fraction"] < 1
    assert evidence["clearance_mm"] <= 0


@pytest.mark.parametrize("posture", POSES)
def test_ready_flap_and_bimanual_clearance(posture):
    model = model_at(posture)
    start = model.joint_positions()
    goal_q = start.copy()
    goal_q[model.arm["l"]] = [-1.18017, .78899, .91143, 1.81545, -.51315, -.281, -1.12884]
    frames = model.transforms(goal_q)
    p, r = frames[model.wrist["l"], :3], Rotation.from_quat(frames[model.wrist["l"], 3:])
    flap = p+r.apply(model.tips["l"]), model._tool_orientation("l", r), .012
    home = {side: (*model.pose(side), 0.) for side in "lr"}
    rows = [("ready", "lr", home, 20), ("flap", "l", flap, 50), ("return", "lr", home, 50)]
    plan, quality = model.preflight_sequence(rows, [], return_to_start=True)
    assert len(plan) == len(rows) and quality[-1] > 0


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("side", ["l", "r"])
def test_rolled_wrist_geometry(live, side):
    model = SequenceModel(live=live)
    q = model.joint_positions()
    frames = model.fk(q)
    wrist = frames[model.profile.wrist_link_name(side)]
    point, tool = model.pose(side)
    roll = Rotation.from_euler("z", 90 if side == "l" else -90, degrees=True)
    closed = MAPPING["wrist_to_tip"][side.upper()]["closed"]
    np.testing.assert_allclose(model.data["wrist_to_tip_by_side_m"][side], closed["wrist_to_tip_m"])
    np.testing.assert_allclose(model.profile.wrist_to_contact_m[side], closed["contact_center_m"])
    np.testing.assert_allclose(tool.as_matrix(), wrist[:3, :3] @ roll.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(point - tool.apply(model.tool_offsets[side]), wrist[:3, 3], atol=1e-12)
    camera = model.data["cameras"]["left" if side == "l" else "right"]
    mount = np.linalg.inv(wrist) @ frames[camera["parent"]]
    np.testing.assert_allclose(mount, camera["link7_T_mount"], atol=1e-12)
    optical = mount @ camera["local"] @ np.diag([1, -1, -1, 1])
    np.testing.assert_allclose(optical, camera["link7_T_optical"], atol=1e-12)
    for name, degrees in MAPPING["ready_pose_degrees"].items():
        assert q[model.names.index(name)] == pytest.approx(np.deg2rad(degrees), abs=1e-7)


@pytest.mark.parametrize("posture,table,dimensions,start", [
    ("crank_605", .605, (.400, .302, .300), (.725, .206, 18.)),
    ("upright", .722, (.396, .304, .297), (.640, .210, -15.)),
])
def test_skewed_cradle_sweep_and_return(posture, table, dimensions, start):
    model = model_at(posture)
    op = StabilizedOpening.__new__(StabilizedOpening)
    op.world_robot = model
    op.carton = SimpleNamespace(dimensions=dimensions, visual=SimpleNamespace(table_z=table))
    length, width, height = dimensions
    panels = []
    for i, name in enumerate(FLAPS):
        sign = 1 if i % 2 else -1
        hinge = ([0., sign*(width/2 + .0018), table+height+.0075] if i < 2
                 else [sign*length/2, 0., table+height])
        panels.append(dict(name=name, hinge=np.array(hinge), inward_sign=-sign,
                           flap_axis="y" if i < 2 else "x", depth=width/2,
                           half_width=length/2 if i < 2 else width/2,
                           angle=(9., 19.) if i < 2 else (13., 23.)))
    pose = np.r_[start[:2], np.deg2rad(start[2])]
    plan, quality = op.reposition_plan(pose, np.array([.68, .24, 0.]), panels,
                                       table + .42*height, .047, 94., skewed=True)
    assert quality[-1] > 0 and plan[-1][0] == "reposition.park"
    for side in "lr":
        np.testing.assert_allclose(plan[-1][4][side][:7], model.q[model.arm[side]])
