"""Shared collision registry and the interactive TCP clearance guard."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cap.robot.clearance import arm_body_gaps, body_boxes_at
from cap.robot.policy_f1_free import LocalArms
from cap.robot.profiles import get_profile
from cap.tcp.motion import guard


@pytest.mark.parametrize("phase,checker", [
    ("OuterFrontFlap.brace.approach", "opening"),
    ("InnerLeftFlap.align", "opening"),
    ("transfer.withdraw", "full"),
])
def test_local_preflight_checks_tabletop_throughout_route(phase, checker):
    origin = np.array([.73, .29, 0.])
    rotation = Rotation.from_euler("z", 8., degrees=True)
    frame = SimpleNamespace(origin=origin, rotation=rotation,
                            visual=SimpleNamespace(table_z=.605, yaw=rotation.as_rotvec()[2]))
    calls = []

    def check(kind):
        def preflight(goals, panels, *, table_z):
            calls.append((kind, goals, panels(0), table_z))
        return preflight

    robot = SimpleNamespace(
        wait=None, parameters=None, joint_positions=None, execute_planned=None,
        preflight_sequence=check("full"), preflight_opening_sequence=check("opening"),
    )
    goal = (np.array([.1, .2, .8]), Rotation.identity(), 0.)
    checkpoints = [(phase, "r", goal, 200)]
    LocalArms(robot, frame).preflight_sequence(checkpoints, [dict(hinge=goal[0])])

    [(kind, goals, panels, table_z)] = calls
    assert kind == checker
    assert table_z == pytest.approx(.607)
    np.testing.assert_allclose(goals[0][2][0], origin + rotation.apply(goal[0]))
    np.testing.assert_allclose(panels[0]["hinge"], goals[0][2][0])


@pytest.mark.parametrize("measured_length,accepted", [(.400, True), (.340, False)])
def test_closed_lid_reacquisition_after_slide(monkeypatch, measured_length, accepted):
    from cap.robot import flap_vision

    carton = flap_vision.VisualCarton.__new__(flap_vision.VisualCarton)
    carton.dimensions = (.400, .300, .300)
    carton.table_z = .605
    carton.center = [.725, .205]
    carton.yaw = np.deg2rad(18.)
    carton.camera_origins = {}
    cloud = np.zeros((300, 3))
    carton._views = lambda: {"head": cloud}
    carton._place_hinges()
    before = carton.center.copy()
    hinge = carton.hinge_position("OuterFrontFlap")

    def measured(points, table):
        assert points is cloud and table == carton.table_z
        return (measured_length, .300, .300, .150, .150), np.array([.681, .233]), .05

    monkeypatch.setattr(flap_vision, "localize_se2", measured)
    assert not carton.refresh_pose()["updated"]
    result = carton.refresh_pose(closed_lid=True, max_step_m=.12)
    assert result["updated"] is accepted
    assert result["pose_source"] == ("closed_lid" if accepted else None)
    assert carton.center == ([.681, .233] if accepted else before)
    assert np.array_equal(hinge, carton.hinge_position("OuterFrontFlap")) != accepted


@pytest.mark.parametrize("robot, count, torso", [("f1", 26, "body_link_5"), ("g2", 17, "body_link5")])
def test_body_registry_and_shoulder_exclusions(robot, count, torso):
    profile = get_profile(robot)
    assert len(set(profile.body_collision_links)) == count
    assert all(profile.side_of_link(name) is None for name in profile.body_collision_links)
    assert profile.is_body_link("base_link") and profile.is_body_link(torso)
    for side in "lr":
        first, second, *distal = profile.arm_link_names(side)
        expected = {(first, torso)}
        if robot == "f1":
            mount = f"{profile._prefix(side)}_base"
            assert profile.is_body_link(mount)
            expected.update(((first, mount), (second, mount), (second, torso)))
        assert set(profile.ignored_body_collision_pairs(side)) == expected
        assert not profile.is_ignored_body_collision(first, "base_link")
        for arm in distal + profile.checked_wrist_attachment_links(side):
            assert all(not profile.is_ignored_body_collision(arm, body) for body in profile.body_collision_links)


def test_tcp_torso_clearance_and_articulated_body_frames():
    profile = get_profile("f1")
    arm_names = {side: profile.arm_link_names(side)[4] for side in "lr"}
    links = ["body_link_5", arm_names["l"], arm_names["r"]]
    frames = np.array([[0., 0, 0, 0, 0, 0, 1], [.4, 0, 0, 0, 0, 0, 1], [-.4, 0, 0, 0, 0, 0, 1]])
    local = (np.zeros(3), np.eye(3), np.full(3, .1))
    body = {0: (local,)}

    def arms(side, q, _, poses):
        index = links.index(arm_names[side])
        p = poses[index, :3] + np.array([-q[0] if side == "l" else 0., 0., 0.])
        return {arm_names[side]: (p, *local[1:])}

    def packed(side, *args):
        return (arm_names[side],), tuple(x[None] for x in arms(side, *args)[arm_names[side]])

    robot = SimpleNamespace(profile=profile, limits=np.array([[-1., 1.]]), _planned_boxes=arms,
                            planned_arm_body_boxes=packed, body_boxes=lambda tf: body_boxes_at(links, tf, body))
    q = np.zeros(1)
    assert guard(robot, q, q, frames, []) == pytest.approx(.2)
    for displacement in (.199, .28):
        with pytest.raises(ValueError, match="躯干.*body_link_5"):
            guard(robot, np.array([displacement]), q, frames, [])
    moved_together = frames.copy()
    moved_together[:, 0] += .25
    assert guard(robot, q, q, frames, [], moved_together) == pytest.approx(.2)
    moved_together[0, 0] += .21
    with pytest.raises(ValueError, match="躯干.*body_link_5"):
        guard(robot, q, q, frames, [], moved_together)


def test_nearest_query_preserves_sat_minimum_and_all_overlaps():
    profile = get_profile("f1")
    rng = np.random.default_rng(730)
    def boxes(count):
        return (rng.normal(0, .2, (count, 3)), Rotation.random(count, random_state=rng).as_matrix(),
                rng.uniform(.025, .15, (count, 3)))

    names = tuple(profile.arm_link_names("l") + profile.arm_link_names("r"))
    arm = boxes(len(names))
    body = profile.body_collision_links, boxes(len(profile.body_collision_links))
    for margin in (None, .015):
        exact = arm_body_gaps(profile, names, arm, body, margin)
        near = arm_body_gaps(profile, names, arm, body, margin, nearest=True)
        assert near.min() == pytest.approx(exact.min())
        np.testing.assert_array_equal(near <= 0, exact <= 0)
