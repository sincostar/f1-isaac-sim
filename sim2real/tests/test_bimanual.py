"""d8da48e synchronized planning and transport boundary regression tests."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim2real.model import DATA, _zip39
from sim2real.perception import Cameras
from sim2real.policy import Shadow, ShadowCarton, policy_f1, policy_f1_free
from sim2real.robot import CheckedModel, Robot, SynchronizedMotionUnsupported
from cap.robot.attempts import Attempts
from cap.robot.interface import ReachabilityError
from cap.robot.flap_vision import FLAPS
from .test_control import writes


def goals(model, jaw=0.0):
    return {s: (*model.pose(s), jaw) for s in "lr"}


def simple_ik(model, monkeypatch, deg=3.0):
    def solve(phase, s, goal, q, transforms, *, diagnostics, **kwargs):
        diagnostics.append((0.0003, 0.4, 11.0))
        target = q[model.arm[s]].copy()
        target[0] += math.radians(deg)
        return target

    monkeypatch.setattr(model, "_arm_solution", solve)


@pytest.fixture
def model():
    return CheckedModel(live=True)


def test_mixed_state_and_return_to_measured_joints(model, monkeypatch):
    simple_ik(model, monkeypatch)
    initial = model.joint_positions()
    home = goals(model)
    action = goals(model, 0.012)
    rows = [
        ("prepare", "l", action["l"], 24),
        ("slide", "lr", action, 24),
        ("park", "lr", home, 48),
    ]
    plan, quality = model.preflight_sequence(
        iter(rows), lambda i: [], table_z=0.724, return_to_start=True
    )
    assert quality[:2] == pytest.approx((0.0003, 0.4))
    assert quality[2] > 0 and 0 < quality[3] < 0.3
    np.testing.assert_array_equal(model.q, initial)
    assert plan[0][4].shape == (7,)
    for s in "lr":
        assert plan[1][4][s].shape == plan[1][5][s].shape == (8,)
        assert plan[1][4][s][7] == pytest.approx(0.012)
        np.testing.assert_array_equal(plan[1][4][s], plan[2][5][s])
        np.testing.assert_array_equal(plan[2][4][s][:7], initial[model.arm[s]])
    assert plan[1][5]["l"][7] == 0.012
    np.testing.assert_array_equal(plan[1][5]["l"][:7], plan[0][4])
    model.execute_planned(plan)
    np.testing.assert_array_equal(model.q[:22], initial[:22])
    np.testing.assert_array_equal(model.q[22:], np.zeros(4))


@pytest.mark.parametrize("offset,angle", [(0.0011, 0), (0, 0.51)])
def test_return_goal_tolerance(model, offset, angle):
    home = goals(model)
    pos, rot, jaw = home["r"]
    home["r"] = (pos + [0, 0, offset], rot * Rotation.from_euler("x", angle, degrees=True), jaw)
    with pytest.raises(ReachabilityError, match="starting pose") as error:
        model.preflight_sequence([("park", "lr", home, 12)], [], return_to_start=True)
    assert error.value.details["waypoint_index"] == 0 and error.value.details["side"] == "r"


def test_invalid_dual_checkpoint(model):
    home = goals(model)
    for checks in ([], [("park", "l", home["l"], 20)]):
        with pytest.raises(ValueError, match="final dual"):
            model.preflight_sequence(checks, [], return_to_start=True)
    with pytest.raises(ValueError, match="arm goal"):
        model.preflight_sequence([("park", "lr", {"l": home["l"]}, 20)], [])
    with pytest.raises(ReachabilityError, match="jaw"):
        model.preflight_sequence([("park", "lr", goals(model, 0.03), 20)], [], return_to_start=True)


def test_claws_match_verified_collision_mesh_and_fk(model):
    base = model.q.copy()
    q = base.copy()
    for s in "lr":
        q[model.arm[s][1]] += 0.11
        for blade in "DU":
            q[model.names.index(f"{s.upper()}_{blade}_Claw_Joint")] = 0.013
    frames = model.fk(q)
    sizes = {
        "L_U": [0.052126089, 0.036825003, 0.030000001],
        "L_D": [0.028450003, 0.023750022, 0.029999975],
        "R_U": [0.035800001, 0.036824987, 0.030000001],
        "R_D": [0.044776090, 0.023750007, 0.029999975],
    }
    for s in "lr":
        boxes = model._planned_boxes(s, q, base, model.transforms(base), include_claws=True)
        for blade in "DU":
            name = f"{s.upper()}_{blade}_Claw_Link"
            center, axes, half = boxes[name]
            tf = frames[name]
            expected = tf[:3, 3] + tf[:3, :3] @ model.perception_bounds[model.links.index(name)][0]
            np.testing.assert_allclose(center, expected, atol=1e-7)
            np.testing.assert_allclose(axes, tf[:3, :3], atol=1e-7)
            np.testing.assert_allclose(half, sizes[name[:3]], atol=1e-8)


def test_table_floor(model):
    row = ("home", "lr", goals(model), 10)
    _, quality = model.preflight_sequence([row], [], table_z=0.724, return_to_start=True)
    assert quality[-1] > 0
    with pytest.raises(ReachabilityError) as exc:
        model.preflight_sequence([row], [], table_z=1.5, return_to_start=True)
    assert exc.value.details["obstacle"] == "worktable"
    assert exc.value.details["clearance_mm"] <= 0


def test_both_jaws_share_arm_interpolation(model, monkeypatch):
    simple_ik(model, monkeypatch, deg=2.0)
    action = goals(model, 0.012)
    action["r"] = (*action["r"][:2], 0.020)
    plan, _ = model.preflight_sequence([("slide", "lr", action, 16)], [])
    initial = model.q.copy()
    samples = []
    model.pulse = lambda: samples.append(model.q.copy())
    model.execute_planned(plan)
    samples.append(model.q)
    assert len(samples) == 5
    for i, q in enumerate(samples):
        np.testing.assert_allclose(q, initial + (model.q - initial) * (i / 4), atol=1e-12)
    np.testing.assert_allclose(model.q[22:], [0.012, 0.012, 0.020, 0.020])
    with pytest.raises(ValueError, match="start mismatch"):
        model.execute_planned(plan)


def test_interarm_collision_only_at_midpoint(model, monkeypatch):
    simple_ik(model, monkeypatch, deg=1.9)
    base = model.q.copy()

    def crossing(s, q, *args, include_claws):
        assert include_claws
        fraction = (q[model.arm[s][0]] - base[model.arm[s][0]]) / math.radians(1.9)
        x = (fraction - 0.5) * (0.4 if s == "l" else -0.4)
        return {s + "-tool": (np.array([x, 0, 1]), np.eye(3), np.full(3, 0.01))}

    monkeypatch.setattr(model, "_planned_boxes", crossing)
    with pytest.raises(ReachabilityError) as caught:
        model.preflight_sequence([("slide", "lr", goals(model), 20)], [])
    d = caught.value.details
    assert (d["side"], d["link"], d["obstacle"]) == ("lr", "l-tool", "r-tool")
    assert d["sample_fraction"] == pytest.approx(0.5)


def test_padded_wall_and_link_specific_contact(model, monkeypatch):
    def boxes(s, *args, **kw):
        return {
            s + "_claw": (np.array([0 if s == "l" else 1, 0.0, 1.0]), np.eye(3), np.full(3, 0.01))
        }

    monkeypatch.setattr(model, "_planned_boxes", boxes)
    row = ("pinch", "lr", goals(model), 8)
    wall = dict(name="wall", box=([0.03, 0.0, 1.0], np.eye(3), [0.01] * 3))

    def run(ob):
        return model.preflight_sequence([row], [ob], return_to_start=True)[1][-1]

    assert run(wall) == pytest.approx(0.002)
    with pytest.raises(ReachabilityError, match="wall"):
        run(dict(wall, padding=0.003, allowed_links=["r_claw"]))
    assert run(dict(wall, padding=0.003, allowed_links=["l_claw"])) > 0.8
    flap = dict(
        name="flap", hinge=[0.0, 0.0, 1.0], angle=(-5.0, 10.0), flap_axis="y", inward_sign=1
    )
    with pytest.raises(ReachabilityError, match="flap"):
        run(flap)


def test_clearance_ranked_by_actual_policy(model, monkeypatch):
    simple_ik(model, monkeypatch, 0.0)
    events = []
    attempts = Attempts(model, None, events.append)
    opening = policy_f1.Opening(model, None, attempts)
    goal = goals(model)["l"]
    # select() belongs to the policy. Feed it measured gaps from real sweeps.
    checked = []

    def boxes(s, *args, **kw):
        return {
            s + "_tool": (np.array([0 if s == "l" else 1, 0.0, 1.0]), np.eye(3), np.full(3, 0.01))
        }

    monkeypatch.setattr(model, "_planned_boxes", boxes)

    def candidate(side, route, panels, intervals, **kw):
        checked.append(route)
        wall = dict(name="wall", box=([panels[route], 0.0, 1.0], np.eye(3), [0.01] * 3))
        return model.preflight_sequence([(route, side, goal, 8)], [wall])

    monkeypatch.setattr(opening, "check", candidate)
    configs = {"tight": 0.030, "wide": 0.045, "last": 0.040}

    def choose(threshold):
        return opening.select(
            FLAPS[2], "l", [(k, k, None) for k in configs], configs, prefer_clearance=threshold
        )

    _, first = choose(0.0)
    assert first == "tight" and checked == ["tight"]
    checked.clear()
    assert choose(0.015)[1] == "wide" and checked == ["tight", "wide"]
    checked.clear()
    _, best = choose(1.0)
    assert checked == list(configs)
    gaps = {k: candidate("l", k, configs, None)[1][-1] for k in configs}
    assert best == "wide" and gaps["wide"] > gaps["last"] > gaps["tight"]
    assert events[-1]["clearance_above_buffer_mm"] == round(1000 * gaps[best], 2)


@pytest.mark.parametrize("prefix", [True, False])
def test_mixed_rpc_plan_blocked_before_any_command(robot, site, monkeypatch, prefix):
    robot.verify()
    simple_ik(robot, monkeypatch)
    events = []
    robot.emit = events.append
    goal = goals(robot, 0.01)
    plan, _ = robot.preflight_sequence(
        [("first", "r", goal["r"], 20), ("cradle", "lr", goal, 30)], []
    )
    with pytest.raises(SynchronizedMotionUnsupported):
        robot.execute_planned(iter(plan[:1] if prefix else plan))
    assert not writes(site)
    assert events[-1]["event"] == "motion_blocked" and events[-1]["phase"] == "cradle"
    with pytest.raises(ValueError, match="interlock"):
        robot.execute_planned([])
    assert not writes(site)


def test_shadow_real_reposition_plan(site, inference):
    events = []
    from sim2real.rpc_client import RPCClient

    with RPCClient(site.url) as client:
        robot = Robot(client, site.cfg, emit=events.append)
        robot.verify()
        live = Cameras(robot).localize()
        live.center = [0.68, 0.265]
        live.yaw = 0.05
        live._place_hinges()
        phases = json.loads((DATA / "replay/f5/replay.json").read_text())["phases"]
        visual = ShadowCarton(live, phases)
        shadow = Shadow(robot, visual)
        baseline = shadow.q.copy()
        op = policy_f1_free.StabilizedOpening(
            shadow, visual, Attempts(shadow, visual, events.append)
        )
        plan, quality = op.reposition_plan(
            np.array([0.68, 0.265, 0.05]),
            np.array([0.68, 0.24, 0.0]),
            op.panels(),
            0.848,
            0.047,
            94.0,
            0.17,
        )
        assert len(plan) == 16 and all(row[1] == "lr" for row in plan)
        # The rolled tools turn outside the rim before descent and after lift.
        assert plan[0][2]["r"][0][0] > plan[1][2]["r"][0][0] + .09
        assert quality[3] == pytest.approx(0.00365462, abs=0.0001)
        poses = []
        shadow.pulse = lambda: poses.append(shadow.q.copy())
        shadow.execute_planned(plan[:4])
        assert all(
            np.linalg.norm(shadow.q[shadow.arm[s]] - baseline[shadow.arm[s]]) > 0.1 for s in "lr"
        )
        for s in "lr":
            arm = shadow.arm[s]
            assert np.max(np.abs(np.diff(np.asarray(poses)[:, arm], axis=0))) <= 0.0200001
        shadow.execute_planned(plan[4:])
        np.testing.assert_array_equal(shadow.q[:22], baseline[:22])
        np.testing.assert_array_equal(robot.joint_positions(), baseline)
        paired = [e for e in events if e["event"] == "shadow"]
        assert len(paired) == len(plan) and all(
            e["synchronized"] and not e["rpc_executable"] for e in paired
        )
        assert all(path == "observations/snapshot" for path, _ in writes(site))


def test_python39_strict_zip():
    assert list(_zip39("lr", [1, 2], strict=True)) == [("l", 1), ("r", 2)]
    with pytest.raises(ValueError):
        list(_zip39("lr", [1], strict=True))
