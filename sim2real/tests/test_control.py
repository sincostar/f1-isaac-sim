from __future__ import annotations

import time

import numpy as np
import pytest

from sim2real.rpc_client import RPCClient, HTTPError, ControlOutcomeUnknownError, RPCError
from sim2real.feedback import STROKE
from sim2real.robot import Robot


def writes(site):
    return [(path, body) for method, path, body in site.log if method == "POST"]


def short_plan(robot, monkeypatch, sides="l", jaw=0.0, deg=2.5):
    # Select a deterministic IK branch to isolate execution from the solver.
    def solve(phase, side, goal, q, transforms, *, diagnostics, **kwargs):
        diagnostics.append((0.0, 0.0, 10.0))
        target = q[robot.arm[side]].copy()
        target[0] += np.radians(deg)
        return target

    monkeypatch.setattr(robot, "_arm_solution", solve)
    checks = [("probe", s, (*robot.pose(s), jaw), 120) for s in sides]
    return robot.preflight_sequence(checks, [])[0]


def test_mapping_and_fk(site, robot):
    site.opening.update(left=50, right=100)
    q = robot.verify()
    assert len(q) == len(robot.parameters().joint_names) == 26
    assert robot.parameters().gripper_unit == "prismatic_m"
    np.testing.assert_array_equal(q[:22], site.model.q[:22])
    np.testing.assert_allclose(q[22:], [0.02, 0.02, STROKE["r"], STROKE["r"]])
    np.testing.assert_allclose(robot.pose("l")[0], site.model.pose("l")[0])
    np.testing.assert_allclose(
        site.model.fk(q, base=True)[robot.feedback.flange["l"]][:3, 3],
        [0.36942577, 0.38539849, 0.90229587],
        atol=1e-7,
    )
    assert not writes(site)


@pytest.mark.parametrize(
    "path,keys,value",
    [
        ("state", "service.mode", "stop_only"),
        ("state", "service.stage", "OBSERVING"),
        ("state", "control.available", False),
        ("state", "control.control_epoch", None),
        ("state", "powered", False),
        ("state", "execution.value.command", "RUNNING"),
        ("state", "devices.head.joints.source.age_ms", 151),
        ("state", "devices.body.joints.source.stamp_ns", 0),
        ("state", "devices.left_arm.joints.source.quality", "STALE"),
        ("state", "devices.right_arm.joints.value.position", [0] * 6),
        ("state", "devices.left_gripper.gripper_state.value.initialized", False),
        ("state", "devices.right_gripper.gripper_state.value.opening", 101),
        ("state", "devices.right_arm.pose.value.frame", "world"),
        ("state", "devices.left_arm.pose.value.values", [0, 0, 0, 1, 0, 0, 0]),
        ("state", "devices.left_arm.pose.value.values", [0] * 7),
        ("state", "control_samples.left_arm.valid_for_ms", 0.000001),
        ("state", "control_samples.left_arm.control_epoch", 8),
        ("state", "control_samples.left_arm.instance_id", "another"),
        ("state", "control_samples.right_arm.baseline.axis_order", list(reversed(range(7)))),
        ("state", "control_samples.left_arm.baseline.joints", [0.0] * 7),
        ("tools/left_arm/tcp", "current_preset", "other"),
        ("tools/right_arm/tcp", "current.value.tcp.translation_m", [0.0, 0.0, 0.1]),
        ("limits", "parts.right_arm.quality", "UNKNOWN"),
        ("limits", "parts.left_arm.controller.joint_bounds", [[-0.1, 0.1]] * 7),
        ("limits", "parts.left_arm.policy.rules.max_speed_scale", 0),
    ],
)
def test_refuse_invalid_feedback(site, robot, path, keys, value):
    def change(p, data):
        if p == path:
            *parents, last = keys.split(".")
            for key in parents:
                data = data[key]
            data[last] = value

    site.change = change
    with pytest.raises(ValueError):
        robot.verify()
    assert not writes(site)


def test_sequential_fresh_binding_and_jaws(site, robot, monkeypatch):
    site.cfg["max_step_deg"] = 1
    robot.verify()
    plan = short_plan(robot, monkeypatch, "lr", 0.02)
    robot.execute_planned(plan[:1])
    robot.execute_planned(plan[1:])
    posts = writes(site)
    assert [p for p, _ in posts] == (
        ["grippers/left/opening"] * 2
        + ["motion"] * 3
        + ["grippers/right/opening"] * 3
        + ["motion"] * 3
    )
    motions = [b for p, b in posts if p == "motion"]
    assert len({b["sample_id"] for b in motions}) == 6
    assert all(b["action"]["kind"] == "joint_target" and b["speed_scale"] == 0.02 for b in motions)
    assert site.active is None
    np.testing.assert_allclose(robot.joint_positions()[22:], [0.02] * 4)
    with pytest.raises((KeyError, ValueError)):
        robot.execute_planned(plan)
    assert len(writes(site)) == len(posts)


def test_site_step(site, robot, monkeypatch):
    site.cfg["max_step_deg"] = 10.0
    robot.verify()
    robot.execute_planned(short_plan(robot, monkeypatch, deg=12))
    assert len(writes(site)) == 3


@pytest.mark.parametrize(
    "failure",
    [
        409,
        410,
        429,
        307,
        408,
        502,
        504,
        "timeout",
        "UNKNOWN",
        "REJECTED",
        "FAILED",
        "COMPLETED_RESULT_UNAVAILABLE",
        "CANCELLED",
        "EXPIRED",
        "EXECUTING",
    ],
)
def test_single_attempt_and_latch(site, robot, monkeypatch, failure):
    robot.verify()
    plan = short_plan(robot, monkeypatch)
    if isinstance(failure, int) or failure == "timeout":
        site.fault["motion"] = failure
        robot.client.timeout = 0.15
    else:
        site.phase = failure
        site.cfg["task_timeout_s"] = 0.05
    kind = (
        ControlOutcomeUnknownError
        if failure in (408, 502, 504, "timeout", "UNKNOWN", "EXECUTING")
        else HTTPError
        if isinstance(failure, int)
        else RPCError
    )
    with pytest.raises(kind):
        robot.execute_planned(plan)
    with pytest.raises(ValueError, match="interlock"):
        robot.execute_planned(plan)
    assert len(writes(site)) == 1
    if failure == 307:
        assert site.log[-1][1] == "motion"


@pytest.mark.parametrize(
    "fault", ["drift", "epoch", "instance", "stale", "tcp", "limits", "sample"]
)
def test_last_moment_revalidation(site, robot, monkeypatch, fault):
    robot.verify()
    plan = short_plan(robot, monkeypatch)
    if fault == "drift":
        site.model.q[0] += 0.01

    def change(path, data):
        if path == "state":
            if fault == "epoch":
                data["control"]["control_epoch"] += 1
            if fault == "instance":
                data["service"]["instance_id"] = "restart"
            if fault == "stale":
                data["devices"]["head"]["joints"]["source"]["age_ms"] = 500
            if fault == "sample":
                data["control_samples"]["left_arm"]["valid_for_ms"] = 0.00001
        if fault == "tcp" and path.startswith("tools/"):
            data["current_preset"] = "unknown"
        if fault == "limits" and path == "limits":
            data["parts"]["left_arm"]["policy"]["rules"]["max_speed_scale"] = 0.01

    site.change = change
    with pytest.raises(ValueError):
        robot.execute_planned(plan)
    assert not writes(site)


@pytest.mark.parametrize("fault", ["execution", "identity", "endpoint"])
def test_success_needs_evidence(site, robot, monkeypatch, fault):
    robot.verify()
    plan = short_plan(robot, monkeypatch)

    def change(path, data):
        if data.get("phase") == "SUCCEEDED":
            if fault == "execution":
                data["execution"]["segments"][0]["completed"] = False
            elif fault == "identity":
                data["instance_id"] = "restart"
            else:
                site.model.q[7] -= 0.02

    site.change = change
    with pytest.raises(ValueError):
        robot.execute_planned(plan)
    assert len(writes(site)) == 1


@pytest.mark.parametrize(
    "path", ["grippers/left/opening", "arms/reset", "tools/left_arm/tcp", "control/recover"]
)
def test_ambiguous_transport_does_not_repeat(site, path):
    site.fault[path] = "timeout"
    with RPCClient(site.url, timeout=0.1) as client:
        with pytest.raises(ControlOutcomeUnknownError):
            client._request(path, {})
    assert writes(site) == [(path, {})]


def test_no_send_after_deadline(site):
    with RPCClient(site.url) as client, pytest.raises(RPCError, match="expired"):
        client.motion({}, deadline=time.perf_counter() - 1)
    assert not writes(site)


def test_step_confirmation(site, robot, monkeypatch):
    robot.step_confirm = True
    robot.verify()
    plan = short_plan(robot, monkeypatch, "lr")
    prompts = []
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "GO")
    robot.execute_planned(plan)
    assert len(prompts) == 1 and "probe" in prompts[0]
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    with pytest.raises(RPCError):
        robot.wait(0, "different")


def test_read_only_robot(site):
    robot = Robot(RPCClient(site.url), site.cfg)
    robot.verify()
    with pytest.raises(ValueError):
        robot.execute_planned([])
    assert not writes(site)


def test_nonfactory_tcp_composition(site, robot):
    from scipy.spatial.transform import Rotation

    site.cfg["tcp_preset"] = "gripper_center"

    def change(path, data):
        if path.startswith("tools/"):
            data["current_preset"] = "gripper_center"
            data["presets"][1]["translation_m"] = [0.0, 0.0, 0.08]
            data["current"]["value"]["tcp"]["translation_m"] = [0.0, 0.0, 0.08]
        if path == "state":
            for part in ("left_arm", "right_arm"):
                pose = data["devices"][part]["pose"]["value"]["values"]
                r = Rotation.from_quat(pose[4:] + [pose[3]])
                pose[:3] = (np.array(pose[:3]) + r.apply([0.0, 0.0, 0.08])).tolist()

    site.change = change
    assert robot.verify().shape == (26,)


def test_concurrent_call_refused(site, robot, monkeypatch):
    robot.verify()
    plan = short_plan(robot, monkeypatch)
    original = robot.client.task
    attempts = []

    def poll(task_id):
        with pytest.raises(RPCError, match="active"):
            robot.execute_planned(plan)
        attempts.append(task_id)
        return original(task_id)

    monkeypatch.setattr(robot.client, "task", poll)
    robot.execute_planned(plan)
    assert attempts and len(writes(site)) == 2


def test_task_gone_after_acceptance(site, robot, monkeypatch):
    robot.verify()
    plan = short_plan(robot, monkeypatch)
    original = robot.client.task

    def poll(task_id):
        site.fault["tasks/" + task_id] = 410
        return original(task_id)

    monkeypatch.setattr(robot.client, "task", poll)
    with pytest.raises(HTTPError) as raised:
        robot.execute_planned(plan)
    assert raised.value.status == 410 and len(writes(site)) == 1


def test_gripper_rejected_before_arm(site, robot, monkeypatch):
    robot.verify()
    plan = short_plan(robot, monkeypatch, jaw=0.02)
    site.phase = "REJECTED"
    with pytest.raises(RPCError):
        robot.execute_planned(plan)
    assert [p for p, _ in writes(site)] == ["grippers/left/opening"]


def test_step_timing_includes_local_work(site, robot, monkeypatch):
    robot.verify()
    plan = short_plan(robot, monkeypatch)

    def slow(event):
        if event["event"] == "submit":
            time.sleep(0.16)

    robot.emit = slow
    with pytest.raises(RPCError, match="expired"):
        robot.execute_planned(plan)
    assert not writes(site)


def test_detect_trunk_drift_during_execution(site, robot, monkeypatch):
    site.phase = "EXECUTING"
    site.cfg.update(poll_s=0.03, task_timeout_s=2)
    robot.verify()
    plan = short_plan(robot, monkeypatch)

    def shift(path, response):
        if path.startswith("tasks/"):
            site.model.q[0] = -0.16

    site.change = shift
    with pytest.raises(ValueError, match="joint drift"):
        robot.execute_planned(plan)
    assert site.active and len(writes(site)) == 1


def test_preflight_and_site_envelope(site, robot, monkeypatch):
    from cap.robot.interface import ReachabilityError

    def constrain(path, data):
        if path == "limits":
            rules = data["parts"]["left_arm"]["policy"]["rules"]
            rules.update(
                path_bounds_source="site",
                joint_bounds=[[-7, 7]] * 7,
                workspace_bounds=[[0.368, 0.371], [0.384, 0.387], [0.901, 0.904]],
            )

    site.change = constrain
    robot.verify()
    robot.preflight([("hold", "r", (*robot.pose("r"), 0.0),)])
    with pytest.raises(ReachabilityError, match="workspace"):
        short_plan(robot, monkeypatch, deg=5)
    assert not writes(site)
