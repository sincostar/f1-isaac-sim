from __future__ import annotations

import json
from pathlib import Path
import signal
import tempfile

import pytest

from sim2real import __main__ as cli
from sim2real.config import load_config
from sim2real.policy import Shadow, policy_f1, policy_f1_free
from sim2real.rpc_client import RPCClient
from sim2real.robot import Robot
from cap.robot.attempts import Attempts
from cap.robot.flap_vision import VisualCarton
from .packets import calibration


@pytest.fixture
def config(site, monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
        path = Path(folder) / "config.json"
        path.write_text(json.dumps(site.cfg), encoding="utf8")
        monkeypatch.setattr(cli, "DEFAULT", path)
        yield path


def telemetry(config):
    return [
        json.loads(line)
        for file in config.parent.rglob("events.jsonl")
        for line in file.read_text(encoding="utf8").splitlines()
    ]


def test_guard(site, config):
    with pytest.raises(SystemExit):
        cli.main(["run"])
    assert not site.log
    for key, bad in (
        ("speed_scale", True),
        ("speed_scale", 1),
        ("max_step_deg", float("nan")),
        ("base_url", "http://localhost/path"),
        ("stationary_deg", 0),
    ):
        with pytest.raises(ValueError):
            load_config(config, **{key: bad})


@pytest.mark.parametrize("mode", ["control", "stop_only"])
def test_standalone_halt_no_preconditions(site, config, mode):
    site.mode = mode
    assert cli.main(["halt"]) == 0
    assert site.log == [("POST", "halt", {})]
    assert telemetry(config)[-1]["confirmed"] is True


def test_stop_unconfirmed(site, config):
    site.change = lambda path, data: data.update(confirmed=False, stop="STOPPING")
    assert cli.main(["halt"]) == 1
    assert len(site.log) == 1
    assert telemetry(config)[0]["confirmed"] is False


def test_stop_independent_of_workcell(site, config):
    config.write_text("broken YAML: [", encoding="utf8")
    assert cli.main(["halt", "--base-url", site.url]) == 0
    assert site.log == [("POST", "halt", {})]


def test_pending_halt_is_not_confirmation(site, config):
    site.fault["halt"] = 202
    assert cli.main(["halt"]) == 1
    assert telemetry(config)[0]["confirmed"] is False
    assert site.log == [("POST", "halt", {})]


def test_operator_recovery(site, config, monkeypatch):
    site.recovering = True
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    assert cli.main(["recover"]) == 1
    assert [p for _, p, _ in site.log] == ["state"]
    monkeypatch.setattr("builtins.input", lambda prompt: "RECOVER")
    assert cli.main(["recover"]) == 0
    request = site.log[-2][2]
    assert site.log[-1] == ("GET", "control/recovery/" + request["request_id"], None)
    assert sum(m == "POST" for m, _, _ in site.log) == 1


def test_recovery_checks_identity(site):
    site.recovering = True

    def change(path, data):
        if path.startswith("control/recovery/"):
            data["instance_id"] = "other"

    site.change = change
    with RPCClient(site.url) as client, pytest.raises(ValueError):
        client.recover(confirm=lambda request: True, interval=0.001)
    assert len([m for m, _, _ in site.log if m == "POST"]) == 1


def test_check(site, config, inference):
    assert cli.main(["check"]) == 0
    assert {p for m, p, _ in site.log if m == "POST"} == {"observations/snapshot"}
    rows = telemetry(config)
    assert {"state", "verified", "capture", "geometry", "finished"} <= {r["event"] for r in rows}
    assert next(r["table_z"] for r in rows if r["event"] == "geometry") == pytest.approx(0.722)


@pytest.mark.parametrize("mode", ["dry-run", "run"])
def test_policy_flow(site, config, inference, mode, monkeypatch):
    # Real IK, checks, perception, Attempts, dispatch and telemetry for a bounded policy.
    site.cfg["max_step_deg"] = 8
    seen = []

    def policy(robot, carton, params, *, attempts):
        assert (
            isinstance(attempts, Attempts) and attempts.robot is robot and attempts.carton is carton
        )
        assert isinstance(robot, Shadow if mode == "dry-run" else Robot)
        assert isinstance(carton.visual if mode == "dry-run" else carton, VisualCarton)
        if mode == "dry-run":
            assert carton.refresh_pose(open_pair=True, max_step_m=0.01)["updated"] is False
        robot.move("exercise", {"l": (*robot.pose("l"), 0.01)}, 100)
        robot.wait(0)
        attempts.record("OuterFrontFlap", "l", "exercise", "done")
        seen.append(params)
        return True

    module = policy_f1_free if mode == "dry-run" else policy_f1
    monkeypatch.setattr(module, "main", policy)
    options = ["--execute-real", "--policy", "standard"] if mode == "run" else []
    assert cli.main([mode, "--speed-scale", ".03", "--max-step-deg", "8", *options]) == 0
    assert seen == [{"lean": 35.0, "depth": 0.0}]
    posts = {p for m, p, _ in site.log if m == "POST"}
    events = {r["event"] for r in telemetry(config)}
    if mode == "dry-run":
        assert posts == {"observations/snapshot"}
        assert {"shadow", "dry_run"} <= events
    else:
        assert posts == {"observations/snapshot", "motion", "grippers/left/opening"}
        assert {"submit", "accepted", "task"} <= events
    assert {"state", "attempt", "localized", "finished"} <= events


@pytest.mark.parametrize("policy", ["standard", "stabilized"])
def test_original_policy_entry(site, config, inference, monkeypatch, policy):
    # Exercise both original main functions up to their first exploration decision.
    site.cal = calibration(site.model, site.cfg, center=(0.68, 0.24))
    seen = []

    def stop(self, *args, **kwargs):
        assert isinstance(self.attempts, Attempts)
        seen.append(True)
        return False

    if policy == "standard":
        monkeypatch.setattr(policy_f1.Opening, "open_outer", stop)
    else:
        monkeypatch.setattr(policy_f1_free.StabilizedOpening, "stabilize_for", stop)
    assert cli.main(["run", "--policy", policy, "--execute-real"]) == 1
    assert seen == [True]
    assert [p for m, p, _ in site.log if m == "POST"] == ["observations/snapshot", "halt"]


def test_reposition_never_dispatches_even_the_approach(site, config, inference):
    site.cal = calibration(site.model, site.cfg, center=(0.66, 0.22))
    assert cli.main(["run", "--policy", "stabilized", "--execute-real"]) == 1
    events = telemetry(config)
    blocked = next(e for e in events if e["event"] == "motion_blocked")
    assert blocked["phase"] == "reposition.approach" and blocked["side"] == "lr"
    assert "SynchronizedMotionUnsupported" in events[-1]["error"]
    assert [p for m, p, _ in site.log if m == "POST" and p != "observations/snapshot"] == ["halt"]
    assert not any(e["event"] == "submit" for e in events)


def test_dry_run_plays_entire_reposition(site, config, inference, monkeypatch):
    site.cal = calibration(site.model, site.cfg, center=(0.66, 0.22))

    def stop_after_park(self, *args, **kwargs):
        assert isinstance(self.world_robot, Shadow)
        return False

    monkeypatch.setattr(policy_f1_free.StabilizedOpening, "stabilize_for", stop_after_park)
    # The first opening is intentionally declined after the upstream reposition.
    assert cli.main(["dry-run", "--policy", "stabilized"]) == 1
    events = telemetry(config)
    assert events[-1]["event"] == "finished"
    phases = [e["phase"] for e in events if e["event"] == "shadow" and e["side"] == "lr"]
    assert phases[0] == "reposition.approach" and phases[-1] == "reposition.park"
    assert "reposition.pinch" in phases and "reposition.release" in phases
    assert sum(e["event"] == "shadow_warning" and not e["rpc_executable"] for e in events) == 1
    assert any(e.get("action") == "reposition" and e["result"] == "unverified" for e in events)
    assert all(p == "observations/snapshot" for m, p, _ in site.log if m == "POST")


def test_stationary_guard_during_shadow(site, config, inference, monkeypatch):
    def drift(robot, *args, **kwargs):
        site.model.q[0] += 0.004
        return True

    monkeypatch.setattr(policy_f1_free, "main", drift)
    assert cli.main(["dry-run"]) == 1
    assert "drift" in telemetry(config)[-1]["error"]
    assert all(p == "observations/snapshot" for m, p, _ in site.log if m == "POST")


def test_shadow_retains_non_catalog_dimensions(site, config, inference, monkeypatch):
    from sim2real.perception import Cameras

    measured = (0.350, 0.255, 0.246)
    localize = Cameras.localize

    def arbitrary_carton(camera):
        visual = localize(camera)
        visual.dimensions = measured
        visual._place_hinges()
        return visual

    def inspect(robot, visual, params, *, attempts):
        assert isinstance(robot, Shadow) and visual.dimensions == measured
        return True

    monkeypatch.setattr(Cameras, "localize", arbitrary_carton)
    monkeypatch.setattr(policy_f1_free, "main", inspect)
    assert cli.main(["dry-run"]) == 0
    assert any(
        e["event"] == "shadow_warning" and e["max_dimension_error_m"] > 0.03
        for e in telemetry(config)
    )
    assert all(p == "observations/snapshot" for m, p, _ in site.log if m == "POST")


def test_signal_halts_once(site, config, monkeypatch):
    old = signal.getsignal(signal.SIGINT)

    def interrupt(*args):
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)

    monkeypatch.setattr(cli, "commission", interrupt)
    assert cli.main(["run", "--execute-real"]) == 1
    assert site.log == [("POST", "halt", {})]
    assert signal.getsignal(signal.SIGINT) == old
