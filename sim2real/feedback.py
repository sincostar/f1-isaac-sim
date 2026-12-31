"""Validate actual RPC observations, controller constraints and site rules."""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial.transform import Rotation

from .model import CONTROLLER, MAPPING, matrix
from .rpc_client import epoch_of
from .wire import number, require

SIDES = {"l": "left", "r": "right"}
STROKE = {s: MAPPING["gripper_strokes_m"][s.upper()] / 2 for s in SIDES}


def vector(values, n):
    require(len(values) == n, f"expected {n} values")
    return np.array([number(x) for x in values], dtype=float)


def bounds(pairs, count):
    require(len(pairs) == count, "incorrect limits dimension")
    b = np.stack([vector(pair, 2) for pair in pairs])
    require(np.all(b[:, 0] < b[:, 1]), "empty limits")
    return b


def inside(values, limits, part):
    require(np.all((limits[:, 0] <= values) & (values <= limits[:, 1])), f"outside {part} limits")


def pose_matrix(values):
    p = vector(values, 7)
    require(abs(np.linalg.norm(p[3:]) - 1) <= 1e-6, "non-unit wxyz quaternion")
    return matrix(Rotation.from_quat(p[[4, 5, 6, 3]]), p[:3])


def tool_matrix(frame):
    return pose_matrix([*frame["translation_m"], *frame["quaternion_wxyz"]])


def observation(obs, max_age, started, *, stamped=True):
    source = obs["source"]
    age = number(source["age_ms"])
    require(
        source["quality"] == "VALID"
        and 0 <= age
        and age + 1000 * (time.perf_counter() - started) < max_age,
        f"stale or invalid observation: {source}",
    )
    stamp = source.get("stamp_ns")
    if stamped or stamp is not None:
        require(type(stamp) is int and stamp > 0, "missing or invalid source stamp")
    return obs["value"]


class Feedback:
    def __init__(self, model, cfg):
        self.model, self.cfg = model, cfg
        groups = CONTROLLER["groups"]
        self.axes, self.flange, self.blades = {}, {}, {}
        for key, group in groups.items():
            part = key + "_arm" if key in SIDES.values() else key
            self.axes[part] = [model.names.index(n.replace("-", "_")) for n in group["joints"]]
        for s, side in SIDES.items():
            self.flange[s] = groups[side]["ee_frame"].replace("-", "_")
            self.blades[s] = [model.names.index(f"{s.upper()}_{b}_Claw_Joint") for b in "DU"]
            require(self.axes[side + "_arm"] == model.arm[s], "SDK/model axes mismatch")
        self.revolute = sum(self.axes.values(), [])
        require(
            sorted(self.revolute + sum(self.blades.values(), [])) == list(range(len(model.names))),
            "incomplete SDK mapping",
        )
        self.stamps, self.tools, self.revisions = {}, {}, {}
        self.identity = None

    def service(self, state, execute):
        service, control = state["service"], state["control"]
        instance = service["instance_id"]
        require(
            isinstance(instance, str) and instance.strip() and service["observation_ready"] is True,
            "invalid service identity or observations unavailable",
        )
        mode, stage = service["mode"], service["stage"]
        if execute:
            require(
                mode == "control"
                and stage == "CONTROL_READY"
                and control["available"] is True
                and control["lifecycle_ready"] is True
                and state["features"]["control"] is True
                and state["features"]["independent_halt"] is True,
                "control unavailable",
            )
            epoch = epoch_of(control)
        else:
            require(
                (mode, stage)
                in (
                    ("control", "CONTROL_READY"),
                    ("observe", "OBSERVING"),
                    ("stop_only", "STOP_VERIFICATION"),
                ),
                "unexpected service stage",
            )
            epoch = control["control_epoch"]
        identity = (instance, epoch, mode, stage, service["backend"])
        require(self.identity in (None, identity), "service instance, mode or epoch changed")
        self.identity = identity

    def tcp(self, client):
        for s, side in SIDES.items():
            part = side + "_arm"
            start = time.perf_counter()
            tcp = client.tcp(part)
            value = observation(tcp["current"], 2000, start, stamped=False)
            preset = self.cfg["tcp_preset"]
            require(
                tcp["instance_id"] == self.identity[0]
                and tcp["control_epoch"] == self.identity[1]
                and tcp["part"] == value["part"] == part
                and tcp["current_preset"] == preset,
                f"wrong {part} TCP or identity",
            )
            revision = tcp["preset_revision"]
            require(
                revision and self.revisions.setdefault(s, revision) == revision,
                "TCP revision changed",
            )
            expected = next(p for p in tcp["presets"] if p["name"] == preset)
            tool = tool_matrix(expected)
            actual = tool_matrix(value["tcp"])
            require(
                np.allclose(actual, tool, atol=1e-6, rtol=0)
                and (preset != "factory" or np.allclose(tool, np.eye(4), atol=1e-6))
                and np.allclose(self.tools.setdefault(s, tool), tool, atol=1e-6, rtol=0),
                "TCP transform mismatch",
            )

    def tcp_pose(self, frames, s):
        return frames[self.flange[s]] @ self.tools[s]

    def decode(self, state, started, *, moving=None):
        devices = state["devices"]
        stamps = {}

        def read(part, field, age):
            obs = devices[part][field]
            value = observation(obs, age, started)
            key = part, field
            stamp = stamps[key] = obs["source"]["stamp_ns"]
            require(stamp >= self.stamps.get(key, 0), f"{part} {field} time reversed")
            return value

        q = np.empty(len(self.model.names))
        for part, indices in self.axes.items():
            v = read(part, "joints", self.cfg["max_joint_age_ms"])
            require(v.get("part", part) == part, "wrong joint part")
            q[indices] = vector(v["position"], len(indices))
            inside(q[indices], self.model.limits[indices], part)
        for s, side in SIDES.items():
            grip = read(side + "_gripper", "gripper_state", 500)
            require(
                grip["initialized"] is True
                and grip["side"] == side
                and (
                    grip["motion"] in ("arrived", "holding")
                    or (moving == side + "_gripper" and grip["motion"] == "moving")
                )
                and 0 <= number(grip["opening"]) <= 100,
                f"{side} gripper not ready",
            )
            q[self.blades[s]] = STROKE[s] * grip["opening"] / 100
        frames = self.model.fk(q, base=True)
        errors = {}
        for s, side in SIDES.items():
            pose = read(side + "_arm", "pose", self.cfg["max_joint_age_ms"])
            require(pose["frame"] == "base_link", "invalid pose frame")
            actual = pose_matrix(pose["values"])
            if moving == side + "_arm":
                # Joint and TCP channels are asynchronous while the arm moves.
                # Compare them at rest before submission and again on arrival.
                continue
            expected = self.tcp_pose(frames, s)
            mm = 1000 * np.linalg.norm(actual[:3, 3] - expected[:3, 3])
            deg = np.degrees(Rotation.from_matrix(actual[:3, :3].T @ expected[:3, :3]).magnitude())
            require(
                mm <= self.cfg["fk_position_mm"] and deg <= self.cfg["fk_rotation_deg"],
                f"{side} FK mismatch {mm:.3f}mm {deg:.3f}deg",
            )
            errors[s] = dict(mm=mm, deg=deg)
        self.stamps = stamps
        return q, errors

    def drift(self, q, expected, *, stationary=False):
        threshold = self.cfg["stationary_deg" if stationary else "drift_deg"]
        delta = np.abs(q - expected)
        jitter = np.degrees(delta[self.revolute].max())
        require(jitter <= threshold, f"joint drift {jitter:.4f} deg")
        for s in SIDES:
            require(
                delta[self.blades[s]].max() * 100 / STROKE[s] <= self.cfg["jaw_tolerance_pct"],
                f"{s} jaw drift",
            )
        return jitter


class Limits:
    """Intersect live controller and site limits with the URDF. Pin for a single run."""

    def __init__(self, parts, cfg, model):
        self.arms, self.jaws, self.workspace = {}, {}, {}
        self.limits = model.urdf_limits.copy()
        self.version = parts["left_arm"]["policy"]["version"]
        require(self.version, "missing site policy version")
        for s, side in SIDES.items():
            part = side + "_arm"
            entry = parts[part]
            policy, ctrl = entry["policy"], entry["controller"]
            require(
                entry["quality"] == "VALID"
                and ctrl["status"] == "VALID"
                and ctrl["part"] == part
                and 0 <= number(ctrl["age_ms"]) < 2000,
                f"{part} controller limits unavailable",
            )
            rules = policy["rules"]
            require(
                policy["version"] == self.version
                and rules["part"] == part
                and rules["allowed_axes"] == list(range(7)),
                "incompatible site policy",
            )
            arm = model.arm[s]
            ranges = [self.limits[arm], bounds(ctrl["joint_bounds"], 7)]
            if rules["path_bounds_source"] == "site":
                ranges.append(bounds(rules["joint_bounds"], 7))
                self.workspace[s] = bounds(rules["workspace_bounds"], 3)
            else:
                require(rules["path_bounds_source"] == "controller", "unknown path bounds")
            self.limits[arm, 0] = np.max(ranges, axis=0)[:, 0]
            self.limits[arm, 1] = np.min(ranges, axis=0)[:, 1]
            require(np.all(self.limits[arm, 0] < self.limits[arm, 1]), "empty arm limits")
            step = min(np.radians(cfg["max_step_deg"]), number(rules["max_joint_step"]))
            if rules["max_joint_delta"] is not None:
                step = min(step, number(rules["max_joint_delta"]))
            else:
                require(s not in self.workspace, "missing site delta")
            speed = min(cfg["speed_scale"], number(rules["max_speed_scale"]))
            require(step > 0 and speed > 0, "invalid motion thresholds")
            self.arms[s] = (step, speed)
            # Native grippers have site policy only, controller quality is UNKNOWN.
            policy = parts[side + "_gripper"]["policy"]
            rules = policy["rules"]
            lo, hi = vector(rules["opening_bounds"], 2)
            delta = number(rules["max_opening_delta"])
            require(
                policy["version"] == self.version
                and side in rules["sides"]
                and 0 <= lo < hi <= 100
                and 0 < delta <= 100,
                "invalid gripper policy",
            )
            self.jaws[s] = (lo, hi, delta)

    def opening(self, s, jaw):
        pct = number(float(jaw)) * 100 / STROKE[s]
        lo, hi, _ = self.jaws[s]
        require(lo - 1e-9 <= pct <= hi + 1e-9, "jaw target outside policy")
        return float(np.clip(pct, lo, hi))

    def check(self, model, feedback, q, s):
        inside(q[model.arm[s]], self.limits[model.arm[s]], "arm")
        if s in self.workspace:
            pose = feedback.tcp_pose(model.fk(q, base=True), s)
            inside(pose[:3, 3], self.workspace[s], "TCP workspace")
