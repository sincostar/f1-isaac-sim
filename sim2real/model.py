"""F1 URDF kinematics in SI units, with IK and sweep checks adapted from cap.robot.isaac."""
from __future__ import annotations

import __future__
from hashlib import sha256
import importlib.util
from itertools import zip_longest
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _zip39(*iterables, strict=False):
    if not strict:
        return zip(*iterables)
    missing = object()

    def rows():
        for row in zip_longest(*iterables, fillvalue=missing):
            if any(value is missing for value in row):
                raise ValueError("zip inputs differ in length")
            yield row

    return rows()


def _postponed(name):
    # The upstream dataclasses evaluate PEP 604 annotations on import.
    # Use Python's own compiler flag on their source only. No import hook or pyc.
    if name in sys.modules:
        return
    spec = importlib.util.find_spec(name)
    module = importlib.util.module_from_spec(spec)
    if name in ("cap.robot.policy_f1", "cap.robot.policy_f1_free"):
        # The policy also uses zip(strict=True), introduced in Python 3.10.
        module.zip = _zip39
    code = compile(
        spec.loader.get_source(name),
        spec.origin,
        "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    sys.modules[name] = module
    try:
        exec(code, module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    setattr(sys.modules[spec.parent], name.rsplit(".", 1)[1], module)


if sys.version_info < (3, 10):
    for name in (
        "cap.robot.profiles",
        "cap.robot.interface",
        "cap.robot.policy_f1",
        "cap.robot.policy_f1_free",
    ):
        _postponed(name)

from cap.robot.profiles import get_profile
from cap.robot.interface import RobotParameters, ReachabilityError
from cap.robot.clearance import (
    body_boxes_at,
    check_arm_body_sample,
    preflight_margins,
    flap_panel_box,
    oriented_box_gaps,
    sweep_sample_count,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CONTROLLER = json.loads((DATA / "controller.json").read_text(encoding="utf8"))
CAMERA_SIGNS = CONTROLLER["camera_joint_signs"]
if CAMERA_SIGNS != {"head_joint_1": 1, "head_joint_2": 1, "head_joint_3": -1}:
    raise ValueError("unexpected head camera sign profile")
MAPPING = json.loads((HERE.parent / "asset/f1/joint_mapping.json").read_text(encoding="utf8"))
ARM_COMMAND_MARGIN_DEG = 5.0
ARM_LIMIT_AVOIDANCE_DEG = 2.0
ARM_LIMIT_AVOIDANCE_WEIGHT = 0.20


def matrix(rot, xyz):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rot.as_matrix(), xyz
    return out


def mount(data, config):
    r = Rotation.from_quat(data["root_world_quaternion_xyzw"])
    t = np.array(data["root_world_position_m"])
    origin = config.get("workcell_origin_in_base_m")
    if origin is not None:
        origin = np.asarray(origin, float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("workcell origin")
        t = -r.apply(origin)
    t[2] -= config.get("table_z_offset_m", 0.0)
    if not np.isfinite(t).all():
        raise ValueError("mount")
    return matrix(r, t)


def urdf_chain(path, names):
    pending = {}
    for j in ET.parse(path).findall("joint"):

        def link(tag):
            return j.find(tag).get("link").replace("-", "_")

        name = j.get("name").replace("-", "_")
        origin = j.find("origin")

        def vector(key):
            return np.fromstring(
                origin.get(key, "0 0 0") if origin is not None else "0 0 0", sep=" "
            )

        local = matrix(Rotation.from_euler("xyz", vector("rpy")), vector("xyz"))
        axis = None
        if name.endswith("_Claw_Joint"):
            axis = np.array(MAPPING["joints"][name]["axis"])
        elif j.get("type") != "fixed" and name in names:
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            axis /= np.linalg.norm(axis)
        pending[link("child")] = (link("parent"), name, local, axis)
    done = {"base_link"}
    while pending:
        for child, (parent, name, local, axis) in list(pending.items()):
            if parent in done:
                yield child, parent, local, axis, names.index(name) if axis is not None else None
                done.add(child)
                del pending[child]
        if not any(v[0] in done for v in pending.values()) and pending:
            raise ValueError("disconnected URDF")


class Kinematics:
    def __init__(self, config=None, *, live=False, pulse=lambda: None):
        self.data = d = json.loads((DATA / "f1_link_bounds.json").read_text(encoding="utf8"))
        self.profile = profile = get_profile("f1")
        self._live_joint_convention = live
        self.pulse = pulse
        self.check_reach = True
        self.reach_failure = None
        self.names, self.links = d["names"], d["links"]
        self.limits = np.array(d["limits"])
        self.q = np.array(d["ready"])
        self.movable = np.array([profile.is_movable_joint(n) for n in self.names])
        self.tips = profile.wrist_to_tip_m
        self.tool_rotations = {s: Rotation.from_matrix(profile.tool_rotation_for(s)) for s in "lr"}
        self.tool_offsets = {s: self.tool_rotations[s].inv().apply(v) for s, v in self.tips.items()}
        self.axes, self.pivots = d["axes"], d["pivots"]
        self.arm, self.arm_links, self.wrist, self.grip = {}, {}, {}, {}
        for s in "lr":
            self.arm[s] = [self.names.index(n) for n in profile.arm_joint_names(s)]
            self.arm_links[s] = [self.links.index(n) for n in profile.arm_link_names(s)]
            self.wrist[s] = self.arm_links[s][-1]
            self.grip[s] = self.names.index(profile.gripper_primary_joint(s))

        def bounds(key):
            return {
                self.links.index(k): (np.array(v["center"]), np.array(v["half_extent"]))
                for k, v in d[key].items()
            }

        self.bounds_local = bounds("bounds_local")
        self.perception_bounds = bounds("perception_bounds")
        def collision_bounds(key):
            return {self.links.index(name): tuple(
                tuple(np.asarray(box[field]) for field in ("center", "rotation", "half_extent"))
                for box in boxes
            ) for name, boxes in d[key].items()}

        self.body_bounds_local = collision_bounds("body_bounds_local")
        if {self.links[i] for i in self.body_bounds_local} != set(profile.body_collision_links):
            raise ValueError("incomplete F1 body collision bounds")
        arm_bounds = collision_bounds("arm_body_bounds_local")
        self.arm_body_bounds = {side: {i: boxes for i, boxes in arm_bounds.items()
                                      if profile.side_of_link(self.links[i]) == side} for side in "lr"}
        self.T_workcell_from_base = mount(d, config or {})
        urdf = DATA / ("f1.urdf" if live else "huaqin_20260924.urdf")
        expected = CONTROLLER if live else d
        if sha256(urdf.read_bytes()).hexdigest() != expected["urdf_sha256"]:
            raise ValueError(f"unexpected URDF digest for {urdf.name}")
        self.chain = list(urdf_chain(urdf, self.names))
        for n, attachment in d["attachments"].items():
            idx = axis = None
            if profile.is_valid_flap_contact_link(n):
                joint = n.replace("_Link", "_Joint")
                idx = self.names.index(joint)
                axis = np.array(MAPPING["joints"][joint]["axis"])
            self.chain.append((n, attachment["parent"], np.array(attachment["local"]), axis, idx))

    def fk(self, q, *, base=False, camera=False):
        if np.shape(q) != (len(self.names),) or not np.isfinite(q).all():
            raise ValueError("invalid joint vector")
        frames = {"base_link": np.eye(4) if base else self.T_workcell_from_base}
        for child, parent, local, axis, i in self.chain:
            T = frames[parent] @ local
            if i is not None:
                if self.profile.is_gripper_joint(self.names[i]):
                    T[:3, 3] += T[:3, :3] @ (axis * q[i])
                else:
                    sign = CAMERA_SIGNS.get(self.names[i], 1) if camera else 1
                    T[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(axis * (sign * q[i])).as_matrix()
            frames[child] = T
        return frames

    def transforms(self, q, *, collision=False):
        frames = self.fk(q, camera=collision and self._live_joint_convention)
        ts = np.stack([frames[n] for n in self.links])
        return np.c_[ts[:, :3, 3], Rotation.from_matrix(ts[:, :3, :3]).as_quat()]

    def joint_positions(self):
        return self.q.copy()

    def pose(self, side):
        tf = self.transforms(self.joint_positions())[self.wrist[side]]
        rot = Rotation.from_quat(tf[3:])
        return tf[:3] + rot.apply(self.tips[side]), self._tool_orientation(side, rot)

    def wait(self, ticks, phase=""):
        self.pulse()

    def move(self, phase, goals, ticks=160):
        plan, _ = self.preflight_sequence([(phase, s, g, ticks) for s, g in goals.items()], [])
        self.execute_planned(plan)

    def parameters(self):
        return RobotParameters(
            joint_names=tuple(self.names),
            joint_limits_rad=self.limits.copy(),
            movable_joint_names=tuple(n for n, movable in zip(self.names, self.movable) if movable),
            wrist_to_tip_m=self.tips["l"],
            wrist_to_tip_by_side_m=self.tips,
            gripper_unit=self.profile.gripper_unit,
        )

    def _tool_orientation(self, side, wrist):
        rotation = self.tool_rotations[side]
        return wrist if rotation.magnitude() == 0 else wrist * rotation

    def _state_at(self, side, q, base_q, base_transforms):
        """Forward the arm's measured link frames to a planned joint state."""
        arm = self.arm[side]
        deltas = q[arm] - base_q[arm]
        link_indices = self.arm_links[side]
        base_links = base_transforms[link_indices]
        base_rotations = Rotation.from_quat(base_links[:, 3:])
        base_axes = base_rotations.apply(self.axes[side])
        base_pivots = base_links[:, :3] + base_rotations.apply(self.pivots[side])
        rotations = [Rotation.from_rotvec(axis * delta) for axis, delta in zip(base_axes, deltas)]

        def move_point(point, through):
            point = np.asarray(point, dtype=float).copy()
            for index in range(through, -1, -1):
                point = base_pivots[index] + rotations[index].apply(point - base_pivots[index])
            return point

        def move_axis(axis, through):
            axis = np.asarray(axis, dtype=float).copy()
            for index in range(through - 1, -1, -1):
                axis = rotations[index].apply(axis)
            return axis

        link_points, link_rotations = {}, {}
        for link_number in range(1, 8):
            link_index = link_indices[link_number - 1]
            link_points[link_index] = move_point(base_transforms[link_index, :3], link_number - 1)
            rotation = Rotation.from_quat(base_transforms[link_index, 3:])
            for joint_index in range(link_number - 1, -1, -1):
                rotation = rotations[joint_index] * rotation
            link_rotations[link_index] = rotation
        pivots = [
            move_point(point, index - 1) if index else point.copy()
            for index, point in enumerate(base_pivots)
        ]
        axes = [move_axis(axis, index) for index, axis in enumerate(base_axes)]
        wrist_index = self.wrist[side]
        wrist_rotation = link_rotations[wrist_index]
        tip = link_points[wrist_index] + wrist_rotation.apply(self.tips[side])
        return (
            link_points,
            link_rotations,
            axes,
            pivots,
            tip,
            self._tool_orientation(side, wrist_rotation),
        )

    def _arm_solution(
        self, phase, side, goal, q, transforms, preflight=False, state=None, diagnostics=None, preference=None
    ):
        point, orient, jaw = goal
        arm = self.arm[side]
        f1 = self.profile.name == "f1" and self.check_reach
        # F1 places an individual blade in a narrow gap. Use a smaller
        # continuity penalty and validate the resulting placement more tightly.
        continuity = 0.002 if f1 else 0.015
        anchor = q[arm] if preference is None else preference
        position_tolerance = 0.012 if f1 else 0.035
        rotation_tolerance = 10.0 if f1 else 25.0
        if state is None:
            tf = transforms[self.arm_links[side]]
            rots = Rotation.from_quat(tf[:, 3:])
            axes = rots.apply(self.axes[side])
            pivots = tf[:, :3] + rots.apply(self.pivots[side])
            tip, rot = self.pose(side)
        else:
            _, _, axes, pivots, tip, rot = state

        # Product of exponentials around the seven measured world-space joint axes.
        def forward(angles):
            p, r = tip.copy(), rot
            rotations = Rotation.from_rotvec(axes * (angles - q[arm])[:, None])
            for i in range(6, -1, -1):
                p = pivots[i] + rotations[i].apply(p - pivots[i])
                r = rotations[i] * r
            return p, r

        def residual(angles):
            p, r = forward(angles)
            margin = np.minimum(angles - lo, hi - angles)
            if f1:
                limit_cost = 0.015 * np.maximum(0.0, math.radians(18.0) - margin)
            else:
                limit_cost = ARM_LIMIT_AVOIDANCE_WEIGHT * np.maximum(
                    0.0, math.radians(ARM_LIMIT_AVOIDANCE_DEG) - margin
                )
            return np.r_[
                p - point,
                0.13 * (r * orient.inv()).as_rotvec(),
                continuity * (angles - anchor),
                limit_cost,
            ]

        def jacobian(angles):
            """Spatial joint Jacobian for F1's precise blade placement."""
            prefix, translation = np.eye(3), np.zeros(3)
            joint_axes, joint_pivots = [], []
            rotations = Rotation.from_rotvec(axes * (angles - q[arm])[:, None]).as_matrix()
            for axis, pivot, rotation in zip(axes, pivots, rotations):
                joint_axes.append(prefix @ axis)
                joint_pivots.append(prefix @ pivot + translation)
                translation += prefix @ (pivot - rotation @ pivot)
                prefix = prefix @ rotation
            p = prefix @ tip + translation
            rv = (Rotation.from_matrix(prefix) * rot * orient.inv()).as_rotvec()
            x, y, z = rv
            skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
            theta = np.linalg.norm(rv)
            factor = (
                (1.0 - 0.5 * theta / np.tan(0.5 * theta)) / theta ** 2
                if theta > 1e-3
                else 1.0 / 12.0
            )
            log_jac = np.eye(3) - 0.5 * skew + factor * skew @ skew
            margin = np.minimum(angles - lo, hi - angles)
            limit_slope = 0.015 * np.where(angles - lo < hi - angles, -1.0, 1.0)
            limit_slope[margin >= math.radians(18.0)] = 0.0
            return np.vstack(
                (
                    np.cross(joint_axes, p - joint_pivots).T,
                    0.13 * log_jac @ np.asarray(joint_axes).T,
                    continuity * np.eye(7),
                    np.diag(limit_slope),
                )
            )

        lo, hi = self.limits[arm].T
        if self.check_reach:
            margin = math.radians(ARM_COMMAND_MARGIN_DEG)
            lo, hi = lo + margin, hi - margin
        result = least_squares(
            residual,
            np.clip(anchor, lo, hi),
            bounds=(lo, hi),
            jac=jacobian if f1 else "2-point",
            max_nfev=55,
            ftol=1e-7,
            gtol=1e-6,
        )
        if self.check_reach:
            p, r = forward(result.x)
            position_error = float(np.linalg.norm(p - point))
            rotation_error = float(np.degrees((r * orient.inv()).magnitude()))
            # A reset-pose seed often reaches a different IK branch than the
            # approach trajectory. Try bounded alternatives before rejecting it.
            if position_error > position_tolerance or rotation_error > rotation_tolerance:
                seeds = [(lo + hi) / 2, lo * 0.25 + hi * 0.75, lo * 0.75 + hi * 0.25]
                for seed in seeds:
                    candidate = least_squares(
                        residual,
                        seed,
                        bounds=(lo, hi),
                        max_nfev=100,
                        jac=jacobian if f1 else "2-point",
                    )
                    if (state is not None or not preflight) and np.max(
                        np.abs(candidate.x - q[arm])
                    ) > np.pi / 2:
                        continue
                    cp, cr = forward(candidate.x)
                    pe = float(np.linalg.norm(cp - point))
                    re = float(np.degrees((cr * orient.inv()).magnitude()))
                    if max(pe / position_tolerance, re / rotation_tolerance) < max(
                        position_error / position_tolerance, rotation_error / rotation_tolerance
                    ):
                        result, position_error, rotation_error = candidate, pe, re
                    if (
                        position_error <= position_tolerance
                        and rotation_error <= rotation_tolerance
                    ):
                        break
            # A chain-length bound is independent of the IK seed. For the
            # orientation-specific wrist target we also account for angular tolerance.
            wrist_goal = point - orient.apply(self.tool_offsets[side])
            wrist_pos = (
                transforms[self.wrist[side], :3] if state is None else state[0][self.wrist[side]]
            )
            chain = np.vstack([pivots, wrist_pos])
            radius = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()
            excess = float(np.linalg.norm(wrist_goal - pivots[0]) - radius)
            margin = np.minimum(result.x - self.limits[arm, 0], self.limits[arm, 1] - result.x)
            closest = int(np.argmin(margin))
            arm_margin_deg = float(np.degrees(np.min(margin)))
            if diagnostics is not None:
                diagnostics.append((position_error, rotation_error, arm_margin_deg))
            if (
                position_error > position_tolerance
                or rotation_error > rotation_tolerance
                or arm_margin_deg < 0.5
            ):
                if arm_margin_deg < 0.5:
                    reason = "joint_margin"
                else:
                    reason = (
                        "outside_wrist_span"
                        if excess
                        > 0.035 + 2 * np.linalg.norm(self.tips[side]) * np.sin(np.deg2rad(12.5))
                        else "ik_tolerance"
                    )
                self.reach_failure = dict(
                    reason=reason,
                    phase=phase,
                    side=side,
                    target_m=point.tolist(),
                    position_error_mm=round(position_error * 1000, 1),
                    rotation_error_deg=round(rotation_error, 1),
                    nearest_joint=self.names[arm[closest]],
                    joint_margin_deg=round(float(np.degrees(margin[closest])), 2),
                    min_solution_margin_deg=round(arm_margin_deg, 3),
                    current_arm_joint_positions_rad=q[arm].tolist(),
                    candidate_arm_joint_solution_rad=result.x.tolist(),
                    left_arm_joint_positions_rad=q[self.arm["l"]].tolist(),
                    right_arm_joint_positions_rad=q[self.arm["r"]].tolist(),
                    wrist_span_excess_mm=round(excess * 1000, 1),
                )
                raise ReachabilityError(f"{side}: {reason} at {phase}", self.reach_failure)
        if self.check_reach or self.profile.gripper_unit == "prismatic_m":
            low, high = self.limits[self.grip[side]]
            # PhysX stores SI limits as float32. Compare in that precision
            # so the exact double-precision URDF endpoint remains legal.
            position = self.profile.jaw_position(jaw)
            if self.profile.gripper_unit == "prismatic_m":
                position = np.float32(position)
            if not low <= position <= high:
                self.reach_failure = dict(reason="gripper_limit", phase=phase, side=side)
                raise ReachabilityError(
                    f"{side}: requested jaw outside joint limits", self.reach_failure
                )
        return result.x

    def _planned_boxes(self, side, q, base_q, base_transforms):
        points, rotations, _, _, _, _ = self._state_at(side, q, base_q, base_transforms)
        wrist = self.wrist[side]
        wrist_delta = rotations[wrist] * Rotation.from_quat(base_transforms[wrist, 3:]).inv()
        for name in self.profile.checked_wrist_attachment_links(side):
            index = self.links.index(name)
            points[index] = points[wrist] + wrist_delta.apply(
                base_transforms[index, :3] - base_transforms[wrist, :3]
            )
            rotations[index] = wrist_delta * Rotation.from_quat(base_transforms[index, 3:])
        boxes = {}
        for index, point in points.items():
            center, extent = self.bounds_local[index]
            rotation = rotations[index]
            boxes[self.links[index]] = (
                point + rotation.apply(center),
                rotation.as_matrix(),
                extent,
            )
        return boxes

    def body_boxes(self, transforms):
        return body_boxes_at(self.links, transforms, self.body_bounds_local)

    def planned_arm_body_boxes(self, side, q, base_q, transforms):
        points, rotations, *_ = self._state_at(side, q, base_q, transforms)
        frames = transforms.copy()
        wrist = self.wrist[side]
        wrist_delta = rotations[wrist] * Rotation.from_quat(transforms[wrist, 3:]).inv()
        jaw_delta = q[self.grip[side]] - base_q[self.grip[side]]
        for i in self.arm_body_bounds[side]:
            if i in points:
                frames[i, :3], frames[i, 3:] = points[i], rotations[i].as_quat()
                continue
            rotation = wrist_delta * Rotation.from_quat(transforms[i, 3:])
            origin = points[wrist] + wrist_delta.apply(transforms[i, :3] - transforms[wrist, :3])
            name = self.links[i]
            if self.profile.is_valid_flap_contact_link(name):
                axis = np.asarray(MAPPING["joints"][name.replace("_Link", "_Joint")]["axis"])
                origin += rotation.apply(jaw_delta * axis)
            frames[i, :3], frames[i, 3:] = origin, rotation.as_quat()
        return body_boxes_at(self.links, frames, self.arm_body_bounds[side])

    def _sweep(
        self,
        phase,
        side,
        solution,
        obstacles_at_step,
        camera_margin,
        q,
        base_q,
        base_transforms,
        evidence,
        *,
        dest_jaw=None,
    ):
        arm = self.arm[side]
        min_clearance = float("inf")
        delta = np.zeros_like(q)
        delta[arm] = solution - q[arm]
        grip = self.grip[side]
        delta[grip] = 0.0 if dest_jaw is None else dest_jaw - q[grip]
        samples = sweep_sample_count(self.profile, delta, arm, [grip])
        other = "r" if side == "l" else "l"
        stationary = self._planned_boxes(other, q, base_q, base_transforms)
        panel_boxes = {
            ob["name"]: flap_panel_box(
                ob["hinge"],
                ob["angle"],
                ob["inward_sign"],
                ob["flap_axis"],
                half_width=ob.get("half_width"),
                depth=ob.get("depth"),
                yaw=ob.get("yaw", 0.0),
            )
            for ob in obstacles_at_step
        }
        obstacles_by_name = {**panel_boxes, **stationary}
        centers, rotations, extents = map(np.asarray, zip(*obstacles_by_name.values()))
        extents[len(panel_boxes) :] += preflight_margins(
            self.profile, other, stationary, camera_margin, stationary=True
        )
        body = self.body_boxes(base_transforms)
        body_evidence = dict(evidence, current_arm_joint_positions_rad=q[arm].tolist(),
                             candidate_arm_joint_solution_rad=solution.tolist(),
                             left_arm_joint_positions_rad=q[self.arm["l"]].tolist(),
                             right_arm_joint_positions_rad=q[self.arm["r"]].tolist())
        for fraction in np.linspace(0.0, 1.0, samples + 1):
            self.pulse()
            sample_q = q + fraction * delta
            check_arm_body_sample(
                self.profile, self.planned_arm_body_boxes(side, sample_q, base_q, base_transforms),
                body, camera_margin, phase=phase, side=side, fraction=fraction, evidence=body_evidence,
            )
            moving = self._planned_boxes(side, sample_q, base_q, base_transforms)
            local_centers, local_rotations, local_extents = map(np.asarray, zip(*moving.values()))
            local_extents += preflight_margins(self.profile, side, moving, camera_margin)
            gaps = oriented_box_gaps(
                (local_centers[:, None], local_rotations[:, None], local_extents[:, None]),
                (centers[None, :], rotations[None, :], extents[None, :]),
            )
            link_i, obstacle_i = np.unravel_index(np.argmin(gaps), gaps.shape)
            gap = float(gaps[link_i, obstacle_i])
            min_clearance = min(min_clearance, gap)
            if gap <= 0:
                link_name = list(moving)[link_i]
                obstacle_name = list(obstacles_by_name)[obstacle_i]
                raise ReachabilityError(
                    f"{link_name} swept into {obstacle_name} at {phase}",
                    dict(
                        reason="swept_collision",
                        phase=phase,
                        side=side,
                        link=link_name,
                        obstacle=obstacle_name,
                        clearance_mm=round(gap * 1000, 1),
                        sample_fraction=float(fraction),
                        current_arm_joint_positions_rad=q[arm].tolist(),
                        candidate_arm_joint_solution_rad=solution.tolist(),
                        left_arm_joint_positions_rad=q[self.arm["l"]].tolist(),
                        right_arm_joint_positions_rad=q[self.arm["r"]].tolist(),
                        **evidence,
                    ),
                )
        return min_clearance
