"""F1 sequence planning for both RPC and isolated shadow execution."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .model import Kinematics, MAPPING
from cap.robot.clearance import (
    MARGIN, check_arm_body_sample, flap_panel_box, oriented_box_gaps, preflight_margins,
    sweep_sample_count, sweep_with_body_branch,
)
from cap.robot.interface import ReachabilityError

# CameraRecorder._perception_bounds adds 3 mm along the longest unpadded
# mesh axis and 5 mm on the others. The longest axis can change after padding.
# These axes and half sizes were checked against the four f1.usd collision meshes.
_CLAW_AXES = {"L_U": 0, "L_D": 2, "R_U": 1, "R_D": 0}


def _obstacle(panel):
    if "box" in panel:
        box = panel["box"]
    else:
        box = flap_panel_box(
            panel["hinge"],
            panel["angle"],
            panel["inward_sign"],
            panel["flap_axis"],
            half_width=panel.get("half_width"),
            depth=panel.get("depth"),
            yaw=panel.get("yaw", 0.0),
        )
    center, axes, extent = (np.asarray(x, float) for x in box)
    padding = panel.get("padding", 0.0)
    if (
        not np.isfinite(padding)
        or padding < 0
        or center.shape != (3,)
        or extent.shape != (3,)
        or axes.shape != (3, 3)
        or not np.isfinite(center).all()
        or not np.isfinite(extent).all()
        or np.any(extent < 0)
        or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6)
    ):
        raise ValueError("invalid obstacle geometry")
    return center, axes, extent + padding


def _gaps(a, b):
    return oriented_box_gaps(tuple(v[:, None] for v in a), tuple(v[None, :] for v in b))


class SequenceModel(Kinematics):
    def _planned_boxes(self, side, q, base_q, base_transforms, *, include_claws=False):
        boxes = super()._planned_boxes(side, q, base_q, base_transforms)
        if include_claws:
            # Use the same fixed wrist attachments as FK, with the interpolated
            # jaw applied in each blade's own prismatic axis.
            wrist = self.wrist[side]
            center_world, axes, _ = boxes[self.links[wrist]]
            wrist_rotation = Rotation.from_matrix(axes)
            wrist_origin = center_world - wrist_rotation.apply(self.bounds_local[wrist][0])
            for blade in "UD":
                name = f"{side.upper()}_{blade}_Claw_Link"
                joint = name.replace("_Link", "_Joint")
                axis = np.asarray(MAPPING["joints"][joint]["axis"])
                local = np.asarray(self.data["attachments"][name]["local"])
                rotation = wrist_rotation * Rotation.from_matrix(local[:3, :3])
                origin = wrist_origin + wrist_rotation.apply(local[:3, 3])
                center, padded = self.perception_bounds[self.links.index(name)]
                padding = np.full(3, 0.005)
                padding[_CLAW_AXES[name[:3]]] = 0.003
                half = padded - padding
                boxes[name] = (
                    origin + rotation.apply(center + axis * q[self.grip[side]]),
                    rotation.as_matrix(),
                    half,
                )
        return boxes

    def _checked_sweep(
        self, phase, side, q, dest, base, transforms, obstacles, margin, table_z, evidence
    ):
        # Preserve the deployment kernel for ordinary single-arm flap motion.
        dual = side == "lr"
        if (
            not dual
            and table_z is None
            and all(not {"box", "padding", "allowed_links"}.intersection(p) for p in obstacles)
        ):
            return self._sweep(
                phase, side, dest[self.arm[side]], obstacles, margin, q, base, transforms, evidence,
                dest_jaw=dest[self.grip[side]],
            )

        panels = tuple(map(np.asarray, zip(*map(_obstacle, obstacles))))
        panel_names = [p["name"] for p in obstacles]
        delta = dest - q
        count = sweep_sample_count(self.profile, delta, [i for s in side for i in self.arm[s]],
                                   [self.grip[s] for s in side])
        clearance = math.inf
        body = self.body_boxes(transforms)

        def check(gaps, links, others, moving):
            nonlocal clearance
            i, j = np.unravel_index(np.argmin(gaps), gaps.shape)
            gap = float(gaps[i, j])
            if math.isnan(gap) or gap <= 0:
                raise ReachabilityError(
                    f"{links[i]} swept into {others[j]} at {phase}",
                    dict(
                        evidence,
                        reason="swept_collision",
                        phase=phase,
                        side=moving,
                        link=links[i],
                        obstacle=others[j],
                        clearance_mm=round(1000 * gap, 1),
                        sample_fraction=float(fraction),
                    ),
                )
            clearance = min(clearance, gap)

        for fraction in np.linspace(0.0, 1.0, count + 1):
            self.pulse()
            sample = q + fraction * delta
            arms, names = {}, {}
            for s in "lr":
                boxes = self._planned_boxes(
                    s, sample, base, transforms, include_claws=dual or table_z is not None
                )
                names[s] = list(boxes)
                centers, axes, extents = map(np.asarray, zip(*boxes.values()))
                extents += preflight_margins(
                    self.profile, s, boxes, margin, stationary=s not in side
                )
                arms[s] = centers, axes, extents
                if s not in side:
                    continue
                check_arm_body_sample(
                    self.profile, self.planned_arm_body_boxes(s, sample, base, transforms),
                    body, margin, phase=phase, side=s, fraction=fraction, evidence=evidence,
                )
                if table_z is not None:
                    lower = centers[:, 2] - np.sum(np.abs(axes[:, 2, :]) * extents, axis=1)
                    check((lower - table_z)[:, None], names[s], ["worktable"], s)
                if panels:
                    gaps = _gaps(arms[s], panels)
                    for j, ob in enumerate(obstacles):
                        for link in ob.get("allowed_links", ()):
                            if link in boxes:
                                gaps[names[s].index(link), j] = np.inf
                    check(gaps, names[s], panel_names, s)
            a, b = ("r", "l") if side == "r" else ("l", "r")
            check(_gaps(arms[a], arms[b]), names[a], names[b], side)
        return clearance

    def _home(self, s, goal, base, transforms, diagnostics):
        *_, tip, orientation = self._state_at(s, base, base, transforms)
        pos = np.linalg.norm(tip - goal[0])
        rot = np.degrees((orientation * goal[1].inv()).magnitude())
        if not (pos <= 0.001 and rot <= 0.5):
            raise ReachabilityError(
                "Return goal differs from the measured starting pose",
                dict(reason="return_to_start", side=s),
            )
        arm = self.arm[s]
        low, high = self.limits[arm].T
        margin = np.minimum(base[arm] - low, high - base[arm]).min()
        diagnostics.append((pos, rot, np.degrees(margin)))
        return base[arm]

    def preflight_sequence(
        self, checkpoints, obstacles, *, camera_margin=MARGIN, table_z=None, return_to_start=False
    ):
        checks = list(checkpoints)
        if return_to_start and (not checks or checks[-1][1] != "lr"):
            raise ValueError("Returning to start requires a final dual-arm checkpoint")
        if not checks or not np.isfinite(camera_margin) or camera_margin < 0:
            raise ValueError("empty plan or invalid camera margin")
        if table_z is not None and not math.isfinite(table_z):
            raise ValueError("nonfinite table_z")
        if not callable(obstacles):
            obstacles = tuple(obstacles)
        base = self.joint_positions()
        transforms = self.transforms(base, collision=True)
        q = base.copy()
        diagnostics, plan = [], []
        minimum = math.inf
        for i, (phase, side, goal, ticks) in enumerate(checks):
            self.pulse()
            if side not in ("l", "r", "lr"):
                raise ValueError("unknown checkpoint side")
            dual = side == "lr"
            goals = goal if dual else {side: goal}
            if set(goals) != set(side):
                raise ValueError("missing or extra arm goal")
            dest = q.copy()
            evidence = dict(
                waypoint_index=i,
                measured_left_rad=base[self.arm["l"]].tolist(),
                measured_right_rad=base[self.arm["r"]].tolist(),
            )
            for s in side:
                g = goals[s]
                detail = dict(
                    evidence,
                    target_m=np.asarray(g[0]).tolist(),
                    target_rotation_xyzw=g[1].as_quat().tolist(),
                )
                try:
                    if return_to_start and i == len(checks) - 1:
                        solution = self._home(s, g, base, transforms, diagnostics)
                    else:
                        solution = self._arm_solution(
                            phase,
                            s,
                            g,
                            q,
                            transforms,
                            preflight=True,
                            state=self._state_at(s, q, base, transforms),
                            diagnostics=diagnostics,
                        )
                    dest[self.arm[s]] = solution
                    jaw = self.profile.jaw_position(g[2])
                    lo, hi = self.limits[self.grip[s]]
                    if not lo <= np.float32(jaw) <= hi:
                        raise ReachabilityError(
                            "invalid jaw target", dict(reason="gripper_limit", side=s)
                        )
                    for blade in "UD":
                        dest[self.names.index(f"{s.upper()}_{blade}_Claw_Joint")] = jaw
                except ReachabilityError as exc:
                    self.reach_failure = None
                    raise ReachabilityError(str(exc), dict(exc.details or {}, **detail)) from exc
            panels = list(obstacles(i) if callable(obstacles) else obstacles)
            def sweep(end):
                return self._checked_sweep(phase, side, q, end, base, transforms, panels,
                                           camera_margin, table_z, evidence if dual else detail)

            if dual:
                gap = sweep(dest)
            else:
                def solve(preference, quality):
                    return self._arm_solution(phase, side, goal, q, transforms, preflight=True,
                                              state=self._state_at(side, q, base, transforms),
                                              diagnostics=quality, preference=preference)

                dest, gap = sweep_with_body_branch(self, side, dest, base, transforms,
                                                   diagnostics, solve, sweep)
            minimum = min(minimum, gap)
            if dual:
                indices = {s: [*self.arm[s], self.grip[s]] for s in side}
                target = {s: dest[idx] for s, idx in indices.items()}
                start = {s: q[idx] for s, idx in indices.items()}
            else:
                target, start = dest[self.arm[side]], q[self.arm[side]]
            plan.append((phase, side, goal, ticks, target, start))
            q = dest
        return (
            plan,
            (
                max(d[0] for d in diagnostics),
                max(d[1] for d in diagnostics),
                min(d[2] for d in diagnostics),
                minimum,
            ),
        )
