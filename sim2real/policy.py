"""Unmodified F1 policies with live measurements or an isolated shadow."""
from __future__ import annotations

import json

import numpy as np

from .model import DATA
from .robot import CheckedModel
from cap.robot import policy_f1, policy_f1_free
from cap.robot.attempts import Attempts
from cap.robot.flap_vision import CATALOG, FLAPS


class ShadowCarton:
    """Hold the observed reset frame and play recorded flap angles at phase boundaries."""

    def __init__(self, visual, phases):
        self.visual, self.phases = visual, phases
        self.angles = phases["reset"]["angles"].copy()

    def __getattr__(self, key):
        return getattr(self.visual, key)

    def advance(self, phase):
        if phase in self.phases:
            self.angles.update(self.phases[phase]["angles"])

    def angle(self, flap):
        return self.angles[flap]

    inner_edge_angle = angle

    def clouds(self):
        # The physical carton cannot supply point clouds for hypothetical motion.
        return {view: np.empty((0, 3), dtype=float) for view in ("head", "left", "right")}

    def shallow_inner_angle(self, flap):
        angle = self.angle(flap)
        return angle if angle is not None and abs(angle) < 30 else None

    def refresh_pose(self, *, open_pair=False, max_step_m=None, closed_lid=False):
        return dict(
            updated=False,
            center_xy_m=self.center,
            yaw_deg=float(np.degrees(self.yaw)),
            pose_source="fixed_replay",
        )

    def probe_angle(self, flap, *, angle_range=(23.0, 94.0)):
        # Never ask the stationary physical carton about a hypothetical lift.
        angle = self.angle(flap)
        if angle is not None and angle_range[0] <= angle <= angle_range[1]:
            return angle
        return None


class Shadow(CheckedModel):
    def __init__(self, robot, visual):
        super().__init__(robot.cfg, live=True, pulse=robot.pulse)
        self.q = robot.joint_positions()
        self.visual, self.emit = visual, robot.emit
        self.live, self.feedback = robot.live, robot.feedback
        self.limits = self.live.limits.copy()
        self.synchronized_seen = False

    def execute_planned(self, plan):
        for row in plan:
            phase, s, goal, _, solution, _ = row
            if s == "lr" and not self.synchronized_seen:
                self.emit(
                    dict(
                        event="shadow_warning",
                        phase=phase,
                        rpc_executable=False,
                        message="This plan requires synchronized motion unavailable over HTTP RPC.",
                    )
                )
                self.synchronized_seen = True
            steps = self._advance_shadow(row)
            if s == "lr":
                self.emit(
                    dict(
                        event="shadow",
                        phase=phase,
                        side=s,
                        synchronized=True,
                        rpc_executable=False,
                        steps=steps,
                        target_rad={k: solution[k][:7] for k in s},
                        jaw_m={k: solution[k][7] for k in s},
                    )
                )
            else:
                self.emit(
                    dict(
                        event="shadow",
                        phase=phase,
                        side=s,
                        steps=steps,
                        target_rad=solution,
                        jaw_m=goal[2],
                    )
                )
            self.visual.advance(phase)

    def wait(self, ticks, phase=""):
        self.pulse()
        self.visual.advance(phase)


def run_policy(robot, visual, name):
    policy = policy_f1 if name == "standard" else policy_f1_free
    emit = robot.emit
    model = robot
    if not robot.execute:
        error, case = min(
            (max(abs(x - y) for x, y in zip(visual.dimensions, dims)), key)
            for dims, key in zip(CATALOG, ("f5", "f4", "f2s"))
        )
        if error > 0.03:
            emit(
                dict(
                    event="shadow_warning",
                    max_dimension_error_m=error,
                    message="No recording within 30 mm. Flap responses are extrapolated from "
                    + case
                    + ".",
                )
            )
        path = DATA / "replay" / case / "replay.json"
        phases = json.loads(path.read_text(encoding="utf8"))["phases"]
        visual.refresh_pose()
        replay = ShadowCarton(visual, phases)
        for flap in FLAPS:
            angle = visual.angle(flap)
            if angle is not None:
                replay.angles[flap] = angle
        emit(dict(event="dry_run", geometry="live", hypothetical_flap_responses=case))
        model = Shadow(robot, replay)
        visual = replay
    attempts = Attempts(model, visual, emit)
    result = policy.main(model, visual, model.profile.default_params, attempts=attempts)
    robot.joint_positions()
    return bool(result)
