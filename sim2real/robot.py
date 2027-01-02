"""Blocking checked policy actions over individually verified F1 tasks."""
from __future__ import annotations

import copy
import math
import sys
import threading
import time

import numpy as np

from .feedback import Feedback, Limits, SIDES, STROKE, observation
from .planning import SequenceModel
from .rpc_client import ControlOutcomeUnknownError, RPCError, epoch_of, identifier
from .wire import number, require
from cap.robot.clearance import MARGIN
from cap.robot.interface import ReachabilityError


def completed(task, part):
    execution = task["execution"]
    require(isinstance(execution, dict), "missing execution evidence")
    segments = execution["segments"]
    require(
        task["dispatch_committed"] is True
        and task["dispatch_decision"] == "COMMITTED"
        and task["cancel_requested"] is False
        and task["sdk_job_id"]
        and not task.get("error")
        and execution["has_unknown_result"] is False
        and segments
        and execution["completed_segments"] == list(range(len(segments)))
        and not execution["not_started_segments"]
        and execution["current_segment"] is None
        and all(
            seg["index"] == i
            and seg["part"] == part
            and seg["completed"] is True
            and seg["write_status"] == "ACCEPTED"
            and seg.get("outcome") is None
            for i, seg in enumerate(segments)
        ),
        "incomplete task evidence",
    )


class SynchronizedMotionUnsupported(RPCError):
    """The single-part HTTP transport cannot execute a synchronized trajectory."""


class CheckedModel(SequenceModel):
    """Apply the same deployed constraints during IK, shadow planning and execution."""

    live = None  # Plain offline models have only URDF bounds.

    def execute_planned(self, plan):
        for row in plan:
            self._advance_shadow(row)

    def _advance_shadow(self, row):
        """Advance the full joint vector at a common fraction for both arms."""
        _, side, goal, ticks, solution, start = row
        paired = side == "lr"
        if not paired:
            # Single-arm rows carry seven angles. Isaac sets the jaw at entry.
            jaw = self.profile.jaw_position(goal[2])
            solution = {side: np.r_[solution, jaw]}
            start = {side: np.r_[start, self.q[self.grip[side]]]}
        steps = max(1, math.ceil(ticks / 4))
        delta = {}
        for s in side:
            measured = self.q[[*self.arm[s], self.grip[s]]]
            require(np.array_equal(measured, start[s]), "shadow start mismatch")
            delta[s] = solution[s] - start[s]
            step = 0.020
            if self.live is not None:
                self.live.opening(s, solution[s][7])
                step = min(step, self.live.arms[s][0])
            steps = max(
                steps,
                math.ceil(np.abs(delta[s][:7]).max() / step),
                math.ceil(abs(delta[s][7]) / 0.062),
            )
        for i in range(1, steps + 1):
            self.pulse()
            sample = self.q.copy()
            for s in side:
                point = solution[s] if i == steps else start[s] + (i / steps) * delta[s]
                sample[self.arm[s]] = point[:7]
                for blade in "DU":
                    sample[self.names.index(f"{s.upper()}_{blade}_Claw_Joint")] = (
                        point[7] if paired else solution[s][7]
                    )
            if self.live is not None:
                for s in side:
                    self.live.check(self, self.feedback, sample, s)
            self.q = sample
        return steps

    def preflight(self, checkpoints):
        q = self.joint_positions()
        transforms = self.transforms(q)
        for phase, s, goal in checkpoints:
            self.pulse()
            target = self._arm_solution(phase, s, goal, q, transforms, preflight=True)
            self.check_plan([(phase, s, goal, 0, target, q[self.arm[s]])])

    def check_plan(self, plan):
        if self.live is None:
            return
        q = self.joint_positions()
        for phase, side, goal, _, target, start in plan:
            dual = side == "lr"
            paths = {}
            try:
                n = 1
                for s in side:
                    self.live.opening(s, goal[s][2] if dual else goal[2])
                    a, b = (start[s][:7], target[s][:7]) if dual else (start, target)
                    paths[s] = a, b - a
                    n = max(n, math.ceil(np.abs(b - a).max() / self.live.arms[s][0]))
                require(n <= 4096, "excessive step count")
                for i in range(1, n + 1):
                    for s, (a, delta) in paths.items():
                        q[self.arm[s]] = a + delta * (i / n)
                    for s in side:
                        self.live.check(self, self.feedback, q, s)
            except ValueError as exc:
                raise ReachabilityError(
                    str(exc), dict(reason="rpc_limits", side=s, phase=phase)
                ) from exc

    def preflight_sequence(self, checkpoints, obstacles, **options):
        plan, quality = super().preflight_sequence(checkpoints, obstacles, **options)
        self.check_plan(plan)
        return plan, quality


class Robot(CheckedModel):
    def __init__(self, client, cfg, *, execute=False, step_confirm=False, emit=lambda event: None):
        self.client, self.cfg, self.emit = client, cfg, emit
        self.execute, self.step_confirm = execute, step_confirm
        self._lock = threading.Lock()
        self._failed = False
        self._plans = {}
        self._synchronized = {}
        self._samples = set()
        self._phase = None
        self._last_check = 0.0
        super().__init__(cfg, live=True, pulse=self._pulse)
        self.feedback = Feedback(self, cfg)
        self.expected = None
        self.urdf_limits = self.limits.copy()

    def verify(self):
        require(self.expected is None and not self._failed, "already commissioned or stopped")
        self.feedback.service(self.client.state(), self.execute)
        self.feedback.tcp(self.client)
        self.live = Limits(self.client.limits()["parts"], self.cfg, self)
        self.limits = self.live.limits.copy()
        state, q, start = self._read()
        if state["service"]["mode"] == "control":
            status = observation(state["execution"], 2000, start, stamped=False)
            require(status["command"] == "IDLE", "another command is active")
            if self.execute:
                require(
                    status["stop"] == "OPEN" and state["powered"] is True,
                    "unconfirmed power or stop state",
                )
        for s in SIDES:
            self.live.check(self, self.feedback, q, s)
            if self.execute:
                self._binding(state, s, start)
        self.expected = q.copy()
        self.emit(
            dict(
                event="verified",
                service=self.feedback.identity,
                limits=self.live.arms,
                policy_version=self.live.version,
                tcp=self.cfg["tcp_preset"],
            )
        )
        return q

    def _read(self, moving=None, target=None):
        require(not self._failed, "robot interlock latched")
        started = time.perf_counter()
        state = self.client.state()
        self.feedback.service(state, self.execute)
        if self.execute:
            require(state["powered"] is True, "lost power indication")
        q, errors = self.feedback.decode(state, started, moving=moving)
        if self.expected is not None:
            expected = self.expected
            if moving is not None:
                # Only the active partition may leave its previous position.
                # Guard the measured interval between the last endpoint and this task's target.
                indices = (
                    self.feedback.axes[moving]
                    if moving.endswith("_arm")
                    else self.feedback.blades[moving[0]]
                )
                expected = expected.copy()
                start = expected[indices]
                expected[indices] = np.clip(
                    q[indices], np.minimum(start, target), np.maximum(start, target)
                )
            self.feedback.drift(q, expected, stationary=not self.execute)
        self._last_check = started
        self.emit(
            dict(
                event="state",
                instance=self.feedback.identity[0],
                epoch=self.feedback.identity[1],
                q=q,
                fk=errors,
                stamps={p + "." + k: v for (p, k), v in self.feedback.stamps.items()},
            )
        )
        return state, q, started

    def joint_positions(self):
        require(self.expected is not None, "verify robot first")
        return self._read()[1]

    def _pulse(self):
        # During execution _arm owns the final state/sample transaction.
        if not self._lock.locked() and time.perf_counter() - self._last_check >= 0.1:
            self.joint_positions()

    def _binding(self, state, s, started):
        part = SIDES[s] + "_arm"
        sample = state["control_samples"][part]
        base = sample["baseline"]
        device = state["devices"][part]
        sample_id = identifier(sample["sample_id"])
        require(
            sample_id not in self._samples
            and sample["instance_id"] == self.feedback.identity[0]
            and epoch_of(sample) == self.feedback.identity[1]
            and sample["policy_version"] == self.live.version
            and base["part"] == part
            and base["frame"] == "base_link"
            and base["axis_order"] == list(range(7))
            and all(type(axis) is int for axis in base["axis_order"])
            and base["joints"] == device["joints"]["value"]["position"]
            and base.get("pose") in (None, device["pose"]["value"]["values"]),
            "invalid control sample binding",
        )
        age = max(device[k]["source"]["age_ms"] for k in ("joints", "pose"))
        remaining = min(
            number(sample["valid_for_ms"]), self.cfg["max_joint_age_ms"] - age, 150 - age
        )
        deadline = started + remaining / 1000
        require(time.perf_counter() < deadline, "expired control sample")
        return (
            {k: sample[k] for k in ("instance_id", "sample_id", "control_epoch", "baseline")},
            deadline,
        )

    def _refresh(self):
        require(self.execute and not self._failed, "execution disabled or interlock latched")
        self.feedback.tcp(self.client)
        # Refuse to change a plan underneath the policy, even if limits widened.
        latest = Limits(self.client.limits()["parts"], self.cfg, self)
        require(
            latest.version == self.live.version
            and latest.arms == self.live.arms
            and latest.jaws == self.live.jaws
            and np.array_equal(latest.limits, self.limits)
            and latest.workspace.keys() == self.live.workspace.keys()
            and all(np.array_equal(v, self.live.workspace[k]) for k, v in latest.workspace.items()),
            "live limits changed",
        )

    def preflight_sequence(
        self, checkpoints, obstacles, *, camera_margin=MARGIN, table_z=None, return_to_start=False
    ):
        checkpoints = list(checkpoints)
        if not callable(obstacles):
            obstacles = list(obstacles)
        panels = [
            copy.deepcopy(list(obstacles(i)) if callable(obstacles) else obstacles)
            for i in range(len(checkpoints))
        ]
        plan, quality = super().preflight_sequence(
            checkpoints,
            panels.__getitem__,
            camera_margin=camera_margin,
            table_z=table_z,
            return_to_start=return_to_start,
        )
        paired = next((row for row in plan if row[1] == "lr"), None)
        if paired is not None:
            # The policy executes slices. Even a single-arm prefix of a mixed
            # sequence depends on the later synchronized motion being possible.
            for row in plan:
                self._synchronized[id(row)] = (row, paired[0])
            return plan, quality
        before = self.expected.copy()
        for row, panel in zip(plan, panels):
            _, s, goal, _, target, _ = row
            self._plans[id(row)] = (
                row,
                before.copy(),
                target.copy(),
                float(goal[2]),
                panel,
                camera_margin,
                table_z,
            )
            before[self.arm[s]] = target
            before[self.feedback.blades[s]] = goal[2]
        return plan, quality

    def _confirm(self, phase):
        if self.step_confirm and phase != self._phase:
            if not sys.stdin.isatty() or input(f"{phase}  Type GO to proceed: ").strip() != "GO":
                raise RPCError("operator stopped")
        self._phase = phase

    def _wait_task(self, accepted, part, target):
        self.emit(dict(event="accepted", part=part, receipt=accepted))
        instance, epoch = self.feedback.identity[:2]
        require(
            accepted["instance_id"] == instance and epoch_of(accepted) == epoch, "receipt changed"
        )
        task_id = accepted["task_id"]
        end = time.perf_counter() + self.cfg["task_timeout_s"]
        while time.perf_counter() < end:
            task = self.client.task(task_id)
            self.emit(dict(event="task", task=task))
            if time.perf_counter() >= end:
                raise ControlOutcomeUnknownError(f"late task response {task_id}")
            require(
                task["task_id"] == task_id
                and task["instance_id"] == instance
                and epoch_of(task) == epoch
                and task["policy_version"] == self.live.version,
                "task identity or policy changed",
            )
            phase = task["phase"]
            if phase == "SUCCEEDED":
                completed(task, part)
                return
            if phase == "UNKNOWN":
                raise ControlOutcomeUnknownError(f"UNKNOWN task {task_id}")
            if phase not in ("PLANNING", "SUBMITTING", "EXECUTING") or task["cancel_requested"]:
                raise RPCError(f"task {task_id} stopped: {phase} {task.get('error')}")
            if time.perf_counter() - self._last_check >= 0.08:
                self._read(part, target)
            time.sleep(self.cfg["poll_s"])
        raise ControlOutcomeUnknownError(f"task timeout {task_id}")

    def _endpoint(self, part, field):
        # Server state is sampled separately from task completion (50/100 ms).
        key = part, field
        previous = self.feedback.stamps[key]
        time.sleep(0.12 if field == "gripper_state" else 0.06)
        measured = self.joint_positions()
        require(self.feedback.stamps[key] > previous, "stalled endpoint feedback")
        return measured

    def _jaw(self, s, jaw):
        side = SIDES[s]
        goal = self.live.opening(s, jaw)
        max_delta = self.live.jaws[s][2]
        tolerance = self.cfg["jaw_tolerance_pct"]
        for _ in range(min(4096, math.ceil(100 / max_delta) * 2 + 1)):
            self._refresh()
            state, _, started = self._read()
            current = state["devices"][side + "_gripper"]["gripper_state"]["value"]["opening"]
            if abs(goal - current) <= tolerance:
                self.expected[self.feedback.blades[s]] = jaw
                return
            target = float(np.clip(goal, current - max_delta, current + max_delta))
            if target != goal:
                require(abs(target - current) > 0, "gripper step too small")
            self.emit(
                dict(
                    event="submit",
                    part=side + "_gripper",
                    phase=self._phase,
                    opening_percent=target,
                )
            )
            receipt = self.client.opening(
                side, target, self.feedback.identity[1], deadline=self._deadline(state, started)
            )
            self._wait_task(receipt, side + "_gripper", target * STROKE[s] / 100)
            self.expected[self.feedback.blades[s]] = target * STROKE[s] / 100
            measured = self._endpoint(side + "_gripper", "gripper_state")
            if target == goal:
                return
            actual = measured[self.grip[s]] * 100 / STROKE[s]
            require(abs(goal - actual) < abs(goal - current), "gripper progress stalled")
        raise RPCError("gripper progress stalled")

    def _deadline(self, state, started):
        devices = state["devices"]
        budgets = [
            self.cfg["max_joint_age_ms"] - devices[p]["joints"]["source"]["age_ms"]
            for p in self.feedback.axes
        ]
        for side in SIDES.values():
            budgets.append(
                self.cfg["max_joint_age_ms"] - devices[side + "_arm"]["pose"]["source"]["age_ms"]
            )
            budgets.append(500 - devices[side + "_gripper"]["gripper_state"]["source"]["age_ms"])
        return started + min(budgets) / 1000

    def _arm(self, s, target, panels, margin, table_z=None):
        part, indices = SIDES[s] + "_arm", self.arm[s]
        step, speed = self.live.arms[s]
        n = math.ceil(np.abs(target - self.expected[indices]).max() / step)
        for _ in range(2 * n + 3):
            self._refresh()
            state, q, started = self._read()
            delta = target - q[indices]
            distance = np.abs(delta).max()
            if distance < 1e-7:
                self.expected[indices] = target
                return
            end = distance <= step
            chunk = target if end else q[indices] + delta * (step / distance)
            # Recheck the measured sweep with no network calls between state and POST.
            next_q = q.copy()
            next_q[indices] = chunk
            self._checked_sweep(
                self._phase, s, q, next_q, q, self.transforms(q, collision=True), panels, margin, table_z, {}
            )
            self.live.check(self, self.feedback, next_q, s)
            body, deadline = self._binding(state, s, started)
            body.update(
                action=dict(kind="joint_target", part=part, values=chunk.tolist()),
                speed_scale=speed,
            )
            self._samples.add(body["sample_id"])
            self.emit(dict(event="submit", phase=self._phase, request=body))
            receipt = self.client.motion(
                body, deadline=min(deadline, self._deadline(state, started))
            )
            self._wait_task(receipt, part, chunk)
            self.expected[indices] = chunk
            measured = self._endpoint(part, "joints")
            if end:
                return
            require(np.abs(target - measured[indices]).max() < distance, "arm progress stalled")
        raise RPCError("arm progress stalled")

    def execute_planned(self, plan):
        require(self.execute and not self._failed, "execution disabled or interlock latched")
        if not self._lock.acquire(blocking=False):
            raise RPCError("another task is active")
        try:
            plan = list(plan)
            for row in plan:
                if row[1] == "lr" or id(row) in self._synchronized:
                    phase = self._synchronized.get(id(row), (row, row[0]))[1]
                    reason = (
                        "Synchronized dual-arm motion is unavailable on the single-part "
                        "HTTP RPC endpoint. Stop and re-center the carton."
                    )
                    self.emit(
                        dict(
                            event="motion_blocked",
                            side="lr",
                            phase=phase,
                            reason="synchronized_motion_unsupported",
                            message=reason,
                        )
                    )
                    raise SynchronizedMotionUnsupported(reason)
            for row in plan:
                require(id(row) in self._plans, "unknown or already executed plan")
                saved, before, target, jaw, panels, margin, table_z = self._plans.pop(id(row))
                require(
                    saved is row and np.array_equal(row[4], target) and row[2][2] == jaw,
                    "plan modified",
                )
                phase, s = row[:2]
                self._confirm(phase)
                measured = self.joint_positions()
                self.feedback.drift(measured, before)
                jaw_target = measured.copy()
                jaw_target[self.grip[s]] = jaw
                if jaw_target[self.grip[s]] != measured[self.grip[s]]:
                    self._checked_sweep(phase, s, measured, jaw_target, measured,
                                        self.transforms(measured, collision=True), [], margin, None, {})
                self._jaw(s, jaw)
                self._arm(s, target, panels, margin, table_z)
        except BaseException as exc:
            self._failed = True
            # Policies may try an alternative on planning failure only.
            if isinstance(exc, ReachabilityError):
                raise RPCError("measured sweep unsafe") from exc
            raise
        finally:
            self._lock.release()

    def wait(self, ticks, phase=""):
        if phase:
            self._confirm(phase)
        end = time.perf_counter() + ticks / 120
        while time.perf_counter() < end:
            self._pulse()
            time.sleep(max(0.0, min(0.05, end - time.perf_counter())))
        self.joint_positions()
