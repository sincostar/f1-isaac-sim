"""The real control server's backend protocol, backed by measured PhysX state."""
import copy
import threading

from robot_demo.server.backends import BaseBackend
from robot_demo.server.waist import WaistPlanner
from robot_smoke.joint_control_core import PARTS, plan_joint, validate_opening, validate_speed


class IsaacBackend(BaseBackend):
    def __init__(self, settings, bridge):
        super().__init__(settings)
        self.bridge = bridge
        self.lock = threading.RLock()
        self.owned = None
        self.waist = WaistPlanner(settings.waist_urdf)
        from .features import IsaacEndpointPlanner, IsaacHeadPerception
        from robot_demo.server.arm_reset import ArmReset

        # Fail startup rather than silently replacing unavailable features with
        # mock feedback. The same planners and schema are used on both systems.
        self.endpoint = IsaacEndpointPlanner(self)
        for part in ("l", "r"):
            self.endpoint.measured(part)
        self.arm_reset = ArmReset(self)
        self.perception = IsaacHeadPerception(self)

    def snapshot(self):
        state = self.bridge.snapshot()
        with self.lock:
            state.update(powered_mask=sum(PARTS[p].mask for p in self.owned_parts),
                         robot_mode=3 if self.power_policy == "retain" or self.owned is None else PARTS[self.owned].mode,
                         profile=1, session_phase=0,
                         state=2 if state.pop("moving", False) else (1 if self.owned is not None else 0))
        state["cameras"] = self.camera_state()
        state["waist"] = self.waist_state(state["parts"]["b"]["degrees"])
        return state

    def frame(self, camera):
        with self.bridge.lock:
            return self.bridge.images.get(camera)

    def power_on(self, key):
        self.check_abort()
        with self.lock:
            retaining = self.power_policy == "retain" and not self.exclusive_body
            if self.owned is not None and not retaining:
                raise RuntimeError("请先下电当前分区")
            part = self.snapshot()["parts"][key]
            plan_joint(part["degrees"], part["lower_deg"], part["upper_deg"], 1, "+0")
            if retaining:
                self.retained_parts.add(key)
            self.owned = key

    def power_off(self):
        # Virtual power gates commands; physical position holding emulates the
        # stationary brakes. It does not drop the torso under gravity.
        self.bridge.halt.set()
        if not self.bridge.closed:
            self.bridge.call("hold", timeout=10)
        with self.lock:
            self.retained_parts.clear()
            self.owned = None

    def emergency_stop(self):
        self.abort.set()
        self.bridge.halt.set()

    def _move_targets(self, key, targets, speed):
        self.check_abort()
        validate_speed(speed)
        if not self.owns(key):
            raise RuntimeError("请先给所选分区上电")
        part = self.snapshot()["parts"][key]
        duration = 1.5*max(abs(a-b)/v for a,b,v in zip(targets, part["degrees"], part["velocity_deg_s"]))/speed
        return self.bridge.call("move", part=key, targets=list(targets), speed=speed,
                                guard=self.check_abort, timeout=max(30., duration*3+15))

    def move(self, key, axis, delta, speed, max_step):
        part = self.snapshot()["parts"][key]
        target = plan_joint(part["degrees"], part["lower_deg"], part["upper_deg"],
                            axis, f"{delta:+.10f}", max_step)
        return self._move_targets(key, target, speed)

    def _execute_endpoint(self, segment, speed):
        return self._move_targets(segment["part"], segment["target_deg"], speed)

    def gripper_open(self, side, opening):
        self.check_abort()
        opening = validate_opening(opening)
        return self.bridge.call("gripper", side=side, opening=opening,
                                guard=self.check_abort, timeout=30)

    def preview_lift(self, height, guard=None):
        part = self.snapshot()["parts"]["b"]
        return self.waist.plan(part["degrees"], part["lower_deg"], part["upper_deg"], height, guard)

    def lift(self, height, speed):
        self.last_lift_report = None
        self.check_abort()
        if self.owned is not None:
            raise RuntimeError("整体抬升前请先下电当前分区")
        plan, checks = self.preview_lift(height, self.check_abort)
        self.waist.origin = plan["start_position_m"][2] * 100
        self.waist.report = {"height_cm": height, "trajectory_checks": checks, "motions": []}
        self.waist.active = True
        try:
            self.exclusive_body = True
            self.power_on("b")
            for segment in checks["segments"]:
                feedback = self._move_targets("b", segment["target_deg"], speed)
                q = self.snapshot()["parts"]["b"]["degrees"]
                error = max(abs(a-b) for a, b in zip(q, segment["target_deg"]))
                measured = self.waist.model.fk(q)[2][3] - self.waist.origin / 100
                if error > .3 or abs(measured-segment["end_height_m"]) > .002:
                    raise RuntimeError("躯干抬升未实际到位")
                self.waist.report["motions"].append(dict(maximum_joint_error_deg=error,
                    measured_lift_m=measured, endpoint_verified=True, phase="verified", joint_feedback=feedback))
            measured_cm = self.waist.model.fk(self.snapshot()["parts"]["b"]["degrees"])[2][3]*100-self.waist.origin
            return {**self.waist.summary(plan, checks), "measured_lift_cm": measured_cm, "simulated": True}
        finally:
            try:
                self.power_off()
            finally:
                self.exclusive_body = False
                self.waist.last_lift_cm = self.waist.model.fk(self.snapshot()["parts"]["b"]["degrees"])[2][3]*100-self.waist.origin
                self.waist.active = False
                self.last_lift_report = copy.deepcopy(self.waist.report)

    def close(self):
        self.abort.set()
        self.power_off()
