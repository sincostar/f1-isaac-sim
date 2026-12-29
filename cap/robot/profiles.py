"""Immutable robot contracts shared by the launcher, workcell and IK backend.

Tool origin is the closed distal reach datum. Tool axes are expressed as
columns in the wrist frame. F1 link7 already has +X along blade insertion,
+Y across the jaws and +Z along the flange. Its offset is not a pure X
translation. Both robots therefore use identity tool rotation.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def _f1_tips():
    data = json.loads((ROOT / "asset/f1/joint_mapping.json").read_text(encoding="utf8"))
    return MappingProxyType({
        s: tuple(data["wrist_to_tip"][s.upper()]["closed"]["wrist_to_tip_m"]) for s in "lr"
    })


@dataclass(frozen=True)
class DriveTuning:
    multiplier: float
    arm_damping: float
    body_damping: float
    locked_stiffness: float
    locked_damping: float


@dataclass(frozen=True)
class RobotProfile:
    name: str
    display_name: str
    torso_pitch_joint: str
    torso_pitch_bounds_deg: tuple[float, float]
    default_pitch: float
    gripper_unit: str
    camera_drift_margin_m: float
    monitor_camera_pose: tuple
    drive_tuning: DriveTuning | None
    preserve_ready_pose: bool = False
    tool_rotation_in_wrist: tuple = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))

    @property
    def default_params(self):
        return {"lean": self.default_pitch, "depth": 0.}

    @property
    def workcell_root(self):
        return "/UnboxingWorkcell" + self.display_name

    @property
    def robot_root(self):
        return self.workcell_root + "/Robot/" + self.display_name

    @property
    def stage_path(self):
        return ROOT / f"env/unboxing_workcell_{self.name}_isaac.usd"

    @property
    def box_path(self):
        return self.workcell_root + "/Workcell/Box"

    @property
    def base_link_path(self):
        return self.robot_root + "/Bodies/base_link"

    @property
    def anchor_joint_path(self):
        return self.robot_root + "/Joints/ChassisAnchor"

    @property
    def wrist_to_tip_m(self):
        if self.name == "f1":
            return _f1_tips()
        return MappingProxyType(dict.fromkeys("lr", (.244, 0., 0.)))

    @staticmethod
    def _prefix(side):
        return f"AR10_10_08{side.upper()}_W4C1C15"

    def arm_joint_names(self, side):
        if self.name == "f1":
            return [f"{self._prefix(side)}_joint_{i}" for i in range(1, 8)]
        base = {"l": 20, "r": 60}[side]
        return [f"idx{base+i}_arm_{side}_joint{i}" for i in range(1, 8)]

    def arm_link_names(self, side):
        prefix = self._prefix(side) if self.name == "f1" else f"arm_{side}"
        return [f"{prefix}_link{i}" for i in range(1, 8)]

    def wrist_link_name(self, side):
        return self.arm_link_names(side)[-1]

    def gripper_primary_joint(self, side):
        if self.name == "f1":
            return f"{side.upper()}_D_Claw_Joint"
        return f"gripper_{side}_inner_joint1"

    def is_gripper_joint(self, name):
        return name.endswith("_Claw_Joint") if self.name == "f1" else "gripper_" in name

    def jaw_position(self, jaw):
        return math.radians(jaw) if self.gripper_unit == "revolute_deg" else float(jaw)

    def is_movable_joint(self, name):
        if self.name == "f1":
            return name.startswith("AR10_10_08") or self.is_gripper_joint(name)
        return "_arm_" in name or self.is_gripper_joint(name)

    def is_valid_flap_contact_link(self, name):
        if self.name == "f1":
            return name in ("L_D_Claw_Link", "L_U_Claw_Link", "R_D_Claw_Link", "R_U_Claw_Link")
        return name.startswith("gripper_") and "_camera_" not in name

    def camera_tool_bounds_m(self, side):
        """Outward-rounded camera STL bounds relative to the distal datum.

        Used by the standalone panel-gap helpers. Runtime OBBs come from
        the actual collision meshes in the selected stage.
        """
        if self.name == "g2":
            return ((-.158, -.064), (-.048, .126), (-.055, .038)) if side == "l" else (
                (-.158, -.064), (-.126, .048), (-.038, .055))
        # F1 link7 bounds after the fixed shoe transform, rounded out to mm.
        bounds = ((-.022, .019), (.067, .116), (.230, .278)) if side == "l" else (
            (-.022, .019), (-.116, -.067), (.225, .274))
        pad = self.camera_drift_margin_m
        return tuple((lo-x-pad, hi-x+pad) for (lo, hi), x in zip(bounds, self.wrist_to_tip_m[side]))

    def camera_link_names(self, side):
        if self.name == "f1":
            return (f"{side.upper()}_arm_camera_Link",)
        return (f"gripper_{side}_camera_link",)

    def checked_wrist_attachment_links(self, side):
        base = [f"{side.upper()}_dh_gripper_base_link"] if self.name == "f1" else []
        return [*base, *self.camera_link_names(side)]

    def side_of_link(self, name):
        for side in "lr":
            if self.name == "f1":
                # Chin and ear cameras have the same L_/R_ prefixes.
                if (name.startswith(self._prefix(side)+"_") or
                        name in self.checked_wrist_attachment_links(side) or
                        (name.startswith(side.upper()+"_") and self.is_valid_flap_contact_link(name))):
                    return side
            elif name.startswith((f"arm_{side}_", f"gripper_{side}_")):
                return side
        return None

    @property
    def camera_specs(self):
        return self.camera_specs_for_rig("nominal")

    def camera_specs_for_rig(self, camera_rig):
        if camera_rig not in ("nominal", "calibrated_real"):
            raise ValueError(f"Unknown camera rig: {camera_rig!r}")
        calibrated = camera_rig == "calibrated_real"
        if calibrated and self.name != "f1":
            raise ValueError("Camera rig 'calibrated_real' requires F1")
        base = self.robot_root + "/Bodies/"
        head = "forehead_camera_Link" if self.name == "f1" else "head_link3"
        specs = {"head": (base + head + "/head_front_rgb", (640, 360) if calibrated else (480, 300))}
        for name in ("left", "right"):
            side = name[0]
            parent, size = ((self.camera_link_names(side)[0], (640, 360)) if self.name == "f1"
                            else (self.wrist_link_name(side), (480, 396)))
            specs[name] = (f"{base}{parent}/hand_{name}_rgb", (640, 480) if calibrated else size)
        return specs

    @property
    def wrist_min_depth_m(self):
        return .07 if self.name == "f1" else .02


PROFILES = {
    "g2": RobotProfile("g2", "G2", "idx03_body_joint3", (20., 59.), 37., "revolute_deg", 0.,
                       ((1.65, .91, 1.72), (.67, -.025, 1.09)), DriveTuning(3., 22., 95., 1500., 180.)),
    "f1": RobotProfile("f1", "F1", "body_joint_3", (10., 60.), 35., "prismatic_m", .006,
                       ((2.58, .94, 1.76), (.66, -.12, 1.00)), None, preserve_ready_pose=True),
}


def get_profile(name: str) -> RobotProfile:
    return PROFILES[name]

