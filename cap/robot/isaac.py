"""Isaac robot parameter readout, joint locking, inverse kinematics and actuation."""
import math

import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .profiles import get_profile
from .interface import RobotParameters, ReachabilityError
from .clearance import (
    MARGIN, preflight_margins, flap_panel_box, oriented_box_gaps, world_boxes,
    arm_body_gaps, body_boxes_at, check_arm_body_sample, sweep_sample_count, sweep_with_body_branch,
)
from .usd_collision import local_collision_boxes

G2 = get_profile("g2").robot_root
WRIST_TO_TIP_M = get_profile("g2").wrist_to_tip_m["l"]
ROWS = np.array([0], dtype=np.int32)
ARM_LIMIT_AVOIDANCE_DEG = 2.0
ARM_LIMIT_AVOIDANCE_WEIGHT = 0.20
ARM_COMMAND_MARGIN_DEG = 5.0


class IsaacRobot:
    @staticmethod
    def prepare_stage(stage, profile=None):
        profile = profile or get_profile("g2")
        articulation = stage.GetPrimAtPath(profile.anchor_joint_path)
        articulation.GetAttribute("physxArticulation:enabledSelfCollisions").Set(True)
        bodies = [p for p in stage.GetPrimAtPath(profile.robot_root + "/Bodies").GetChildren()
                  if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        for i, body in enumerate(bodies):
            PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0)
            name = body.GetName()
            side = profile.side_of_link(name)
            for other in bodies[i + 1:]:
                other_name = other.GetName()
                other_side = profile.side_of_link(other_name)
                if (side == other_side or profile.is_ignored_body_collision(name, other_name)
                        or profile.is_ignored_body_collision(other_name, name)):
                    UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel().AddTarget(other.GetPath())

    def __init__(self, stage, view, torso_pitch, advance, profile=None, *, torso_posture=None):
        self.profile = profile = profile or get_profile("g2")
        self.tips = profile.wrist_to_tip_m
        self.tool_rotations = {s: Rotation.from_matrix(profile.tool_rotation_for(s)) for s in "lr"}
        self.tool_offsets = {s: self.tool_rotations[s].inv().apply(offset) for s, offset in self.tips.items()}
        self.check_reach = False
        self.reach_failure = None
        self.advance = advance
        self.robot = view.create_articulation_view(profile.base_link_path)
        if self.robot.count != 1:
            raise RuntimeError(f"{profile.display_name} articulation missing")
        self.robot_collisions = []
        self.safety_stop = False
        self.robot_min_distance = float("inf")
        self.names = list(self.robot.shared_metatype.dof_names)
        self.links = list(self.robot.shared_metatype.link_names)
        positions = self.robot.get_dof_positions().copy()
        # Set the chosen torso pitch once, then keep every non-arm/non-gripper
        # DOF fixed for the entire episode.
        pitch_index = self.names.index(self.profile.torso_pitch_joint)
        self.limits = self.robot.get_dof_limits()[0].copy()
        pitch = profile.default_pitch if torso_pitch is None else torso_pitch
        if profile.name == "g2":
            # The imported fold puts the lowest finger 18 mm into the legacy
            # tabletop. Curl the elbows at reset to give both fingers room.
            for side in "lr":
                elbow = self.names.index(profile.arm_joint_names(side)[3])
                positions[0, elbow] = np.clip(positions[0, elbow] - math.radians(8), *self.limits[elbow])
        if torso_posture is not None:
            for name, degrees in torso_posture.items():
                index = self.names.index(name)
                target = math.radians(degrees)
                if not self.limits[index, 0] <= target <= self.limits[index, 1]:
                    raise ValueError(f"Reset target for {name} exceeds its USD joint limits")
                positions[0, index] = target
        elif not profile.preserve_ready_pose or pitch != profile.default_pitch:
            positions[0, pitch_index] = np.clip(math.radians(pitch), *self.limits[pitch_index])
        if torso_posture is not None or not profile.preserve_ready_pose or pitch != profile.default_pitch:
            self.robot.set_dof_positions(positions, ROWS)
            self.robot.set_dof_velocities(np.zeros_like(positions), ROWS)
        self.target = self.robot.get_dof_position_targets().copy()
        if profile.name == "g2":
            elbows = [self.names.index(profile.arm_joint_names(side)[3]) for side in "lr"]
            self.target[:, elbows] = positions[:, elbows]
        # Only arm and gripper joints may move. Every other robot DOF is
        # latched to its reset pose and reasserted at every physics step.
        self.movable = np.array(
            [profile.is_movable_joint(n) for n in self.names], dtype=bool
        )
        self.locked_idx = np.flatnonzero(~self.movable)
        self.locked_positions = positions[:, self.locked_idx].copy()
        self.target[:, self.locked_idx] = self.locked_positions
        self.locked_max_error = 0.0
        self.arm_limit_observation = None
        arm_names = {name for side in "lr" for name in profile.arm_joint_names(side)}
        self.arm_indices = np.flatnonzero([n in arm_names for n in self.names])
        self.arm_links = {side: [self.links.index(n) for n in profile.arm_link_names(side)] for side in "lr"}
        self.max_target_step = np.full(len(self.names), 0.062)
        self.max_target_step[self.arm_indices] = 0.020
        tuning = profile.drive_tuning
        if tuning is not None:
            stiffness = self.robot.get_dof_stiffnesses().copy()
            damping = self.robot.get_dof_dampings().copy()
            for i, n in enumerate(self.names):
                if n in arm_names or "_body_" in n:
                    stiffness[0, i] *= tuning.multiplier
                    floor = tuning.arm_damping if n in arm_names else tuning.body_damping
                    damping[0, i] = max(damping[0, i], floor)
            locked = self.locked_idx
            stiffness[0, locked] = np.maximum(stiffness[0, locked], tuning.locked_stiffness)
            damping[0, locked] = np.maximum(damping[0, locked], tuning.locked_damping)
            self.robot.set_dof_stiffnesses(stiffness, ROWS)
            self.robot.set_dof_dampings(damping, ROWS)
        self.arm = {}
        self.wrist = {}
        self.grip = {}
        self.axes = {}
        self.pivots = {}
        for side in ("l", "r"):
            self.arm[side] = [self.names.index(n) for n in profile.arm_joint_names(side)]
            self.wrist[side] = self.links.index(profile.wrist_link_name(side))
            self.grip[side] = next(i for i, n in enumerate(self.names)
                                   if n.endswith(profile.gripper_primary_joint(side)))
            self.axes[side], self.pivots[side] = [], []
            for i in self.arm[side]:
                joint = UsdPhysics.RevoluteJoint.Get(
                    stage, profile.robot_root + "/Joints/" + self.names[i]
                )
                axis = Gf.Vec3f.Axis("XYZ".index(joint.GetAxisAttr().Get()))
                self.axes[side].append(
                    np.array(joint.GetLocalRot1Attr().Get().Transform(axis))
                )
                self.pivots[side].append(np.array(joint.GetLocalPos1Attr().Get()))
        self.envelope_checks = 0
        self.envelope_overlaps = {}
        self.arm_body_checks = 0
        self.arm_body_min_gap = float("inf")
        self.arm_body_min_pair = None
        self.bounds_local = {}
        self.sphere_local = self._collision_spheres(stage)
        cache = UsdGeom.XformCache()
        bodies = stage.GetPrimAtPath(profile.robot_root + "/Bodies")
        self.body_bounds_local = {}
        self.arm_body_bounds = {side: {} for side in "lr"}
        for index, name in enumerate(self.links):
            side = profile.side_of_link(name)
            boxes = tuple(local_collision_boxes(bodies.GetChild(name), cache))
            if boxes:
                local = self.body_bounds_local if side is None else self.arm_body_bounds[side]
                local[index] = boxes
        missing = set(profile.body_collision_links) - {self.links[i] for i in self.body_bounds_local}
        if missing:
            raise RuntimeError(f"Missing body collision geometry: {sorted(missing)}")
        self._posture_joints, self._jaw_joints = self._collision_joint_frames(stage)
        self.claws = {side: [] for side in "lr"}
        if profile.name == "f1":
            cache = UsdGeom.XformCache()
            for side in "lr":
                for blade in "UD":
                    name = f"{side.upper()}_{blade}_Claw"
                    link = self.links.index(name + "_Link")
                    points = self._collision_points(stage, cache, name + "_Link")
                    lower, upper = points.min(axis=0), points.max(axis=0)
                    joint = UsdPhysics.PrismaticJoint.Get(stage, profile.robot_root + "/Joints/" + name + "_Joint")
                    axis = Gf.Vec3f.Axis("XYZ".index(joint.GetAxisAttr().Get()))
                    direction = np.array(joint.GetLocalRot1Attr().Get().Transform(axis))
                    self.claws[side].append((link, (lower + upper) / 2, (upper - lower) / 2, direction))

    def lowered_f1_posture(self, stage, drop_m):
        """Lower the F1 shoulder frame while holding its orientation."""
        names = ("body_joint_1", "body_joint_2", self.profile.torso_pitch_joint)
        indices = [self.names.index(name) for name in names]
        ready = self.joint_positions()[indices].astype(float)
        links = self.robot.get_link_transforms()[0]
        pivots = []
        for name in names:
            joint = UsdPhysics.RevoluteJoint.Get(stage, f"{self.profile.robot_root}/Joints/{name}")
            child = joint.GetBody1Rel().GetTargets()[0].name
            transform = links[self.links.index(child)]
            pivots.append(transform[:3] + Rotation.from_quat(transform[3:]).apply(
                np.asarray(joint.GetLocalPos1Attr().Get())))
        lower_link, upper_link = np.diff(pivots, axis=0)
        desired = lower_link + upper_link - [0., 0., drop_m]

        def error(delta):
            # Joint 1 rotates about +X in the workcell. Joints 2 and 3
            # rotate about -X, so delta[0]-delta[1] preserves upper-body pitch.
            position = (Rotation.from_euler("x", delta[0]).apply(lower_link) +
                        Rotation.from_euler("x", delta[0] - delta[1]).apply(upper_link))
            return (position - desired)[1:] * [1., 3.]

        margin = math.radians(1.)
        low, high = self.limits[indices[:2]].T
        bounds = low + margin - ready[:2], high - margin - ready[:2]
        delta = least_squares(error, np.clip([0., 0.], *bounds), bounds=bounds).x
        posture = np.rad2deg(ready + [*delta, delta[0] - delta[1]])
        low_pitch, high_pitch = self.profile.torso_pitch_bounds_deg
        if not low_pitch <= posture[2] <= high_pitch or np.linalg.norm(error(delta)) > .030:
            raise ReachabilityError("The observed work surface is outside the F1 torso reset range")
        return dict(zip(names, map(float, posture)))

    def parameters(self):
        return RobotParameters(
            joint_names=tuple(self.names),
            joint_limits_rad=self.limits.copy(),
            movable_joint_names=tuple(n for n, movable in zip(self.names, self.movable) if movable),
            wrist_to_tip_m=self.tips["l"],
            wrist_to_tip_by_side_m=self.tips,
            gripper_unit=self.profile.gripper_unit,
        )

    def joint_positions(self):
        return self.robot.get_dof_positions()[0].copy()

    def initial_pose(self, tick):
        """Sample the full robot after settling and before the first task action."""
        pose = self.joint_positions().tolist()
        root = self.robot.get_root_transforms()[0].tolist()
        return {
            "robot": self.profile.display_name,
            "root_world_position_m": root[:3],
            "root_world_quaternion_xyzw": root[3:],
            "physics_step": tick,
            "units": "radians" if self.profile.gripper_unit == "revolute_deg" else "radians, claw joints in metres",
            "joint_names": self.names,
            "positions": pose,
            "positions_degrees": [None if self.profile.gripper_unit == "prismatic_m" and self.profile.is_gripper_joint(self.names[i])
                                  else round(math.degrees(v), 6)
                                  for i, v in enumerate(pose)],
            "locked_joint_names": [self.names[i] for i in self.locked_idx],
            "movable_joint_names": [self.names[i] for i in np.flatnonzero(self.movable)],
            "torso_pitch_degrees": round(
                math.degrees(pose[self.names.index(self.profile.torso_pitch_joint)]), 6
            ),
            "rule": "only arm and gripper joints may move",
        }

    def contact(self, pair, tick):
        root = self.profile.robot_root + "/Bodies/"
        if not all(path.startswith(root) for path in pair):
            return
        names = [path[len(root):].split("/", 1)[0] for path in pair]
        if any(name not in self.links for name in names):
            return
        sides = [self.profile.side_of_link(name) for name in names]
        if set(sides) == {"l", "r"}:
            event = dict(tick=tick, left=names[sides.index("l")], right=names[sides.index("r")])
        elif (sides[0] is None) != (sides[1] is None):
            arm, body = names if sides[0] is not None else names[::-1]
            if self.profile.is_ignored_body_collision(arm, body):
                return
            event = dict(tick=tick, arm=arm, body=body)
        else:
            return
        if event not in self.robot_collisions:
            self.robot_collisions.append(event)
        self.safety_stop = True

    def after_step(self, tick):
        """Measure distances between left and right arm link origins."""
        transforms = self.robot.get_link_transforms()[0]
        left = self.arm_links["l"]
        right = self.arm_links["r"]
        if not left or not right:
            raise RuntimeError("Missing arm links for inter-arm clearance check")
        distance, i, j = min(
            (float(np.linalg.norm(transforms[i, :3] - transforms[j, :3])), i, j)
            for i in left for j in right
        )
        self.robot_min_distance = min(self.robot_min_distance, distance)
        if distance < 0.025:
            self.robot_collisions.append(
                {
                    "tick": tick,
                    "left": self.links[i],
                    "right": self.links[j],
                    "distance_m": round(distance, 4),
                }
            )
            self.safety_stop = True
        positions = self.robot.get_dof_positions()
        if self.check_reach:
            indices = self.arm_indices
            margins = np.minimum(positions[0, indices] - self.limits[indices, 0],
                                 self.limits[indices, 1] - positions[0, indices])
            nearest = int(np.argmin(margins))
            deg = float(np.degrees(margins[nearest]))
            if self.arm_limit_observation is None or deg < self.arm_limit_observation["margin_deg"]:
                self.arm_limit_observation = dict(joint=self.names[indices[nearest]],
                                                  tick=tick, margin_deg=deg)
        locked_error = (
            np.max(
                np.abs(
                    positions[:, self.locked_idx]
                    - self.locked_positions
                )
            )
            if self.locked_idx.size
            else 0.0
        )
        self.locked_max_error = max(self.locked_max_error, float(locked_error))

    def before_step(self):
        self.target[:, self.locked_idx] = self.locked_positions
        self.robot.set_dof_position_targets(self.target, ROWS)
        # Clamp the locked DOFs before each solve. This prevents reaction
        # forces from moving the torso, head, or wheel joints.
        if self.locked_idx.size:
            clamped = self.robot.get_dof_positions().copy()
            clamped[:, self.locked_idx] = self.locked_positions
            self.robot.set_dof_positions(clamped, ROWS)
            velocities = self.robot.get_dof_velocities().copy()
            velocities[:, self.locked_idx] = 0.0
            self.robot.set_dof_velocities(velocities, ROWS)

    def telemetry(self):
        return dict(
            reach_failure=self.reach_failure,
            arm_limit_observation=self.arm_limit_observation,
            robot_collisions=list(self.robot_collisions),
            envelope_checks=self.envelope_checks,
            envelope_ok=self.envelope_checks > 0 and not self.envelope_overlaps,
            envelope_overlaps=list(self.envelope_overlaps.values()),
            arm_body_checks=self.arm_body_checks,
            arm_body_min_clearance_mm=(round(self.arm_body_min_gap * 1000, 3)
                                       if self.arm_body_min_pair is not None else None),
            arm_body_min_pair=self.arm_body_min_pair,
            safety_ok=not self.safety_stop,
            robot_min_distance_m=(
                None
                if not np.isfinite(self.robot_min_distance)
                else round(self.robot_min_distance, 4)
            ),
            locked_joint_max_error_deg=round(math.degrees(self.locked_max_error), 4),
            locked_joint_names=[self.names[i] for i in self.locked_idx],
            tips={s: np.round(self.pose(s)[0], 3).tolist() for s in self.arm},
        )

    def pose(self, side):
        tf = self.robot.get_link_transforms()[0, self.wrist[side]]
        rot = Rotation.from_quat(tf[3:])
        return tf[:3] + rot.apply(self.tips[side]), self._tool_orientation(side, rot)

    def _tool_orientation(self, side, wrist):
        rotation = self.tool_rotations[side]
        return wrist if rotation.magnitude() == 0 else wrist * rotation

    def _collision_points(self, stage, cache, name):
        link_prim = stage.GetPrimAtPath(self.profile.robot_root + "/Bodies/" + name)
        body_from_world = cache.GetLocalToWorldTransform(link_prim).GetInverse()
        points = []
        for prim in Usd.PrimRange(link_prim):
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                body_from_mesh = cache.GetLocalToWorldTransform(prim) * body_from_world
                points.extend(body_from_mesh.Transform(Gf.Vec3d(p))
                              for p in UsdGeom.Mesh(prim).GetPointsAttr().Get())
        if not points:
            raise RuntimeError(f"No collision mesh for {name}")
        return np.asarray(points, dtype=float)

    def _collision_spheres(self, stage):
        """Build conservative local spheres around the imported collision meshes."""
        transforms = UsdGeom.XformCache()
        spheres = {}
        for side in ("l", "r"):
            names = self.profile.arm_link_names(side) + self.profile.checked_wrist_attachment_links(side)
            for name in names:
                link_index = self.links.index(name)
                local = self._collision_points(stage, transforms, name)
                lower, upper = local.min(axis=0), local.max(axis=0)
                center = (lower + upper) / 2
                radius = float(np.max(np.linalg.norm(local - center, axis=1)))
                spheres[link_index] = (center, radius)
                self.bounds_local[link_index] = (center, (upper - lower) / 2)
        return spheres

    def _collision_joint_frames(self, stage):
        """Cache the moving branches for torso and wrist-attachment poses."""
        branches = {}
        for prim in stage.GetPrimAtPath(self.profile.robot_root + "/Joints").GetChildren():
            joint = UsdPhysics.Joint(prim)
            if not joint or joint.GetExcludeFromArticulationAttr().Get():
                continue
            parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if parent and child and parent[0].name in self.links and child[0].name in self.links:
                branches[self.links.index(child[0].name)] = self.links.index(parent[0].name), joint

        def ancestry(index):
            chain = []
            while index in branches:
                chain.append(index)
                index = branches[index][0]
            return chain

        chains = [ancestry(i) for i in range(len(self.links))]
        posture, jaw = [], {s: [] for s in "lr"}
        for child in sorted(branches, key=lambda index: len(chains[index]), reverse=True):
            joint = branches[child][1]
            prim = joint.GetPrim()
            name = prim.GetName()
            revolute = prim.IsA(UsdPhysics.RevoluteJoint)
            if not revolute and not prim.IsA(UsdPhysics.PrismaticJoint):
                continue
            side = self.profile.side_of_link(self.links[child])
            mimic = "physxMimicJoint:" + ("rotX" if revolute else "transX") + ":"
            references = prim.GetRelationship(mimic + "referenceJoint").GetTargets()
            if side is None and name in self.names:
                target, multiplier, result = self.names.index(name), 1., posture
            elif side is not None and (references or name == self.names[self.grip[side]]):
                target, multiplier, result = self.grip[side], 1., jaw[side]
                if references:
                    target = self.names.index(references[0].name)
                    multiplier = -prim.GetAttribute(mimic + "gearing").Get()
            else:
                continue
            axis = Gf.Vec3f.Axis("XYZ".index(prim.GetAttribute("physics:axis").Get()))
            direction = np.array(joint.GetLocalRot1Attr().Get().Transform(axis))
            pivot = np.array(joint.GetLocalPos1Attr().Get())
            descendants = np.array([i for i, chain in enumerate(chains) if child in chain])
            result.append((target, multiplier, child, descendants, direction, pivot, revolute))
        return posture, jaw

    @staticmethod
    def _branch_transforms(transforms, delta, joints):
        # Apply world-frame screw motions distal to proximal, using the
        # starting pivot and axis of each joint. Only its descendants move.
        result = transforms.copy()
        for index, multiplier, child, descendants, axis, pivot, revolute in joints:
            travel = delta[index] * multiplier
            if not travel:
                continue
            pose = transforms[child]
            base = Rotation.from_quat(pose[3:])
            if revolute:
                center = pose[:3] + base.apply(pivot)
                turn = Rotation.from_rotvec(base.apply(axis) * travel)
                result[descendants, :3] = center + turn.apply(result[descendants, :3] - center)
                result[descendants, 3:] = (turn * Rotation.from_quat(result[descendants, 3:])).as_quat()
            else:
                result[descendants, :3] += base.apply(axis) * travel
        return result

    def posture_transforms(self, transforms, delta):
        return self._branch_transforms(transforms, delta, self._posture_joints)

    def body_boxes(self, transforms):
        return body_boxes_at(self.links, transforms, self.body_bounds_local)

    def planned_arm_body_boxes(self, side, q, base_q, transforms, *, state=None):
        points, rotations, *_ = state or self._state_at(side, q, base_q, transforms)
        wrist = self.wrist[side]
        frames = self._branch_transforms(transforms, q - base_q, self._jaw_joints[side])
        fixed = [i for i in self.arm_body_bounds[side] if i not in points]
        wrist_delta = rotations[wrist] * Rotation.from_quat(transforms[wrist, 3:]).inv()
        frames[fixed, :3] = points[wrist] + wrist_delta.apply(frames[fixed, :3] - transforms[wrist, :3])
        frames[fixed, 3:] = (wrist_delta * Rotation.from_quat(frames[fixed, 3:])).as_quat()
        for i, point in points.items():
            frames[i, :3], frames[i, 3:] = point, rotations[i].as_quat()
        return body_boxes_at(self.links, frames, self.arm_body_bounds[side])

    def check_envelopes(self, panels, tick, phase, *, external=True):
        """Independent acceptance check over every measured physics step."""
        self.envelope_checks += 1
        transforms = self.robot.get_link_transforms()[0]
        body = self.body_boxes(transforms)
        names, arms = body_boxes_at(self.links, transforms,
                                    {**self.arm_body_bounds["l"], **self.arm_body_bounds["r"]})
        gaps = arm_body_gaps(self.profile, names, arms, body, nearest=True)
        self.arm_body_checks += 1
        i, j = np.unravel_index(np.argmin(gaps), gaps.shape)
        if gaps[i, j] < self.arm_body_min_gap:
            self.arm_body_min_gap = float(gaps[i, j])
            self.arm_body_min_pair = [names[i], body[0][j]]
        for i, j in np.argwhere(gaps <= 0):
            key = (names[i], body[0][j])
            self.envelope_overlaps.setdefault(key, dict(tick=tick, phase=phase, bodies=list(key)))
        if not external:
            return
        def record_overlaps(first, second):
            names_a, names_b = tuple(first), tuple(second)
            a = tuple(map(np.asarray, zip(*first.values())))
            b = tuple(map(np.asarray, zip(*second.values())))
            distance = np.linalg.norm(a[0][:, None] - b[0][None, :], axis=-1)
            radii = np.linalg.norm(a[2], axis=-1)[:, None] + np.linalg.norm(b[2], axis=-1)[None, :]
            i, j = np.where(distance <= radii)
            if i.size:
                overlap = oriented_box_gaps(tuple(x[i] for x in a), tuple(x[j] for x in b)) <= 0
                for row, col in zip(i[overlap], j[overlap]):
                    key = names_a[row], names_b[col]
                    self.envelope_overlaps.setdefault(key, dict(tick=tick, phase=phase, bodies=list(key)))

        boxes = {self.links[i]: box for i, box in world_boxes(transforms, self.bounds_local).items()}
        left = {name: box for name, box in boxes.items() if self.profile.side_of_link(name) == "l"}
        right = {name: box for name, box in boxes.items() if self.profile.side_of_link(name) == "r"}
        record_overlaps(left, right)
        if panels:
            record_overlaps(boxes, panels)

    def _state_at(self, side, q, base_q, base_transforms):
        """Forward the arm's measured link frames to a planned joint state."""
        arm = self.arm[side]
        deltas = q[arm] - base_q[arm]
        link_indices = self.arm_links[side]
        base_links = base_transforms[link_indices]
        base_rotations = Rotation.from_quat(base_links[:, 3:])
        base_axes = base_rotations.apply(self.axes[side])
        base_pivots = base_links[:, :3] + base_rotations.apply(self.pivots[side])
        rotations = [Rotation.from_rotvec(axis * delta)
                     for axis, delta in zip(base_axes, deltas)]

        def move_point(point, through):
            point = np.asarray(point, dtype=float).copy()
            for index in range(through, -1, -1):
                point = base_pivots[index] + rotations[index].apply(
                    point - base_pivots[index]
                )
            return point

        def move_axis(axis, through):
            axis = np.asarray(axis, dtype=float).copy()
            for index in range(through - 1, -1, -1):
                axis = rotations[index].apply(axis)
            return axis

        link_points, link_rotations = {}, {}
        for link_number in range(1, 8):
            link_index = link_indices[link_number-1]
            link_points[link_index] = move_point(
                base_transforms[link_index, :3], link_number - 1
            )
            rotation = Rotation.from_quat(base_transforms[link_index, 3:])
            for joint_index in range(link_number - 1, -1, -1):
                rotation = rotations[joint_index] * rotation
            link_rotations[link_index] = rotation
        pivots = [move_point(point, index - 1) if index else point.copy()
                  for index, point in enumerate(base_pivots)]
        axes = [move_axis(axis, index) for index, axis in enumerate(base_axes)]
        wrist_index = self.wrist[side]
        wrist_rotation = link_rotations[wrist_index]
        tip = link_points[wrist_index] + wrist_rotation.apply(self.tips[side])
        return link_points, link_rotations, axes, pivots, tip, self._tool_orientation(side, wrist_rotation)


    def wait(self, ticks, phase=""):
        self.advance(ticks, phase)

    def _arm_solution(self, phase, side, goal, q, transforms, preflight=False,
                      state=None, diagnostics=None, preference=None):
        point, orient, jaw = goal
        arm = self.arm[side]
        f1 = self.profile.name == "f1" and self.check_reach
        # F1 places an individual blade in a narrow gap. Use a smaller
        # continuity penalty and validate the resulting placement more tightly.
        continuity = .002 if f1 else .015
        anchor = q[arm] if preference is None else preference
        position_tolerance = .012 if f1 else .035
        rotation_tolerance = 10. if f1 else 25.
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
                limit_cost = .015 * np.maximum(0., math.radians(18.) - margin)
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
            skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
            theta = np.linalg.norm(rv)
            factor = (1. - .5*theta / np.tan(.5*theta)) / theta**2 if theta > 1e-3 else 1./12.
            log_jac = np.eye(3) - .5*skew + factor * skew @ skew
            margin = np.minimum(angles - lo, hi - angles)
            limit_slope = .015 * np.where(angles - lo < hi - angles, -1., 1.)
            limit_slope[margin >= math.radians(18.)] = 0.
            return np.vstack((np.cross(joint_axes, p - joint_pivots).T,
                              .13 * log_jac @ np.asarray(joint_axes).T,
                              continuity * np.eye(7), np.diag(limit_slope)))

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
                seeds = [(lo+hi)/2, lo*.25+hi*.75, lo*.75+hi*.25]
                for seed in seeds:
                    candidate = least_squares(residual, seed, bounds=(lo,hi), max_nfev=100,
                                              jac=jacobian if f1 else "2-point")
                    if (state is not None or not preflight) and np.max(np.abs(candidate.x-q[arm])) > np.pi/2:
                        continue
                    cp, cr = forward(candidate.x)
                    pe = float(np.linalg.norm(cp-point))
                    re = float(np.degrees((cr*orient.inv()).magnitude()))
                    if max(pe/position_tolerance,re/rotation_tolerance) < max(
                            position_error/position_tolerance,rotation_error/rotation_tolerance):
                        result, position_error, rotation_error = candidate, pe, re
                    if position_error <= position_tolerance and rotation_error <= rotation_tolerance:
                        break
            # A chain-length bound is independent of the IK seed. For the
            # orientation-specific wrist target we also account for angular tolerance.
            wrist_goal = point - orient.apply(self.tool_offsets[side])
            wrist_pos = (transforms[self.wrist[side], :3] if state is None
                         else state[0][self.wrist[side]])
            chain = np.vstack([pivots, wrist_pos])
            radius = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()
            excess = float(np.linalg.norm(wrist_goal - pivots[0]) - radius)
            margin = np.minimum(result.x - self.limits[arm, 0], self.limits[arm, 1] - result.x)
            closest = int(np.argmin(margin))
            arm_margin_deg = float(np.degrees(np.min(margin)))
            if diagnostics is not None:
                diagnostics.append((position_error, rotation_error, arm_margin_deg))
            if position_error > position_tolerance or rotation_error > rotation_tolerance or arm_margin_deg < .5:
                if arm_margin_deg < .5:
                    reason = "joint_margin"
                else:
                    reason = "outside_wrist_span" if excess > .035 + 2*np.linalg.norm(self.tips[side])*np.sin(np.deg2rad(12.5)) else "ik_tolerance"
                self.reach_failure = dict(
                    reason=reason, phase=phase, side=side, target_m=point.tolist(),
                    position_error_mm=round(position_error*1000, 1),
                    rotation_error_deg=round(rotation_error, 1),
                    nearest_joint=self.names[arm[closest]],
                    joint_margin_deg=round(float(np.degrees(margin[closest])), 2),
                    min_solution_margin_deg=round(arm_margin_deg, 3),
                    current_arm_joint_positions_rad=q[arm].tolist(),
                    candidate_arm_joint_solution_rad=result.x.tolist(),
                    left_arm_joint_positions_rad=q[self.arm["l"]].tolist(),
                    right_arm_joint_positions_rad=q[self.arm["r"]].tolist(),
                    wrist_span_excess_mm=round(excess*1000, 1),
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
                raise ReachabilityError(f"{side}: requested jaw outside joint limits", self.reach_failure)
        return result.x

    def _planned_boxes(self, side, q, base_q, base_transforms, *, include_claws=False, state=None):
        points, rotations, *_ = state or self._state_at(side, q, base_q, base_transforms)
        points, rotations = points.copy(), rotations.copy()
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
            boxes[self.links[index]] = (point + rotation.apply(center), rotation.as_matrix(), extent)
        if include_claws:
            jaw_delta = q[self.grip[side]] - base_q[self.grip[side]]
            for link, center, extent, axis in self.claws[side]:
                rotation = wrist_delta * Rotation.from_quat(base_transforms[link, 3:])
                point = points[wrist] + wrist_delta.apply(base_transforms[link, :3] - base_transforms[wrist, :3])
                boxes[self.links[link]] = (point + rotation.apply(center + jaw_delta * axis),
                                          rotation.as_matrix(), extent)
        return boxes

    def _preflight_bimanual_step(self, phase, goals, ticks, q, base_q, base_transforms,
                                 obstacles, camera_margin, table_z, diagnostics, index, home, body):
        next_q = q.copy()
        for side in "lr":
            goal = goals[side]
            state = self._state_at(side, q, base_q, base_transforms)
            try:
                arm = self.arm[side]
                if home:
                    _, _, _, _, tip, wrist = self._state_at(side, base_q, base_q, base_transforms)
                    position_error = np.linalg.norm(tip - goal[0])
                    rotation_error = np.degrees((wrist * goal[1].inv()).magnitude())
                    if position_error > .001 or rotation_error > .5:
                        raise ReachabilityError("Return goal differs from the measured starting pose")
                    next_q[arm] = base_q[arm]
                    margin = np.min(np.minimum(base_q[arm] - self.limits[arm, 0],
                                               self.limits[arm, 1] - base_q[arm]))
                    diagnostics.append((position_error, rotation_error, np.degrees(margin)))
                else:
                    next_q[arm] = self._arm_solution(
                        phase, side, goal, q, base_transforms, preflight=True,
                        state=state, diagnostics=diagnostics,
                    )
            except ReachabilityError as exc:
                self.reach_failure = None
                raise ReachabilityError(str(exc), dict(
                    exc.details or {}, waypoint_index=index,
                    target_rotation_xyzw=goal[1].as_quat().tolist(),
                )) from exc
            next_q[self.grip[side]] = self.profile.jaw_position(goal[2])

        delta = next_q - q
        samples = sweep_sample_count(self.profile, delta, self.arm_indices, list(self.grip.values()))
        obstacle_boxes = {}
        for panel in obstacles:
            if "box" in panel:
                box = panel["box"]
            else:
                box = flap_panel_box(
                    panel["hinge"], panel["angle"], panel["inward_sign"], panel["flap_axis"],
                    half_width=panel.get("half_width"), depth=panel.get("depth"),
                    yaw=panel.get("yaw", 0.),
                )
            center, rotation, extent = box
            obstacle_boxes[panel["name"]] = center, rotation, extent + panel.get("padding", 0.)
        panel_array = tuple(map(np.asarray, zip(*obstacle_boxes.values())))
        min_clearance = float("inf")

        def check(gaps, links, others, side):
            nonlocal min_clearance
            pair = np.unravel_index(np.argmin(gaps), gaps.shape)
            gap = float(gaps[pair])
            min_clearance = min(min_clearance, gap)
            if gap <= 0:
                link, obstacle = links[pair[0]], others[pair[1]]
                raise ReachabilityError(
                    f"{link} swept into {obstacle} at {phase}",
                    dict(reason="swept_collision", phase=phase, side=side, link=link,
                         obstacle=obstacle, clearance_mm=round(gap * 1000, 1),
                         waypoint_index=index, sample_fraction=float(fraction)),
                )

        for fraction in np.linspace(0., 1., samples + 1):
            sample_q = q + fraction * delta
            arms, names = {}, {}
            for side in "lr":
                state = self._state_at(side, sample_q, base_q, base_transforms)
                check_arm_body_sample(
                    self.profile, self.planned_arm_body_boxes(side, sample_q, base_q, base_transforms, state=state),
                    body, camera_margin, phase=phase, side=side, fraction=fraction,
                    evidence=dict(waypoint_index=index),
                )
                boxes = self._planned_boxes(side, sample_q, base_q, base_transforms,
                                            include_claws=True, state=state)
                names[side] = list(boxes)
                centers, axes, extents = map(np.asarray, zip(*boxes.values()))
                extents += preflight_margins(self.profile, side, boxes, camera_margin)
                arms[side] = centers, axes, extents
                if table_z is not None:
                    lower = centers[:, 2] - np.sum(np.abs(axes[:, 2, :]) * extents, axis=1)
                    check((lower - table_z)[:, None], names[side], ["worktable"], side)
                if obstacle_boxes:
                    gaps = oriented_box_gaps(
                        tuple(value[:, None] for value in arms[side]),
                        tuple(value[None, :] for value in panel_array),
                    )
                    for j, obstacle in enumerate(obstacles):
                        for i, link in enumerate(names[side]):
                            if link in obstacle.get("allowed_links", ()):
                                gaps[i, j] = np.inf
                    check(gaps, names[side], list(obstacle_boxes), side)
            gaps = oriented_box_gaps(
                tuple(value[:, None] for value in arms["l"]),
                tuple(value[None, :] for value in arms["r"]),
            )
            check(gaps, names["l"], names["r"], "lr")
        moving = {side: [*self.arm[side], self.grip[side]] for side in "lr"}
        return (phase, "lr", goals, ticks,
                {side: next_q[indices].copy() for side, indices in moving.items()},
                {side: q[indices].copy() for side, indices in moving.items()}), next_q, min_clearance

    def _single_sweep(self, phase, side, q, end, base_q, transforms, body, external, camera_margin,
                      evidence, table_z, claw_panel_clearance):
        arm = self.arm[side]
        delta = end - q
        samples = sweep_sample_count(self.profile, delta, arm, [self.grip[side]])
        obstacles, obstacle_names, allowed = external
        minimum = float("inf")
        for fraction in np.linspace(0., 1., samples + 1):
            sample = q + fraction * delta
            state = self._state_at(side, sample, base_q, transforms)
            check_arm_body_sample(
                self.profile, self.planned_arm_body_boxes(side, sample, base_q, transforms, state=state),
                body, camera_margin, phase=phase, side=side, fraction=fraction, evidence=evidence,
            )
            moving = self._planned_boxes(side, sample, base_q, transforms, state=state,
                                         include_claws=table_z is not None)
            centers, axes, extents = map(np.asarray, zip(*moving.values()))
            extents += preflight_margins(self.profile, side, moving, camera_margin)
            gaps = oriented_box_gaps((centers[:, None], axes[:, None], extents[:, None]), obstacles)
            names = list(moving)
            if table_z is not None and not claw_panel_clearance:
                # Blade contact with the panel is intentional in opening
                # routes. Keep the same opposing-arm check for those routes
                # while checking the entire moving gripper against the table.
                for link, *_ in self.claws[side]:
                    gaps[names.index(self.links[link]), :] = np.inf
            for j, links in enumerate(allowed):
                for link in links:
                    if link in moving:
                        gaps[names.index(link), j] = np.inf
            all_obstacles = obstacle_names
            if table_z is not None:
                lower = centers[:, 2] - np.sum(np.abs(axes[:, 2, :]) * extents, axis=1)
                gaps = np.column_stack((gaps, lower - table_z))
                all_obstacles = [*obstacle_names, "worktable"]
            i, j = np.unravel_index(np.argmin(gaps), gaps.shape)
            gap = float(gaps[i, j])
            if gap <= 0:
                link, obstacle = names[i], all_obstacles[j]
                raise ReachabilityError(
                    f"{link} swept into {obstacle} at {phase}",
                    dict(evidence, reason="swept_collision", phase=phase, side=side, link=link,
                         obstacle=obstacle, clearance_mm=round(gap * 1000, 1), sample_fraction=float(fraction)),
                )
            minimum = min(minimum, gap)
        return minimum

    def preflight_sequence(self, checkpoints, obstacles, *, camera_margin=MARGIN, table_z=None,
                           return_to_start=False, claw_panel_clearance=True):
        """Solve one continuous joint branch and reject any unsafe swept sample."""
        q = self.joint_positions()
        base_q = q.copy()
        base_transforms = self.robot.get_link_transforms()[0].copy()
        body = self.body_boxes(base_transforms)
        planned = []
        diagnostics = []
        min_clearance = float("inf")
        if return_to_start:
            checkpoints = list(checkpoints)
            if not checkpoints or checkpoints[-1][1] != "lr":
                raise ValueError("Returning to start requires a final dual-arm checkpoint")

        for index, (phase, side, goal, ticks) in enumerate(checkpoints):
            if side == "lr":
                obstacles_at_step = list(obstacles(index) if callable(obstacles) else obstacles)
                step, q, gap = self._preflight_bimanual_step(
                    phase, goal, ticks, q, base_q, base_transforms, obstacles_at_step,
                    camera_margin, table_z, diagnostics, index,
                    return_to_start and index == len(checkpoints) - 1, body,
                )
                planned.append(step)
                min_clearance = min(min_clearance, gap)
                continue
            state = self._state_at(side, q, base_q, base_transforms)
            arm = self.arm[side]
            evidence = dict(
                waypoint_index=index, target_m=goal[0].tolist(),
                target_rotation_xyzw=goal[1].as_quat().tolist(),
                measured_left_rad=base_q[self.arm["l"]].tolist(),
                measured_right_rad=base_q[self.arm["r"]].tolist(),
            )
            # A folded F1 shoulder after parking can swing link 4 through
            # the front lid on descent. Start the next alignment on the
            # elbow-out branch and check the full sweep from measured q.
            preference = None
            if (index == 0 and self.profile.name == "f1" and side == "l"
                    and phase == "InnerLeftFlap.align" and abs(q[arm[2]]) > np.deg2rad(135.)):
                preference = np.deg2rad([-20., 10., 20., 110., -30., 0., 50.])
            try:
                solution = self._arm_solution(
                    phase, side, goal, q, base_transforms, preflight=True,
                    state=state, diagnostics=diagnostics, preference=preference,
                )
            except ReachabilityError as exc:
                self.reach_failure = None
                raise ReachabilityError(str(exc), {**(exc.details or {}), **evidence}) from exc
            next_q = q.copy()
            next_q[arm] = solution
            next_q[self.grip[side]] = self.profile.jaw_position(goal[2])
            other = "r" if side == "l" else "l"
            stationary = self._planned_boxes(other, q, base_q, base_transforms)
            obstacles_at_step = list(obstacles(index) if callable(obstacles) else obstacles)
            panel_boxes = {}
            for panel in obstacles_at_step:
                box = panel.get("box")
                if box is None:
                    box = flap_panel_box(panel["hinge"], panel["angle"], panel["inward_sign"], panel["flap_axis"],
                                         half_width=panel.get("half_width"), depth=panel.get("depth"),
                                         yaw=panel.get("yaw", 0.))
                center, axes, half = box
                panel_boxes[panel["name"]] = center, axes, np.asarray(half) + panel.get("padding", 0.)
            obstacles_by_name = {**panel_boxes, **stationary}
            centers, rotations, extents = map(np.asarray, zip(*obstacles_by_name.values()))
            extents[len(panel_boxes):] += preflight_margins(self.profile, other, stationary, camera_margin, stationary=True)
            external = ((centers[None], rotations[None], extents[None]), list(obstacles_by_name),
                        [panel.get("allowed_links", ()) for panel in obstacles_at_step])

            def swept(end):
                return self._single_sweep(phase, side, q, end, base_q, base_transforms, body, external,
                                          camera_margin, dict(
                    evidence, current_arm_joint_positions_rad=q[arm].tolist(),
                    candidate_arm_joint_solution_rad=end[arm].tolist(),
                    left_arm_joint_positions_rad=q[self.arm["l"]].tolist(),
                    right_arm_joint_positions_rad=q[self.arm["r"]].tolist(),
                ), table_z, claw_panel_clearance)

            def solve(preference, quality):
                return self._arm_solution(phase, side, goal, q, base_transforms, preflight=True,
                                          state=state, diagnostics=quality, preference=preference)

            next_q, gap = sweep_with_body_branch(self, side, next_q, base_q, base_transforms,
                                                 diagnostics, solve, swept)
            min_clearance = min(min_clearance, gap)
            planned.append((phase, side, goal, ticks, next_q[arm].copy(), q[arm].copy()))
            q = next_q
        worst_pos, worst_rot, min_margin = (
            max(row[0] for row in diagnostics),
            max(row[1] for row in diagnostics),
            min(row[2] for row in diagnostics),
        )
        return planned, (worst_pos, worst_rot, min_margin, min_clearance)

    def preflight_opening_sequence(self, checkpoints, obstacles, **options):
        """Check the blades against the table during deliberate panel contact."""
        return self.preflight_sequence(
            checkpoints, obstacles, claw_panel_clearance=False, **options
        )

    def execute_planned(self, plan):
        for phase, side, goal, ticks, solution, start in plan:
            desired = self.target.copy()
            if side == "lr":
                indices = [i for arm in "lr" for i in (*self.arm[arm], self.grip[arm])]
                endpoint = np.concatenate([solution[arm] for arm in "lr"])
                origin = np.concatenate([start[arm] for arm in "lr"])
                # The swept arm check starts at measured joints. The first
                # command must also respect the preceding drive targets.
                steps = max(1, math.ceil(ticks / 4), math.ceil(np.max(
                    np.abs(endpoint - origin) / self.max_target_step[indices]
                )))
                for fraction in np.arange(1, steps + 1) / steps:
                    sample = origin + fraction * (endpoint - origin)
                    while np.any(np.abs(sample - self.target[0, indices])
                                 > self.max_target_step[indices] + 1e-7):
                        error = sample - self.target[0, indices]
                        scale = np.max(np.abs(error) / self.max_target_step[indices])
                        desired[0, indices] = self.target[0, indices] + error / scale
                        self.target[:] = desired
                        self.advance(4, phase)
                    desired[0, indices] = sample
                    self.target[:] = desired
                    self.advance(4, phase)
                continue
            arm = self.arm[side]
            desired[0, self.grip[side]] = self.profile.jaw_position(goal[2])
            steps = max(math.ceil(ticks / 4), math.ceil(
                np.max(np.abs(solution - start) / self.max_target_step[arm])
            ))
            for fraction in np.arange(1, steps + 1) / steps:
                desired[0, arm] = start + fraction * (solution - start)
                self.target[:] = desired
                self.advance(4, phase)

    def preflight(self, checkpoints):
        """Check required task poses without writing targets or stepping physics."""
        q = self.joint_positions()
        transforms = self.robot.get_link_transforms()[0].copy()
        for phase, side, goal in checkpoints:
            self._arm_solution(phase, side, goal, q, transforms, preflight=True)

    def move(self, phase, goals, ticks=160):
        q = self.joint_positions()
        transforms = self.robot.get_link_transforms()[0].copy()
        desired = self.target.copy()
        for side, goal in goals.items():
            desired[0, self.arm[side]] = self._arm_solution(phase, side, goal, q, transforms)
            desired[0, self.grip[side]] = self.profile.jaw_position(goal[2])
        # Legacy policies also issue direct Cartesian moves outside a sequence.
        body = self.body_boxes(transforms)
        delta = desired[0] - q
        count = sweep_sample_count(self.profile, delta, self.arm_indices, list(self.grip.values()))
        for fraction in np.linspace(0., 1., count + 1):
            for side, goal in goals.items():
                check_arm_body_sample(
                    self.profile, self.planned_arm_body_boxes(side, q + fraction * delta, q, transforms),
                    body, MARGIN, phase=phase, side=side, fraction=fraction,
                    evidence=dict(target_m=goal[0].tolist(), target_rotation_xyzw=goal[1].as_quat().tolist()),
                )
        self.reach_failure = None
        for _ in range(0, ticks, 4):
            self.target += np.clip(
                desired - self.target,
                -self.max_target_step,
                self.max_target_step,
            )
            self.robot.set_dof_position_targets(self.target, ROWS)
            self.advance(4, phase)
