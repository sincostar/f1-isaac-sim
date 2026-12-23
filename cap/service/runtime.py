"""All USD, PhysX and rendering calls stay on the application's main thread."""
import math
import json
from queue import Empty
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from cap.environment.runtime import Workcell, DT
from cap.environment.cameras import CameraRecorder
from cap.robot.profiles import get_profile
from robot_demo.server.backends import Frame
from robot_demo.server.depth_view import colorize_depth
from robot_demo.server.endpoint import load_model
from robot_smoke.joint_control_core import PARTS


def transform(value):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(value[3:]).as_matrix()
    result[:3, 3] = value[:3]
    return result


class SimulationRuntime:
    def __init__(self, app, bridge, settings, directory, *, gui=False,
                 carton="f5_rebound", carton_physics="fixed", empty_workspace=False):
        self.app, self.bridge, self.settings = app, bridge, settings
        self.model = load_model(settings)
        self.empty_workspace = empty_workspace
        self.env = Workcell(app, lambda _: None, 85., profile=get_profile("f1"))
        self.env.gui = gui
        from .model import align_arm_mounts
        def setup(stage):
            self.mount_alignment = align_arm_mounts(stage, self.model, self.env.profile)
            if empty_workspace:
                from pxr import UsdGeom, UsdPhysics, Usd
                for relative in ("/Workcell/Box", "/Workcell/Worktable"):
                    prim = stage.GetPrimAtPath(self.env.profile.workcell_root+relative)
                    UsdGeom.Imageable(prim).MakeInvisible()
                    for child in Usd.PrimRange(prim):
                        if child.HasAPI(UsdPhysics.CollisionAPI):
                            UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Set(False)
        self.env.reset(carton=carton, carton_seed="7/1", carton_physics=carton_physics, stage_setup=setup)
        self.robot = self.env.robot
        # The policy backend clamps body/head positions every physics step.
        # Manual API control instead sends measured, limited drive trajectories
        # to all 22 joints. The wheel/base constraints remain in the USD scene.
        self.robot.locked_idx = np.array([], dtype=int)
        self.robot.locked_positions = np.empty((1, 0))
        # Unlike the opening policy, this service cannot teleport the held body
        # joints back to their initial pose. Use implicit position drives for
        # stationary partitions and for measured, continuous manual motion.
        stiffness = self.robot.robot.get_dof_stiffnesses().copy()
        damping = self.robot.robot.get_dof_dampings().copy()
        stiffness[:] = np.maximum(stiffness, 50000.)
        damping[:] = np.maximum(damping, 1000.)
        self.robot.robot.set_dof_stiffnesses(stiffness, np.array([0], dtype=np.int32))
        self.robot.robot.set_dof_dampings(damping, np.array([0], dtype=np.int32))
        self.robot.target[0] = self.robot.joint_positions()
        self.env.gui = False  # rendering below also updates the visible viewport
        self.mapping = {}
        self.signs = {}
        self.velocity = {}
        self.limits = {}
        for key, part in PARTS.items():
            group = self.model.groups[part.model_key]
            usd_names = [name.replace("-", "_") for name in group["joints"]]
            self.mapping[key] = [self.robot.names.index(name) for name in usd_names]
            signs = np.array([self.model.joint_signs.get(name, 1) for name in group["joints"]])
            self.signs[key] = signs
            limits = self.robot.limits[self.mapping[key]] * signs[:, None]
            self.limits[key] = np.sort(np.degrees(limits), axis=1)
            joints = {j.get("name"): j for j in self.model.joints.values()}
            self.velocity[key] = np.array([float(joints[n].find("limit").get("velocity")) for n in group["joints"]])
        self.motion = None
        self.frame_sequence = 0
        self.recorder = CameraRecorder(self.env.ctx.get_stage(), directory, 0, profile=self.robot.profile)
        self.publish()
        self.render()
        from robot_demo.server.arm_reset import link_transform
        _, links, base_inv, positions = self.publish()
        checks = {}
        for name in self.robot.links:
            source = name.replace("AR10_10_08", "AR10-10_08").replace("_W4C1C15", "-W4C1C15")
            try:
                expected = link_transform(self.model, positions, source)
            except (ValueError, KeyError):
                continue
            actual = base_inv @ transform(links[self.robot.links.index(name)])
            checks[name] = dict(expected=expected.tolist(), actual=actual.tolist(),
                               difference_in_expected=(np.linalg.inv(expected) @ actual).tolist())
        (directory/"kinematics.json").write_text(json.dumps(checks, indent=2))

    def publish(self):
        q = self.robot.joint_positions()
        links = self.robot.robot.get_link_transforms()[0].copy()
        base = transform(links[self.robot.links.index("base_link")])
        base_inv = np.linalg.inv(base)
        parts, positions = {}, {}
        for key, part in PARTS.items():
            degrees = np.degrees(q[self.mapping[key]] * self.signs[key])
            bounds = self.limits[key]
            names = [f"{part.prefix}_{i+1}" for i in range(len(degrees))]
            parts[key] = dict(label=part.label, names=names, dof=len(degrees),
                degrees=degrees.tolist(), lower_deg=bounds[:, 0].tolist(), upper_deg=bounds[:, 1].tolist(),
                velocity_deg_s=np.degrees(self.velocity[key]).tolist(),
                out_of_limits=[i+1 for i, (value, (lo, hi)) in enumerate(zip(degrees, bounds)) if not lo <= value <= hi])
            positions.update(zip(names, np.radians(degrees).tolist()))
        flanges = {}
        for side in ("l", "r"):
            wrist = transform(links[self.robot.wrist[side]])
            flange = np.eye(4)
            flange[:3, 3] = (0, 0, .1105)
            flanges[side] = (base_inv @ wrist @ flange).tolist()
        grippers = {}
        for side in ("l", "r"):
            index = self.robot.grip[side]
            lo, hi = self.robot.limits[index]
            grippers[side] = dict(opening=float(np.clip((q[index]-lo)/(hi-lo)*100, 0, 100)),
                                  joint_position_m=float(q[index]), initialized=True)
        with self.bridge.lock:
            self.bridge.state = dict(ready=True, received=time.monotonic(), parts=parts,
                grippers=grippers, moving=self.motion is not None,
                diagnostics="Isaac Sim：PhysX 实测反馈；虚拟上电仅控制指令权限，关节保持模拟制动",
                simulation=dict(step=self.env.tick, sim_s=self.env.tick*DT, source="physx",
                    workspace="empty" if self.empty_workspace else "unboxing",
                    carton_body_contacts=self.env.recent_carton_body_contacts(),
                    flange_in_base=flanges, base_in_world=base.tolist(),
                    mount_alignment=self.mount_alignment,
                    power_semantics="command_gate_with_position_hold"))
        return q, links, base_inv, positions

    def render(self):
        import omni.replicator.core as rep

        self.env.physx.update_transformations(True, True, False)
        rep.orchestrator.step(rt_subframes=2, delta_time=0., pause_timeline=False, wait_for_render=True)
        q, links, base_inv, positions = self.publish()
        at, stamp = time.monotonic(), time.time()
        self.frame_sequence += 1
        images = {}
        head = None
        for name, (_, rgb_reader, depth_reader, size) in self.recorder.streams.items():
            rgb = np.asarray(rgb_reader.get_data())
            if rgb.shape[:2] != size[::-1]:
                raise RuntimeError(f"相机 {name} 无有效图像：{rgb.shape}")
            bgr = np.ascontiguousarray(rgb[..., :3][..., ::-1])
            ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise RuntimeError("JPEG 编码失败")
            key = {"left": "wrist_b", "right": "wrist_a"}.get(name, name)
            images[key] = Frame(data.tobytes(), at, self.frame_sequence)
            if name == "head":
                depth = np.asarray(depth_reader.get_data(), dtype=np.float32).copy().squeeze()
                depth[~np.isfinite(depth) | (depth <= 0) | (depth >= 8)] = 0
                intr, distortion, usd_to_world = self.recorder.calibration(name, self.robot, links)
                fx, fy, cx, cy = intr
                info = dict(width=size[0], height=size[1], distortion_model="plumb_bob",
                    k=[fx, 0., cx-.5, 0., fy, cy-.5, 0., 0., 1.], d=list(distortion))
                # USD: +Y up, -Z forward. ROS optical: +Y down, +Z forward.
                optical_to_usd = np.diag([1., -1., -1., 1.])
                head = dict(bgr=bgr.copy(), depth=depth, info=info, positions=positions,
                    B_T_C=base_inv @ usd_to_world @ optical_to_usd,
                    received=at, stamp=stamp, step=self.env.tick)
                visual, _ = colorize_depth(depth, "3")
                ok, encoded = cv2.imencode(".jpg", visual)
                if ok:
                    images["head_depth"] = Frame(encoded.tobytes(), at, self.frame_sequence)
        with self.bridge.lock:
            self.bridge.images.update(images)
            self.bridge.head = head

    def hold(self, error="运动已停止"):
        self.robot.target[0] = self.robot.joint_positions()
        if self.motion is not None:
            future = self.motion["command"].future
            self.motion = None
            self.publish()
            if not future.done():
                future.set_exception(RuntimeError(error))

    def commands(self):
        if self.bridge.halt.is_set():
            self.hold()
            self.bridge.halt.clear()
        for _ in range(8):
            try:
                command = self.bridge.commands.get_nowait()
            except Empty:
                return
            if command.future.cancelled():
                continue
            try:
                if command.kind == "hold":
                    self.hold()
                    self.publish()
                    command.future.set_result({"held": True})
                    continue
                if self.motion is not None:
                    raise RuntimeError("仿真已有运动，不排队")
                command.payload["guard"]()
                q = self.robot.joint_positions()
                if command.kind == "move":
                    key = command.payload["part"]
                    indices = self.mapping[key]
                    target = np.radians(command.payload["targets"]) * self.signs[key]
                    if target.shape != (len(indices),) or not np.isfinite(target).all():
                        raise ValueError("目标轴数或数值异常")
                    duration = max(.15, 1.5*float(np.max(np.abs(target-q[indices])/self.velocity[key]))/command.payload["speed"])
                    tolerance = math.radians(.05)
                elif command.kind == "gripper":
                    indices = [self.robot.grip[command.payload["side"]]]
                    lo, hi = self.robot.limits[indices[0]]
                    target = np.array([lo+(hi-lo)*command.payload["opening"]/100])
                    duration = max(.2, float(np.max(np.abs(target-q[indices])))/.025)
                    tolerance = .0001
                else:
                    raise ValueError("未知仿真命令")
                limits = self.robot.limits[indices]
                if np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
                    raise ValueError("目标超出仿真关节限位")
                self.motion = dict(command=command, indices=indices, start=q[indices].copy(),
                    target=target, start_tick=self.env.tick, ticks=max(1, math.ceil(duration/DT)),
                    tolerance=tolerance, settled=0)
            except Exception as exc:
                if not command.future.done():
                    command.future.set_exception(exc)

    def advance_motion(self):
        motion = self.motion
        if motion is None:
            return
        try:
            motion["command"].payload["guard"]()
            if motion["command"].future.cancelled():
                raise RuntimeError("运动请求已取消")
            elapsed = self.env.tick-motion["start_tick"]
            fraction = min(1., elapsed/motion["ticks"])
            # Smooth position/velocity at both endpoints.
            blend = fraction*fraction*(3-2*fraction)
            self.robot.target[0, motion["indices"]] = motion["start"]+blend*(motion["target"]-motion["start"])
            q = self.robot.joint_positions()[motion["indices"]]
            error = float(np.max(np.abs(q-motion["target"])))
            motion["settled"] = motion["settled"]+1 if fraction >= 1 and error < motion["tolerance"] else 0
            if elapsed > motion["ticks"]+1200:
                raise RuntimeError(f"仿真关节未到位，最大误差 {error:g}")
            if motion["settled"] >= 6:
                command = motion["command"]
                self.motion = None
                self.publish()
                state = self.bridge.snapshot()
                if command.kind == "gripper":
                    side = command.payload["side"]
                    result = dict(side=side, opening=state["grippers"][side]["opening"], initialized=True, simulated=True)
                else:
                    key = command.payload["part"]
                    result = dict(target_deg=command.payload["targets"], actual_deg=state["parts"][key]["degrees"], simulated=True)
                command.future.set_result(result)
        except Exception as exc:
            self.hold(str(exc))

    def step(self):
        self.commands()
        self.advance_motion()
        self.env.step(1, "api.control")
        if self.env.tick % 6 == 0:
            self.publish()

    def close(self):
        self.hold("服务关闭")
        self.recorder.close(self.app)
        self.env.close()
