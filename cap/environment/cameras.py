"""Synchronized RGB-D observations from the three robot cameras.

The overview camera is a monitor-only stream.  The policy observation contains
only the head, left wrist and right wrist RGB-D tensors.  PhysX state and carton
telemetry are deliberately not included in this object.
"""

import gc
import json
from pathlib import Path

import carb
import numpy as np
import omni.replicator.core as rep
from PIL import Image
from pxr import Gf, UsdGeom

from ..robot.profiles import get_profile


class CameraRecorder:
    def __init__(self, stage, folder: Path, episode: int, profile=None, wrist_drift=None,
                 perception="seg", sensor_profile="none", sensor_seed=0, camera_rig="nominal"):
        self.sensor_model = None
        self.diagnostic_frames = {}
        self._frame_ticks = {}
        self._synchronized_tick = None
        self._sample = 0
        if sensor_profile != "none":
            from .sensor_noise import SensorModel
            self.sensor_model = SensorModel(sensor_profile, sensor_seed, episode)
        self.perception = perception
        self.segmenter = None
        self.camera_origins = {}
        self.estimated_table_z_m = None
        self.table_plane_support = None
        self.profile = profile or get_profile("g2")
        specs = self.profile.camera_specs_for_rig(camera_rig)
        if self.profile.name == "f1":
            rig = stage.GetPrimAtPath(self.profile.robot_root).GetVariantSet("cameraRig")
            if (rig.GetVariantSelection() or "nominal") != camera_rig:
                raise ValueError(f"Camera rig {camera_rig!r} does not match the composed F1 stage")
        self.wrist_drift = wrist_drift or {}
        self.folder = folder / "frames" / str(episode)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.stage = stage
        self.episode = episode
        self.streams = {}
        self.latest = None
        observer = UsdGeom.Camera.Define(stage, self.profile.workcell_root + "/MonitorCamera")
        observer.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(
                Gf.Vec3d(*self.profile.monitor_camera_pose[0]),
                Gf.Vec3d(*self.profile.monitor_camera_pose[1]),
                Gf.Vec3d.ZAxis(),
            )
            .GetInverse()
        )
        observer.CreateFocalLengthAttr(22.0)
        observer.CreateClippingRangeAttr(Gf.Vec2f(0.02, 30))
        cameras = {
            "overview": (str(observer.GetPath()), (768, 432)),
            **specs,
        }
        self.paths = {name: path for name, (path, _) in cameras.items()}
        try:
            for name, (path, size) in cameras.items():
                if not stage.GetPrimAtPath(path).IsA(UsdGeom.Camera):
                    raise RuntimeError(f"Missing RGB camera: {path}")
                product = rep.create.render_product(
                    path, size, name=f"{self.profile.display_name}Monitor_{name}"
                )
                rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
                rgb.attach(product)
                depth = None
                if name != "overview":
                    depth = rep.AnnotatorRegistry.get_annotator(
                        "distance_to_image_plane", device="cpu"
                    )
                    depth.attach(product)
                self.streams[name] = (product, rgb, depth, size)
        except Exception:
            self.close()
            raise

    def _perception_bounds(self, robot):
        # Keep the safety checker’s local bounds immutable. The articulated
        # fingers are intentionally absent there, but visible to RGB-D.
        from pxr import Usd

        cache = UsdGeom.XformCache()
        bounds = {i: (c, e + .005) for i, (c, e) in robot.bounds_local.items()}
        for i, name in enumerate(robot.links):
            if not self.profile.is_valid_flap_contact_link(name):
                continue
            prim = self.stage.GetPrimAtPath(self.profile.robot_root + "/Bodies/" + name)
            # Transform actual vertices. A world-aligned USD bound rotated
            # back to the link frame would erase nearby flap pixels.
            inverse = cache.GetLocalToWorldTransform(prim).GetInverse()
            vertices = []
            for child in Usd.PrimRange(prim):
                if child.IsA(UsdGeom.Mesh):
                    transform = np.asarray(cache.GetLocalToWorldTransform(child) * inverse)
                    points = np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get())
                    vertices.append(points @ transform[:3, :3] + transform[3, :3])
            if not vertices:
                raise RuntimeError(f"No gripper mesh for {name}")
            points = np.concatenate(vertices)
            lo, hi = points.min(axis=0), points.max(axis=0)
            # Reduce padding on the long (distal) axis to keep contact surfaces.
            pad = np.full(3, .005)
            pad[np.argmax(hi-lo)] = .003
            bounds[i] = ((lo+hi)/2, (hi-lo)/2 + pad)
        return bounds

    def calibration(self, name, robot, links):
        """Return scaled intrinsics, Brown distortion and USD camera-to-world (column form)."""
        from scipy.spatial.transform import Rotation

        prim = self.stage.GetPrimAtPath(self.paths[name])
        local = np.asarray(UsdGeom.Camera(prim).GetLocalTransformation()).T.copy()
        if name != "head" and name in self.wrist_drift:
            drift = self.wrist_drift[name]
            # Calibration error about the optical centre in parent axes. RTX stays fixed.
            local[:3, :3] = Rotation.from_euler("xyz", drift[3:], degrees=True).as_matrix() @ local[:3, :3]
            local[:3, 3] += drift[:3]
        tf = links[robot.links.index(prim.GetParent().GetName())]
        parent = np.eye(4)
        parent[:3, :3] = Rotation.from_quat(tf[3:]).as_matrix()
        parent[:3, 3] = tf[:3]

        def attr(key):
            return prim.GetAttribute("omni:lensdistortion:opencvPinhole:" + key).Get()

        width, height = self.streams[name][3]
        w0, h0 = attr("imageSize")
        intr = (attr("fx")*width/w0, attr("fy")*height/h0,
                attr("cx")*width/w0, attr("cy")*height/h0)
        return intr, [attr(k) for k in ("k1", "k2", "p1", "p2", "k3")], parent @ local

    def _mounted_frame(self, name, tick):
        _, rgb, depth, _ = self.streams[name]
        if self.sensor_model is None:
            return rgb.get_data(), depth.get_data()
        if self._frame_ticks.get(name) == tick:
            return self.diagnostic_frames[name][2:]
        # Annotator buffers can be reused by Kit after the next render.
        raw_rgb = np.array(rgb.get_data(), copy=True)
        raw_depth = np.array(depth.get_data(), dtype=np.float32, copy=True)
        if not raw_rgb.size or not raw_depth.size:
            return raw_rgb, raw_depth
        frame = self.sensor_model.apply(name, raw_rgb, raw_depth, tick)
        self.diagnostic_frames[name] = (raw_rgb, raw_depth, *frame)
        self._frame_ticks[name] = tick
        return frame

    def mounted_clouds(self, app, physics, robot, frame_index=None):
        """RGB-D points in the task frame from camera calibration and measured robot FK."""
        from ..robot.flap_vision import cardboard_points
        from ..robot.clearance import world_boxes
        from ..robot.carton_seg import CartonSegmenter

        settings = carb.settings.get_settings()
        key = "/app/player/playSimulations"
        previous = settings.get_as_bool(key)
        settings.set_bool(key, False)
        try:
            physics.update_transformations(True, True, False)
            # Match the annotated image to the measured wrist transform.
            # Ordinary Kit updates can return the previous rendered pose.
            rep.orchestrator.step(rt_subframes=2, delta_time=0.0,
                                  pause_timeline=False, wait_for_render=True)
            if frame_index is None and self.sensor_model is not None:
                self._sample += 1
                frame_index = (1 << 32) + self._sample
            if frame_index != self._synchronized_tick:
                # A monitor capture can cache an earlier RTX result at this
                # tick. Only reuse frames sampled after the render barrier.
                self._frame_ticks.clear()
                self._synchronized_tick = frame_index
            clouds = {}
            links = robot.robot.get_link_transforms()[0]
            if self.perception == "seg":
                if self.segmenter is None:
                    self.segmenter = CartonSegmenter()
                    self.bounds = self._perception_bounds(robot)
                boxes = tuple(world_boxes(links, self.bounds).values())
            for name in ("head", "left", "right"):
                rgb_data, depth_data = self._mounted_frame(name, frame_index)
                if not np.size(rgb_data) or not np.size(depth_data):
                    clouds[name] = np.empty((0, 3))
                    continue
                intr, distortion, tf = self.calibration(name, robot, links)
                self.camera_origins[name] = tf[:3, 3].copy()
                limit = .02 if name == "head" else self.profile.wrist_min_depth_m
                if self.perception == "color":
                    points = cardboard_points(rgb_data, depth_data, intr, distortion, limit)
                    clouds[name] = points @ tf[:3, :3].T + tf[:3, 3]
                    continue
                cloud, mask = self.segmenter.extract(name, rgb_data, depth_data, intr,
                                                     distortion, tf, boxes, limit)
                clouds[name] = cloud
                if name == "head" and self.estimated_table_z_m is None:
                    plane = self.segmenter.plane
                    self.estimated_table_z_m = plane.table_z
                    self.table_plane_support = plane.support
                    rgb = np.asarray(rgb_data)[..., :3]
                    overlay = rgb.copy()
                    overlay[mask] = .52 * rgb[mask] + np.array([0., 106., 83.])
                    Image.fromarray(np.hstack((rgb, overlay))).save(self.folder/"initial-seg.png")
            return clouds
        finally:
            settings.set_bool(key, previous)

    def capture(self, app, physics, state):
        if self.latest and self.latest["step"] == state["step"]:
            return self.latest
        settings = carb.settings.get_settings()
        key = "/app/player/playSimulations"
        prev = settings.get_as_bool(key)
        settings.set_bool(key, False)
        try:
            physics.update_transformations(True, True, False)
            # Drain the render pipeline while physics is frozen at the sampled tick.
            for _ in range(4 if self.latest else 8):
                app.update()
            if self.latest is None:
                # RTX can finish initializing the render products on different frames.
                if self.profile.name == "f1":
                    # Explicitly schedule the first capture for every product
                    # before polling the annotators. Headless Kit updates can
                    # leave a new product without an annotated frame.
                    rep.orchestrator.step(rt_subframes=2, delta_time=0.0,
                                          pause_timeline=False, wait_for_render=True)
                for _ in range(240):
                    if all(
                        np.asarray(sensor.get_data()).size
                        for _, rgb, depth, _ in self.streams.values()
                        for sensor in (rgb, depth) if sensor is not None
                    ):
                        break
                    app.update()
            observation = {}
            for name, (_, reader, depth_reader, (width, height)) in self.streams.items():
                if depth_reader is None:
                    rgb = np.asarray(reader.get_data())
                else:
                    rgb, depth = self._mounted_frame(name, state["step"])
                    rgb = np.asarray(rgb)
                if rgb.shape[:2] != (height, width) or rgb.dtype != np.uint8:
                    raise RuntimeError(
                        f"Invalid RGB frame from {name}: {rgb.shape} {rgb.dtype}"
                    )
                dest = self.folder / f"{state['step']}-{name}.jpg"
                Image.fromarray(rgb[:, :, :3]).save(dest, quality=82)
                if depth_reader is not None:
                    depth = np.asarray(depth, dtype=np.float32)
                    if depth.shape[:2] != (height, width):
                        raise RuntimeError(
                            f"Invalid depth frame from {name}: {depth.shape}"
                        )
                    depth_dest = self.folder / f"{state['step']}-{name}-depth.npy"
                    np.save(depth_dest, depth, allow_pickle=False)
                    observation[name] = {
                        "rgb": str(dest.name),
                        "depth": str(depth_dest.name),
                        "shape": [height, width],
                    }
        finally:
            settings.set_bool(key, prev)
        self.latest = dict(
            episode=self.episode,
            step=state["step"],
            sim_s=state["sim_s"],
            phase=state["phase"],
            angles=state["angles"],
            peaks=state["peaks"],
            qualified=state["qualified"],
            invalid=state["invalid"],
            contacts=state["contacts"],
            rebound=state.get("rebound", {}),
            robot_collisions=state.get("robot_collisions", []),
            safety_ok=state.get("safety_ok", True),
            robot_min_distance_m=state.get("robot_min_distance_m"),
            locked_joint_max_error_deg=state.get("locked_joint_max_error_deg"),
            locked_joint_names=state.get("locked_joint_names", []),
            observation=observation,
        )
        # Readers see the index entry only after all four immutable images exist.
        with (self.folder / "index.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.latest) + "\n")
        return self.latest

    def close(self, app=None):
        had_streams = bool(self.streams)
        for product, reader, depth, _ in self.streams.values():
            reader.detach(product)
            if depth is not None:
                depth.detach(product)
            product.destroy()
        self.streams.clear()
        self.diagnostic_frames.clear()
        self._frame_ticks.clear()
        if had_streams and app is not None and self.profile.name == "f1":
            # Let Kit process the queued render product destruction before
            # the next workcell allocates its RGB-D targets.
            del product, reader, depth
            self.latest = None
            gc.collect()
            settings = carb.settings.get_settings()
            key = "/app/player/playSimulations"
            previous = settings.get_as_bool(key)
            settings.set_bool(key, False)
            try:
                for _ in range(4):
                    app.update()
            finally:
                settings.set_bool(key, previous)
