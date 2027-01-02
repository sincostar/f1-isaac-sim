"""Stationary three-camera capture and live carton refresh."""
from __future__ import annotations

import time

import numpy as np

from .config import CAMERAS
from .robot import Robot
from .wire import number, require
from cap.robot.carton_seg import CartonSegmenter
from cap.robot.clearance import world_boxes
from cap.robot.flap_vision import VisualCarton
from .projection import R_OPTICAL_TO_USD, align_depth, intrinsics, rigid


def camera_info(geometry, stream):
    require(
        all(geometry[k] == stream[k] for k in ("optical_frame", "width", "height")),
        "image / calibration frame mismatch",
    )
    intr = geometry["intrinsics"]
    fx, fy, cx, cy = (number(intr[k]) for k in ("fx", "fy", "cx", "cy"))
    distortion = geometry["distortion"]
    model, d = distortion["model"], distortion["coefficients"]
    require(
        fx > 0
        and fy > 0
        and geometry["image_type"] in ("rectified", "raw")
        and (geometry["image_type"] == "raw" or model == "none")
        and len(d) == {"none": 0, "plumb_bob": 5, "rational_polynomial": 8}[model],
        "invalid camera geometry",
    )
    if model == "none":
        model, d = "plumb_bob", [0.0] * 5
    return dict(
        width=geometry["width"],
        height=geometry["height"],
        k=[fx, 0, cx, 0, fy, cy, 0, 0, 1],
        d=d,
        distortion_model=model,
    )


class Cameras:
    def __init__(self, robot: Robot):
        self.robot, self.cfg, self.client = robot, robot.cfg, robot.client
        self.origins, self.stamps = {}, {}
        self.seg = CartonSegmenter()
        self.cal = self.client.calibrations()
        require(self.cal["service_instance_id"], "missing camera instance")
        if self.client.base_url == self.client.camera_base_url:
            require(
                self.cal["service_instance_id"] == robot.feedback.identity[0],
                "combined camera service identity changed",
            )
        for name, short in CAMERAS.items():
            c = self.cal["cameras"][name]
            require(
                c["quality"] == "VALID"
                and c["camera_name"] == name
                and c["calibration_id"]
                and c["actual_serial"] == c["serial"] == self.cfg["camera_serials"][name]
                and c["color"]["optical_frame"] != c["depth"]["optical_frame"],
                f"bad calibration or serial {name}",
            )
            parents = (
                ("Head_link",)
                if name == "head"
                else (short[0].upper() + "_arm_camera_Link", robot.feedback.flange[short[0]])
            )
            require(c["mount_frame"].replace("-", "_") in parents, f"wrong camera mount {name}")
            rigid(c["T_color_from_depth"])
            rigid(c["T_mount_from_color"])

    def _stationary_capture(self):
        # Each VisualCarton observation, including probe_angle and refresh_pose,
        # starts a new barrier. Never reuse clouds from before a wait or motion.
        robot = self.robot
        before = robot.joint_positions()
        stamps = robot.feedback.stamps.copy()
        start = time.perf_counter()
        time.sleep(0.15)
        middle = robot.joint_positions()
        robot.feedback.drift(middle, before, stationary=True)
        options = {k: self.cfg[k] for k in ("max_rgb_depth_skew_ms", "max_camera_skew_ms")}
        elapsed_ms = (time.perf_counter() - start) * 1000
        packet = self.client.snapshot(**options)
        after = robot.joint_positions()
        jitter = robot.feedback.drift(after, before, stationary=True)
        robot.feedback.drift(after, middle, stationary=True)
        require(
            all(
                robot.feedback.stamps[p, "joints"] > stamps[p, "joints"]
                for p in robot.feedback.axes
            ),
            "no new joint feedback during capture",
        )
        meta = packet.manifest
        sync = meta["synchronization"]
        require(
            meta["service_instance_id"] == self.cal["service_instance_id"]
            and meta["snapshot_id"] != getattr(self, "last_snapshot_id", None)
            and set(meta["cameras"]) == set(CAMERAS)
            and sync["quality"] == "VALID"
            and set(sync["available_cameras"]) == set(CAMERAS),
            "snapshot identity or sync failed",
        )
        new, clocks, times = {}, set(), []
        for name, cam in meta["cameras"].items():
            require(
                cam["pair_quality"] == "VALID" and cam["calibration"] == self.cal["cameras"][name],
                f"invalid RGB-D pair or calibration changed: {name}",
            )
            for kind in ("color", "depth"):
                stream = cam[kind]
                stamp = stream["stamp_ns"]
                ages = [
                    number(stream[k])
                    for k in ("received_age_ms", "first_observed_age_ms")
                    if stream.get(k) is not None
                ]
                require(
                    stream["quality"] == "VALID"
                    and type(stamp) is int
                    and stamp > self.stamps.get((name, kind), 0)
                    and stream["clock_domain"]
                    and stream["timestamp_basis"] in ("capture", "publish")
                    and ages
                    and min(ages) >= 0
                    and max(ages) < min(elapsed_ms, self.cfg["max_image_age_ms"]),
                    f"stale or unavailable {name} {kind}",
                )
                new[name, kind] = stamp
                clocks.add(stream["clock_domain"])
            times.append(new[name, "depth"])
            require(
                abs(new[name, "color"] - times[-1]) <= options["max_rgb_depth_skew_ms"] * 1e6,
                "RGB-D skew",
            )
        require(
            len(clocks) == 1 and max(times) - min(times) <= options["max_camera_skew_ms"] * 1e6,
            "cross-camera skew",
        )
        self.stamps = new
        self.last_snapshot_id = meta["snapshot_id"]
        robot.emit(
            dict(
                event="capture",
                snapshot_id=meta["snapshot_id"],
                stationary_deg=jitter,
                depth_stamps=times,
                camera_instance=meta["service_instance_id"],
            )
        )
        return packet, middle

    def capture(self):
        packet, q = self._stationary_capture()
        frames = self.robot.fk(q, camera=True)
        boxes = tuple(
            world_boxes(self.robot.transforms(q, collision=True), self.robot.perception_bounds).values()
        )
        clouds = {}
        for name, short in CAMERAS.items():
            self.robot.pulse()
            cal = self.cal["cameras"][name]
            cam = packet.manifest["cameras"][name]
            ci, di = (camera_info(cal[k], cam[k]) for k in ("color", "depth"))
            data = packet.arrays
            z = np.where(data[name, "valid_mask"], data[name, "depth"], 0.0)
            aligned = align_depth(z, di, ci, cal["T_color_from_depth"])
            require(np.count_nonzero(aligned) >= 300, f"insufficient depth {name}")
            parent = cal["mount_frame"].replace("-", "_")
            transform = frames[parent] @ cal["T_mount_from_color"] @ R_OPTICAL_TO_USD
            self.origins[short] = transform[:3, 3].copy()
            clouds[short], _ = self.seg.extract(
                short,
                data[name, "color"],
                aligned,
                *intrinsics(ci),
                transform,
                boxes,
                0.02 if short == "head" else 0.07,
            )
            plane = self.seg.plane
            require(
                plane.support >= 300 and 0.45 <= plane.table_z <= 0.90, "table plane check failed"
            )
        self.robot.emit(
            dict(
                event="geometry",
                table_z=plane.table_z,
                support=int(plane.support),
                points={k: len(v) for k, v in clouds.items()},
            )
        )
        return clouds

    def localize(self):
        self.seg = CartonSegmenter()
        clouds = self.capture()
        visual = VisualCarton(
            self.capture,
            True,
            initial=clouds,
            table_z=self.seg.plane.table_z,
            camera_origins=self.origins,
            guard_partial_wrist_calibration=True,
        )
        self.robot.emit(
            dict(
                event="localized",
                dimensions=visual.dimensions,
                center=visual.center,
                yaw=visual.yaw,
                consistency=visual.consistency,
            )
        )
        return visual
