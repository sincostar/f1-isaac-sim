"""Independent serializers for the actual binary frame formats."""
from __future__ import annotations

import hashlib
import json
import struct

import cv2
import numpy as np

from sim2real.config import CAMERAS

H, W = 160, 256
K = dict(fx=210.0, fy=210.0, cx=127.5, cy=79.5)
IDENTITY = np.eye(4).tolist()


def calibration(model, cfg, center=(0.65, 0.4)):
    frames = model.fk(model.q, camera=True)
    cameras = {}
    for name, short in CAMERAS.items():
        parent = "Head_link" if name == "head" else short[0].upper() + "_arm_camera_Link"
        optical = np.diag([1.0, -1.0, -1.0, 1.0])
        optical[:3, 3] = [*center, 1.722]
        mount = np.linalg.inv(frames[parent]) @ optical
        serial = cfg["camera_serials"][name]
        planes = {
            k: dict(
                width=W,
                height=H,
                intrinsics=K,
                optical_frame=name + "_" + k,
                image_type="rectified",
                distortion=dict(model="none", coefficients=[]),
            )
            for k in ("color", "depth")
        }
        cameras[name] = dict(
            camera_name=name,
            quality="VALID",
            calibration_id="cal-" + name,
            color_calibration_id="c",
            depth_calibration_id="d",
            source="fixture",
            serial=serial,
            actual_serial=serial,
            mount_frame=parent,
            T_color_from_depth=IDENTITY,
            T_mount_from_color=mount.tolist(),
            **planes,
        )
    return dict(api_version="1.0", service_instance_id="ipc", cameras=cameras)


def packet(magic, meta, payloads):
    raw = json.dumps(meta, allow_nan=False).encode()
    return magic + struct.pack(">I", len(raw)) + raw + b"".join(payloads)


def buffers():
    rgb = np.full((H, W, 3), (30, 100, 180), np.uint8)
    jpeg = cv2.imencode(".jpg", rgb)[1].tobytes()
    # Metric rays hitting a table and the two sloping lids of a tall carton.
    v, u = np.indices((H, W))
    x, y = (u - K["cx"]) / 210, (v - K["cy"]) / 210
    z = (1 - 0.3135 - 0.15 * 0.10) / (1 - 0.10 * abs(y))
    depth = np.where((abs(x * z) < 0.2) & (abs(y * z) < 0.152), z, 1.0).astype("<f4")
    depth[0, 0] = np.nan
    return dict(
        color=("jpeg", jpeg),
        depth=("32FC1_LE", depth.tobytes()),
        valid_mask=("uint8", np.isfinite(depth).astype("u1").tobytes()),
    )


def images():
    frames, payloads = [], []
    for name in CAMERAS:
        for kind, (encoding, raw) in buffers().items():
            if kind == "valid_mask":
                continue
            frames.append(
                dict(
                    camera=name,
                    stream=kind,
                    quality="VALID",
                    width=W,
                    height=H,
                    stamp_ns=1,
                    encoding=encoding,
                    byte_length=len(raw),
                    depth_unit="m" if kind == "depth" else None,
                )
            )
            payloads.append(raw)
    return packet(b"F1I1", dict(api_version="1.0", frames=frames), payloads)


def snapshot(cal, stamp, edit=None):
    records, payloads, cameras = [], [], {}
    for name, c in cal["cameras"].items():
        rule = dict(
            source_encoding="16UC1",
            rule_status="CONFIRMED",
            rule_id="fixture",
            scale_to_m=0.001,
            source="driver",
            invalid_raw_values=[0],
        )
        info = dict(
            camera=name,
            stamp_ns=stamp,
            source_encoding="16UC1",
            rule=rule,
            rule_status="CONFIRMED",
            status="VALID",
            width=W,
            height=H,
            step=2 * W,
            optical_frame=name + "_depth",
            is_bigendian=False,
            pixel_counts=dict(
                valid=H * W - 1, total=H * W, zero=1, negative=0, nonfinite=0, uninterpreted=0
            ),
        )
        cam = cameras[name] = dict(
            pair_quality="VALID",
            rgb_depth_skew_ms=0,
            calibration=c,
            calibration_id=c["calibration_id"],
            depth_info=info,
        )
        for kind, (encoding, raw) in buffers().items():
            ref = name + ":" + kind
            records.append(
                dict(
                    buffer_id=ref,
                    camera=name,
                    kind=kind,
                    encoding=encoding,
                    width=W,
                    height=H,
                    byte_length=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
            payloads.append(raw)
            if kind == "valid_mask":
                cam[kind] = ref
            else:
                cam[kind] = dict(
                    frame_id=ref + "frame",
                    quality="VALID",
                    buffer=ref,
                    width=W,
                    height=H,
                    encoding=encoding,
                    stamp_ns=stamp,
                    clock_domain="ros",
                    timestamp_basis="capture",
                    optical_frame=name + "_" + kind,
                    received_age_ms=2,
                    first_observed_age_ms=1,
                )
    sync = dict(
        mode="best_effort",
        quality="VALID",
        reference_stream="depth",
        camera_span_ms=0,
        requested_cameras=list(cameras),
        available_cameras=list(cameras),
        applied_limits=dict(max_rgb_depth_skew_ms=10, max_camera_skew_ms=50),
    )
    meta = dict(
        api_version="1.0",
        buffers=records,
        cameras=cameras,
        snapshot_id=f"s{stamp}",
        service_instance_id=cal["service_instance_id"],
        synchronization=sync,
        created_at="2026-12-30T12:00:00Z",
        expires_at="2026-12-30T12:00:03Z",
        ttl_s=3,
        cache_capacity_bytes=33554432,
    )
    if edit:
        edit(meta, payloads)
    return packet(b"F1S1", meta, payloads)


def point_cloud(camera, stride):
    loc = dict(
        camera=camera,
        quality="VALID",
        stamp_ns=42,
        matrix=IDENTITY,
        calibration_id="c",
        transform_source="capture_tf",
        clock_domain="ros",
        timestamp_basis="capture",
        optical_frame="depth",
        base_frame="base_link",
    )
    return dict(
        api_version="1.0",
        service_instance_id="ipc",
        camera=camera,
        frame_id="base_link",
        unit="m",
        localization=loc,
        snapshot_id="s",
        depth_frame_id="d",
        depth_timestamp_ns="42",
        width=W,
        height=H,
        stride=stride,
        xyz_m=[[0, 0, 1]],
        depth_uv=[[0, 0]],
    )
