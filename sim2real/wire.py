"""Bounded /api/v1 packet decoding. Returned RGB is RGB8, depth is metres."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import struct
from dataclasses import dataclass

from .config import CAMERAS

MAX_METADATA = 256 * 1024
MAX_PAYLOAD = 32 * 1024 * 1024
MAX_PACKET = 8 + MAX_METADATA + MAX_PAYLOAD
IMAGE_MEDIA = "application/vnd.f1.images.v1"
SNAPSHOT_MEDIA = "application/vnd.f1.snapshot.v1"
ENCODINGS = {"color": "jpeg", "depth": "32FC1_LE", "valid_mask": "uint8"}
QUALITIES = {"VALID", "MISSING", "INVALID", "STALE", "UNKNOWN", "UNSUPPORTED"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "expected finite number")
    return value


def _object(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), "duplicate JSON key")
    return obj


def decode_json(raw):
    def finite(token):
        return number(float(token))

    data = json.loads(
        raw.decode("utf8"), object_pairs_hook=_object, parse_float=finite, parse_constant=finite
    )
    require(
        isinstance(data, dict) and re.fullmatch(r"1\.[0-9]+", data.get("api_version", "")),
        "unsupported or absent API version",
    )
    return data


@dataclass(frozen=True)
class Packet:
    manifest: dict
    arrays: dict  # (RPC camera, color/depth/valid_mask) -> ndarray


def _array(buf, kind, raw):
    import numpy as np

    w, h = buf["width"], buf["height"]
    require(
        type(w) is int
        and type(h) is int
        and w > 0
        and h > 0
        and w * h <= 2_000_000
        and buf["encoding"] == ENCODINGS[kind],
        "invalid geometry or encoding",
    )
    if kind == "color":
        from PIL import Image

        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as img:
            require(img.size == (w, h), "JPEG size mismatch")
            return np.asarray(img.convert("RGB"))
    return np.frombuffer(raw, "<f4" if kind == "depth" else "u1").reshape(h, w)


def _diagnostics(name, stream, info, mask):
    count = int(mask.sum())
    rule = info["rule"]
    require(
        info["status"] == "VALID"
        and info["rule_status"] == rule["rule_status"] == "CONFIRMED"
        and number(rule["scale_to_m"]) > 0
        and rule["invalid_raw_values"] is not None
        and rule["rule_id"]
        and rule["source"]
        and rule["source_encoding"] == info["source_encoding"]
        and rule.get("expected_topic") in (None, info.get("topic"))
        and count > 0
        and info["pixel_counts"]["valid"] == count
        and info["pixel_counts"]["total"] == mask.size
        and info["camera"] == name
        and all(
            info.get(k) == stream.get(k) for k in ("stamp_ns", "optical_frame", "width", "height")
        ),
        "inconsistent depth diagnostics",
    )
    if info.get("valid_ratio") is not None:
        require(abs(info["valid_ratio"] - count / mask.size) <= 1e-12, "invalid depth ratio")


def _references(meta, arrays):
    import numpy as np

    cameras = meta["cameras"]
    requested = meta["synchronization"]["requested_cameras"]
    require(
        meta["snapshot_id"]
        and meta["service_instance_id"]
        and cameras
        and set(cameras) == set(requested) <= set(CAMERAS)
        and len(requested) == len(cameras),
        "snapshot identity or camera set mismatch",
    )
    buffers = {b["buffer_id"]: b for b in meta["buffers"]}
    require(len(buffers) == len(arrays), "duplicate buffer id")
    used = set()
    for name, cam in cameras.items():
        cal = cam.get("calibration")
        if cal is not None:
            require(
                cal["camera_name"] == name and cal["calibration_id"] == cam["calibration_id"],
                "calibration mismatch",
            )
        for kind in ("color", "depth"):
            stream = cam.get(kind)
            if stream is None:
                require(kind == "depth", "missing color stream")
                continue
            require(stream["quality"] in QUALITIES, "invalid quality")
            if stream["quality"] != "VALID":
                require(stream.get("buffer") is None, "failed stream has payload")
                continue
            ref = stream["buffer"]
            b = buffers[ref]
            require(
                stream["frame_id"]
                and b["camera"] == name
                and b["kind"] == kind
                and all(stream[k] == b[k] for k in ("width", "height", "encoding")),
                "invalid stream reference",
            )
            used.add(ref)
        depth = cam.get("depth") or {}
        mask_id = cam.get("valid_mask")
        require(
            (depth.get("quality") == "VALID") == (mask_id is not None), "mask missing or orphaned"
        )
        if mask_id is not None:
            buf = buffers[mask_id]
            require(buf["camera"] == name and buf["kind"] == "valid_mask", "wrong mask reference")
            used.add(mask_id)
            z, flags = arrays[name, "depth"], arrays[name, "valid_mask"]
            valid = np.isfinite(z) & (z > 0)
            require(
                np.array_equal(valid, flags) and (valid | np.isnan(z)).all(),
                "noncanonical depth mask",
            )
            _diagnostics(name, depth, cam["depth_info"], valid)
    require(used == set(buffers), "unreferenced buffer")


def _decode(data, magic):
    import numpy as np

    require(8 <= len(data) <= MAX_PACKET and data[:4] == magic, "invalid packet header")
    (size,) = struct.unpack(">I", data[4:8])
    offset = size + 8
    require(
        size <= MAX_METADATA and 0 <= len(data) - offset <= MAX_PAYLOAD, "invalid packet length"
    )
    meta = decode_json(data[8:offset])
    snapshot = magic == b"F1S1"
    entries = meta["buffers" if snapshot else "frames"]
    require(len(entries) <= (9 if snapshot else 6), "too many frames")
    arrays, seen = {}, set()
    for b in entries:
        name = b["camera"]
        kind = b["kind" if snapshot else "stream"]
        key = name, kind
        require(
            name in CAMERAS and key not in seen and kind in ENCODINGS, "invalid or duplicate frame"
        )
        seen.add(key)
        length = b["byte_length"]
        require(type(length) is int and 0 <= length <= len(data) - offset, "invalid buffer length")
        raw = data[offset : offset + length]
        offset += length
        if snapshot:
            require(
                b["buffer_id"] and hashlib.sha256(raw).hexdigest() == b["sha256"], "bad buffer hash"
            )
        else:
            require(kind != "valid_mask" and b["quality"] in QUALITIES, "invalid image stream")
            if b["quality"] != "VALID":
                require(not length, "failed stream has payload")
                continue
            if kind == "depth":
                require(b["depth_unit"] == "m", "expected depth in metres")
        arrays[key] = _array(b, kind, raw)
        if not snapshot and kind == "depth":
            z = arrays[key]
            mask = np.isfinite(z) & (z > 0)
            if b.get("depth_info") is not None:
                _diagnostics(name, b, b["depth_info"], mask)
            arrays[name, "valid_mask"] = mask
    require(offset == len(data), "trailing payload")
    if snapshot:
        _references(meta, arrays)
    return Packet(meta, arrays)


def decode_images(data):
    return _decode(data, b"F1I1")


def decode_snapshot(data):
    return _decode(data, b"F1S1")
