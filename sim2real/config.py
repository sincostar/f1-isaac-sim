"""Workcell settings shared by commissioning and policy execution."""
from __future__ import annotations

import math
from pathlib import Path
from urllib.parse import urlsplit

import yaml

DEFAULT = Path(__file__).with_name("config.example.yaml")
CAMERAS = {"head": "head", "left_wrist": "left", "right_wrist": "right"}


def origin(url):
    if not isinstance(url, str) or any(c.isspace() for c in url):
        raise ValueError("invalid RPC origin")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or parsed.port == 0
    ):
        raise ValueError("RPC URL must be an HTTP(S) origin without credentials")
    return url.rstrip("/")


def halt_origin(path, override):
    """Emergency stop must not depend on camera or planning configuration."""
    if override is not None:
        return origin(override)
    data = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    return origin(data["base_url"])


def load_config(path=DEFAULT, **overrides):
    cfg = yaml.safe_load(DEFAULT.read_text(encoding="utf8"))
    data = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    if not isinstance(data, dict) or (data.keys() | overrides.keys()) - cfg.keys():
        raise ValueError("expected a workcell mapping with known keys")
    if "base_url" not in data and not overrides.get("base_url"):
        raise ValueError("missing robot base_url")
    cfg.update(data)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg["base_url"] = origin(cfg["base_url"])
    if cfg["camera_base_url"] is not None:
        cfg["camera_base_url"] = origin(cfg["camera_base_url"])
    if cfg["client"] not in ("direct", "official") or cfg["tcp_preset"] not in (
        "factory",
        "gripper_center",
    ):
        raise ValueError("invalid client or TCP preset")
    for key, maximum in {
        "timeout_s": 60,
        "poll_s": 1,
        "task_timeout_s": 900,
        "speed_scale": 0.1,
        "max_step_deg": 10,
        "drift_deg": 0.35,
        "stationary_deg": 0.05,
        "jaw_tolerance_pct": 5,
        "fk_position_mm": 2,
        "fk_rotation_deg": 0.5,
        "max_joint_age_ms": 150,
        "max_image_age_ms": 500,
        "max_rgb_depth_skew_ms": 50,
        "max_camera_skew_ms": 200,
    }.items():
        if type(cfg[key]) not in (int, float) or not 0 < cfg[key] <= maximum:
            raise ValueError(f"{key} must be positive and at most {maximum}")
    pos = cfg["workcell_origin_in_base_m"]
    if pos is None:
        pos = [0] * 3
    if (
        not isinstance(pos, list)
        or len(pos) != 3
        or any(
            type(x) not in (int, float) or not math.isfinite(x)
            for x in [*pos, cfg["table_z_offset_m"]]
        )
    ):
        raise ValueError("invalid workcell transform")
    serials = cfg["camera_serials"]
    if (
        set(serials) != set(CAMERAS)
        or len(set(serials.values())) != 3
        or not all(isinstance(s, str) and s.strip() for s in serials.values())
    ):
        raise ValueError("expected three distinct camera serials")
    return cfg
