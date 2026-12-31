"""Pinhole RGB-D geometry for native metre depth and optical camera frames."""
from __future__ import annotations

import cv2
import numpy as np

R_OPTICAL_TO_USD = np.diag([1.0, -1.0, -1.0, 1.0])


def rigid(t):
    t = np.asarray(t, float)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(t[:3, :3]) < 0.999999
    ):
        raise ValueError("invalid rigid transform")
    return t


def camera_matrix(info):
    k = np.array(info["k"], dtype=float).reshape(3, 3)
    d = np.asarray(info["d"], dtype=float)
    if info["distortion_model"] not in ("plumb_bob", "rational_polynomial"):
        raise ValueError("当前仅支持 pinhole/plumb_bob/rational_polynomial，不支持鱼眼模型")
    if (
        len(d) not in (4, 5, 8, 12, 14)
        or not np.isfinite(d).all()
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
    ):
        raise ValueError("CameraInfo 内参无效")
    if info["distortion_model"] == "plumb_bob" and len(d) == 8:
        if np.max(np.abs(d[5:])) > 1e-12:
            raise ValueError("plumb_bob 的额外畸变项非零，需先核实模型")
        d = d[:5]
    return k, d


def align_depth(depth_m, depth_info, color_info, color_T_depth):
    """Project depth optical XYZ into distorted RGB pixels, with nearest-Z buffer."""
    kd, dd = camera_matrix(depth_info)
    kc, dc = camera_matrix(color_info)
    v, u = np.nonzero(np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 8))
    if not len(u):
        return np.zeros((color_info["height"], color_info["width"]), np.float32)
    z = depth_m[v, u]
    rays = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), kd, dd).reshape(
        -1, 2
    )
    xyz = np.c_[rays, np.ones(len(z))] * z[:, None]
    T = np.asarray(color_T_depth)
    xyz = xyz @ T[:3, :3].T + T[:3, 3]
    xyz = xyz[xyz[:, 2] > 0.05]
    w, h = color_info["width"], color_info["height"]
    out = np.full((h, w), np.inf, np.float32)
    if len(xyz):
        uv = np.rint(
            cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), kc, dc)[0].reshape(-1, 2)
        ).astype(int)
        good = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        np.minimum.at(out, (uv[good, 1], uv[good, 0]), xyz[good, 2])
    out[~np.isfinite(out)] = 0
    return out


def intrinsics(info):
    k, d = camera_matrix(info)
    if len(d) > 5 and np.any(d[5:]):
        raise ValueError("color distortion not representable by Brown5")
    # rays() adds 0.5 to integer pixel indices. Match OpenCV pixel centers.
    return (
        (k[0, 0], k[1, 1], k[0, 2] + 0.5, k[1, 2] + 0.5),
        tuple(np.pad(d[:5], (0, max(0, 5 - len(d))))),
    )
