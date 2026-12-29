"""Calibrated RGB-D carton extraction. No simulator imports or object poses."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .flap_vision import TABLE_Z

H, W = 160, 256
MODEL = Path(__file__).with_name("models") / "carton_seg.onnx"


@lru_cache(maxsize=12)
def rays(shape, intr, distortion):
    """Undistort pixel centres once per camera. USD cameras look along -Z."""
    v, u = np.indices(shape, dtype=np.float64)
    fx, fy, cx, cy = intr
    xd, yd = (u + .5 - cx)/fx, (v + .5 - cy)/fy
    x, y = xd, yd
    if any(distortion):
        k1, k2, p1, p2, k3 = distortion
        for _ in range(5):
            r2 = x*x + y*y
            radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
            x, y = ((xd - 2*p1*x*y - p2*(r2 + 2*x*x))/radial,
                    (yd - p1*(r2 + 2*y*y) - 2*p2*x*y)/radial)
    return np.stack((x, -y, -np.ones_like(x)), axis=-1).astype(np.float32)


def unproject(depth, intr, distortion, cam_to_world, min_depth):
    z = np.asarray(depth, dtype=np.float32).squeeze()
    z = np.where(np.isfinite(z) & (z > min_depth) & (z < 2.), z, 0.)
    directions = rays(z.shape, tuple(intr), tuple(distortion))
    tf = np.asarray(cam_to_world, dtype=np.float32)
    xyz = (directions * z[..., None]) @ tf[:3, :3].T + tf[:3, 3]
    xyz[z == 0] = 0
    return xyz, z


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray
    d: float
    support: int

    @property
    def table_z(self):
        return float(-self.d / self.normal[2])

    def height(self, xyz):
        return xyz @ self.normal.astype(np.float32) + np.float32(self.d)


def fit_table(xyz):
    """Seeded 3-point RANSAC and orthogonal least squares on full-resolution inliers."""
    x, y, z = np.moveaxis(xyz, -1, 0)
    pts = xyz[(z >= .45) & (z <= .90) & (x >= 0) & (x <= 1.3) & (y >= -.1) & (y <= .9)]
    fallback = Plane(np.array([0., 0., 1.]), -TABLE_Z, 0)
    if len(pts) < 300:
        return fallback
    rng = np.random.default_rng(42)
    a, b, c = pts[rng.integers(len(pts), size=(3, 384))].astype(float)
    n = np.cross(b-a, c-a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
    n[n[:, 2] < 0] *= -1
    ok = n[:, 2] > .985
    if not ok.any():
        return fallback
    n = n[ok]
    d = -(n*a[ok]).sum(axis=1)
    # Include gravity-aligned hypotheses when a narrow strip is all that remains.
    n = np.vstack((n, np.tile([0., 0., 1.], (24,1))))
    d = np.r_[d, -a[:24,2]]
    sample = pts[rng.integers(len(pts), size=4096)]
    # Truncated Cauchy weighting avoids tilting toward an exposed carton
    # floor only a few millimetres above the table.
    residual = np.einsum("ij,kj->ik", sample, n) + d
    scores = ((abs(residual) <= .005) / (1. + (residual/.001)**2)).sum(axis=0)
    # Resolve close parallel surfaces by spatial support. A carton floor
    # can occupy more pixels than the visible table near the image edges.
    # Prefer broad, high precision consensus when depth noise permits it.
    best, precise = _table_consensus(sample, abs(residual), scores)
    n, d = n[best], d[best]
    weights = None if precise else _spatial_weights(pts, .06, 35)
    for _ in range(3):
        dist = abs(np.einsum("ij,j->i", pts, n) + d)
        support = dist <= .005
        if support.sum() < 300:
            return fallback
        cutoff = np.clip(3*np.median(dist[support]), .0005, .005)
        keep = dist <= cutoff
        inliers = pts[keep].astype(float)
        if len(inliers) < max(300, .12*len(pts)) or min(np.ptp(inliers[:, :2], axis=0)) < .18:
            return fallback
        if precise:
            center = inliers.mean(axis=0)
            delta = inliers - center
            covariance = delta.T @ delta
        else:
            w = weights[keep] / (1 + (dist[keep] / .0025)**2)
            center = np.average(inliers, axis=0, weights=w)
            delta = inliers - center
            covariance = (delta.T * w) @ delta
        n = np.linalg.eigh(covariance)[1][:, 0]
        if n[2] < 0:
            n *= -1
        if n[2] <= .985:
            return fallback
        d = float(-n @ center)
    return Plane(n, d, len(inliers))


def _spatial_weights(points, resolution, min_count):
    cells = np.floor(points[:, :2] / resolution).astype(int)
    cells -= cells.min(axis=0)
    cell_ids = cells[:, 0] * (cells[:, 1].max()+1) + cells[:, 1]
    return 1. / np.maximum(np.bincount(cell_ids)[cell_ids], min_count)


def _table_consensus(sample, residual, scores):
    ranked = np.argsort(-scores)
    peak = scores[ranked[0]]
    for i in ranked[scores[ranked] >= .15*peak]:
        patch = sample[residual[:, i] < .0005, :2]
        if len(patch) >= 60 and len(patch) > .85*scores[i] and len(patch) > .80*(residual[:, i] < .005).sum():
            lo, hi = np.percentile(patch, (2, 98), axis=0)
            if max(hi-lo) > .45:
                return i, True

    # Cap the influence of a dense patch so the visible table can outrank
    # a carton floor with similarly noisy returns and a smaller footprint.
    weights = _spatial_weights(sample, .06, 6)
    best, best_score = ranked[0], -np.inf
    for i in ranked[scores[ranked] >= .40*peak]:
        dist = residual[:, i]
        score = ((dist < .006) * weights / (1 + (dist/.002)**2)).sum()
        if score > best_score:
            best, best_score = i, score
    return best, False


def sample_grid(shape):
    return np.ix_(((np.arange(H)+.5)*shape[0]/H).astype(int),
                  ((np.arange(W)+.5)*shape[1]/W).astype(int))


def _tangent(before, center, after, zb, zc, za):
    central = (zb > 0) & (za > 0) & (abs(za-zb) <= .06)
    forward = ~central & (za > 0) & (abs(za-zc) <= .04)
    backward = ~(central | forward) & (zb > 0) & (abs(zc-zb) <= .04)
    tangent = after - before
    np.subtract(after, center, out=tangent, where=forward[..., None])
    np.subtract(center, before, out=tangent, where=backward[..., None])
    return tangent, central | forward | backward


def features(rgb, xyz, z, height):
    grid = sample_grid(z.shape)
    points = xyz[grid]
    depth = z[grid]
    valid = depth > 0
    center = points[1:-1, 1:-1]
    zc = depth[1:-1, 1:-1]
    tx, horizontal = _tangent(points[1:-1, :-2], center, points[1:-1, 2:],
                              depth[1:-1, :-2], zc, depth[1:-1, 2:])
    ty, vertical = _tangent(points[:-2, 1:-1], center, points[2:, 1:-1],
                            depth[:-2, 1:-1], zc, depth[2:, 1:-1])
    ax, ay, az = np.moveaxis(tx, -1, 0)
    bx, by, bz = np.moveaxis(ty, -1, 0)
    nx, ny, nz = ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx
    norm = np.sqrt(nx*nx + ny*ny + nz*nz)
    normals_valid = valid[1:-1, 1:-1] & horizontal & vertical
    out = np.empty((6, H, W), np.float32)
    out[:3] = np.moveaxis(rgb[grid][..., :3], -1, 0)/np.float32(255)
    out[3] = depth*.5
    out[4] = np.where(valid, np.clip(height[grid]*2, -.5, 1.5), 0)
    out[5] = 0
    out[5, 1:-1, 1:-1] = np.where(normals_valid, abs(nz)/np.maximum(norm, 1e-12), 0)
    return out


def robot_self_filter(points, boxes):
    """Return membership in measured robot OBBs, with a cheap world AABB broad phase."""
    inside = np.zeros(len(points), bool)
    for center, rotation, half in boxes:
        radius = abs(rotation) @ half
        lo, hi = center - radius, center + radius
        x, y, z = points.T
        idx = np.flatnonzero((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
                             & (z >= lo[2]) & (z <= hi[2]))
        if len(idx):
            local = (points[idx] - center) @ rotation
            inside[idx[np.all(abs(local) <= half, axis=1)]] = True
    return inside


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), sess_options=opts, providers=["CPUExecutionProvider"])


def _refine_head(mask, rgb, height):
    """Check small head-mask components and recessed packing at native resolution."""
    import cv2

    # A carton occupies a connected footprint. Reject isolated low returns
    # near the table while keeping thin disconnected raised panels.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2:
        return
    main = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    x, y, w, h, area = stats[main]
    if area < 300:
        return
    high = np.bincount(labels[mask & (height > .04)], minlength=n)
    small = (stats[:, cv2.CC_STAT_AREA] < area*.04) & (high < area*.002)
    mask[small[labels] & (height < .04)] = False
    region = np.s_[y:y+h, x:x+w]
    local = mask[region]
    above = height[region]
    # Look for the paired red film and neutral foam inside a raised rim.
    # A red sticker on a vertical face lacks the recessed, horizontal patch.
    red, green, blue = np.moveaxis(rgb[region][..., :3].astype(np.int16), -1, 0)
    film = (red-green > 28) & (blue-green > -15) & (red > 1.45*green)
    foam = (green > 60) & (abs(blue-green) < 10) & (abs(red-green) < 23)
    if np.count_nonzero(film & local) < .002*area:
        return
    radius = max(1, int(.012*w))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    patch = cv2.morphologyEx(((film | foam) & local).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, ids, bounds, _ = cv2.connectedComponentsWithStats(patch)
    for i in range(1, count):
        u, v, width, length, size = bounds[i]
        if not (.008*area < size < .30*area and 0 < u and u+width < w):
            continue
        part = (ids == i) & local
        if min(np.count_nonzero(part & film), np.count_nonzero(part & foam)) < .12*size:
            continue
        lo, hi = np.percentile(above[part], (20, 80))
        raised = (above > hi+.02) & local
        top = raised[:v, u:u+width]
        bottom = raised[v+length:, u:u+width]
        if lo < .06 or hi-lo > .045 or min(top.sum(), bottom.sum()) < width:
            continue
        local[(cv2.dilate(part.astype(np.uint8), kernel) > 0) & (above <= hi+.025)] = False


class CartonSegmenter:
    """One plane per episode, one shared CPU session for the process."""
    def __init__(self):
        self.plane = None
        self.detail = None

    def extract(self, name, rgb, depth, intr, distortion, cam_to_world, boxes, min_depth):
        import cv2
        from scipy.special import expit
        from .flap_vision import LocalizationError

        xyz, z = unproject(depth, intr, distortion, cam_to_world, min_depth)
        initial = self.plane is None
        if initial:
            if name != "head":
                raise LocalizationError("Missing initial head depth")
            self.plane = fit_table(xyz)
        height = self.plane.height(xyz)
        x = features(np.asarray(rgb), xyz, z, height)
        logits = session().run(None, {"rgbd": x[None]})[0][0,0]
        prob = cv2.resize(expit(logits), z.shape[::-1], interpolation=cv2.INTER_LINEAR)
        # A small lid may be only a few network pixels wide beside the
        # blade. Re-evaluate the observed footprint at native resolution,
        # retaining full-frame context for flaps that swing out of the crop.
        if name == "head" and self.detail is not None:
            roi = self.detail
            detail = features(rgb[roi], xyz[roi], z[roi], height[roi])
            fine = session().run(None, {"rgbd": detail[None]})[0][0,0]
            prob[roi] = np.maximum(prob[roi], expit(fine))
        mask = ((prob >= .5) & (z > 0) & (height > .005)
                & (xyz[..., 0] >= .15) & (xyz[..., 0] <= 1.25)
                & (xyz[..., 1] >= -.15) & (xyz[..., 1] <= .85))
        mask[mask] = ~robot_self_filter(xyz[mask], boxes)
        if name == "head":
            _refine_head(mask, np.asarray(rgb), height)
        cloud = xyz[mask].astype(float)
        if initial and len(cloud) >= 300 and z.shape[0] >= H and z.shape[1] >= W:
            lo, hi = np.percentile(cloud[:, :2], (1, 99), axis=0)
            if max(hi-lo) < .30:
                v, u = np.where(mask)
                y0 = int(np.clip(np.median(v) - H//2, 0, z.shape[0]-H))
                x0 = int(np.clip(np.median(u) - W//2, 0, z.shape[1]-W))
                self.detail = np.s_[y0:y0+H, x0:x0+W]
        return cloud, mask
