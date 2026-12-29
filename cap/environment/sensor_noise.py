"""Seeded post-render RGB-D model. Depth is optical Z in metres, zero means invalid."""
from functools import lru_cache
import json
from pathlib import Path
import random

import numpy as np

SENSOR_PROFILES = ("none", "calibrated_real", "severe_glare", "domain_random")
_CAMERAS = {"head": "head", "left": "wrist_b", "right": "wrist_a"}


@lru_cache(maxsize=1)
def _calibration():
    file = Path(__file__).with_name("sensor_calibration_real.json")
    return json.loads(file.read_text(encoding="utf8"))["cameras"]


def _parameters(name, profile, seed, episode):
    c = _calibration()[_CAMERAS[name]]
    edge = c["edge"]
    # P10 largely excludes the grippers. Limit projection of occluded margins
    # onto a different FOV. Disparity coefficient is measured in raw px*m.
    border = edge["border_left_right_p10_50_90_px"][0][0]
    width = c["depth_wh"][0]
    rng = random.Random(f"{seed}/{episode}/{name}/sensor")
    severe = profile == "severe_glare"
    dr = profile == "domain_random"
    scale = rng.uniform(.55, 1.9) if dr else 1.6 if severe else 1.
    glare = rng.uniform(.4, 2.8) if dr else 2.6 if severe else 1.
    shift = rng.uniform(0, 2) if dr else rng.uniform(1.5, 2) if severe else rng.uniform(.5, 1.5)
    exposure = rng.uniform(.78, 1.18) if dr else rng.uniform(.965, 1.035)
    tint = rng.uniform(-.075, .075) if dr else rng.uniform(-.018, .018)
    return dict(min_depth_m=c["min_depth_m"], border_fraction=min(.05, border/width),
                disparity_fraction_m=edge["effective_disparity_px_m"]/width,
                shadow_scale=rng.uniform(.45, 1.5) if dr else 1.,
                sigma0_mm=c["sigma0_mm"], k_mm_per_m2=c["k_mm_per_m2"], noise_scale=scale,
                # The single frame doesn't establish causality for highlights.
                # Use a mild susceptibility prior, distinct from observed ROI rates.
                glare_probability=.065*glare, dark_probability=.13*glare,
                flying_probability=min(.35, .03 + .10*edge["mixed_fraction"])*(2 if severe else 1),
                registration_px=shift * rng.choice((-1, 1)), exposure=exposure,
                wb=[1+tint, 1., 1-tint], blur_sigma=rng.uniform(.3, .88) if dr else .49,
                read_sigma=c["rgb"]["hf_sigma_dn"])


def _edges(z, valid, rng, params):
    """Project horizontal jumps onto the farther side and mix sparse edge samples."""
    import cv2
    h, w = z.shape
    # Use valid near surfaces as occluders even below the reporting threshold.
    for axis in (1, 0):
        a = z if axis else z.T
        if a.shape[1] < 2:
            continue
        jump = cv2.absdiff(z[:, 1:], z[:, :-1]) if axis else cv2.absdiff(z[1:], z[:-1])
        idx = cv2.findNonZero(cv2.compare(jump, .045, cv2.CMP_GT))
        if idx is None:
            continue
        x, y = idx[:, 0].T if axis else idx[:, 0].T[::-1]
        l, r = a[y, x], a[y, x+1]
        keep = (l > 0) & (r > 0)
        y, x, l, r = y[keep], x[keep], l[keep], r[keep]
        if axis:
            disparity = np.abs(1/l - 1/r) * (w * params["disparity_fraction_m"])
            # Left reference stereo: wider shadow to the left of the foreground.
            widths = np.clip(np.ceil(disparity * np.where(l > r, 1., .36)
                                     * params["shadow_scale"]), 1, max(1, w//18)).astype(np.int32)
            start = np.where(l > r, x+1-widths, x+1)
            end = np.where(l > r, x+1, x+1+widths)
            # Interval sums handle overlapping shadows without repeated dilations.
            delta = np.zeros((h, w+1), np.int16)
            np.add.at(delta, (y, start.clip(0, w)), 1)
            np.add.at(delta, (y, end.clip(0, w)), -1)
            np.cumsum(delta, axis=1, out=delta)
            valid[delta[:, :-1] > 0] = False
        mix = rng.random(len(x)) < params["flying_probability"]
        i = x[mix] + (l[mix] > r[mix])
        j = y[mix]
        a[j, i] += rng.uniform(.04, .48, len(i)) * np.abs(l[mix] - r[mix])


@lru_cache(maxsize=32)
def _thresholds(glare, dark):
    from scipy.special import ndtri
    levels = np.arange(256)
    # Minimum channel rises on bright low-chroma highlights. For dark pixels
    # require all three channels to be dim. Compare in Gaussian field space.
    return (ndtri(glare*(np.maximum(0, levels-174)/81)**2).astype(np.float32),
            ndtri(dark*(np.maximum(0, 48-levels)/48)**2).astype(np.float32))


def _holes(channels, rng, params):
    import cv2
    red, green, blue = channels[:3]
    lo = cv2.min(red, cv2.min(green, blue))
    hi = cv2.max(red, cv2.max(green, blue))
    glare, dark = _thresholds(params["glare_probability"], params["dark_probability"])
    threshold = cv2.max(cv2.LUT(lo, glare), cv2.LUT(hi, dark))
    h, w = lo.shape
    field = rng.standard_normal((h//3+1, w//3+1), dtype=np.float32)
    field = cv2.GaussianBlur(field, (5, 5), .9)
    field = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
    return field < threshold * .31


def _photo(channels, rng, params):
    import cv2
    h, w = channels[0].shape
    shift = np.float32([[1, 0, params["registration_px"]], [0, 1, 0]])
    read = rng.standard_normal((h, w), dtype=np.float32)
    out = []
    for c, gain in zip(channels, params["wb"]):
        soft = cv2.GaussianBlur(c, (3, 3), params["blur_sigma"])
        shifted = cv2.warpAffine(soft, shift, (w, h), borderMode=cv2.BORDER_REPLICATE)
        out.append(cv2.addWeighted(shifted, gain*params["exposure"], read,
                                   params["read_sigma"], 0., dtype=cv2.CV_8U))
    return cv2.merge(out + list(channels[3:]))


class SensorModel:
    def __init__(self, profile="none", seed=0, episode=0):
        if profile not in SENSOR_PROFILES:
            raise ValueError(f"Unknown sensor profile {profile}")
        self.profile, self.seed, self.episode = profile, seed, episode
        self.parameters = {} if profile == "none" else {
            name: _parameters(name, profile, seed, episode) for name in _CAMERAS
        }

    def apply(self, name, rgb, depth, frame_index=0):
        """Return RGB(A) and Z with input shapes. A repeated tick replays the same draw."""
        if self.profile == "none" or name == "overview":
            return rgb, depth
        import cv2
        p = self.parameters[name]
        rng = np.random.default_rng([self.seed % (1 << 64), self.episode,
                                     tuple(_CAMERAS).index(name), frame_index])
        z = np.array(depth, dtype=np.float32, copy=True).reshape(rgb.shape[:2])
        z[~np.isfinite(z) | (z < 0) | (z >= 65.535)] = 0
        valid = z >= p["min_depth_m"]
        valid[:, :round(z.shape[1]*p["border_fraction"])] = False
        _edges(z, valid, rng, p)
        channels = cv2.split(rgb)
        valid &= ~_holes(channels, rng, p)
        # Bilinear upsampling of half-size white noise gives ~.625 RMS.
        white = rng.standard_normal(z.shape, dtype=np.float32)
        correlated = rng.standard_normal((max(1, z.shape[0]//2), max(1, z.shape[1]//2)), dtype=np.float32)
        noise = cv2.addWeighted(white, .8, cv2.resize(correlated, z.shape[::-1]), .6/.625, 0)
        sigma = cv2.magnitude(z*z*p["k_mm_per_m2"], np.full_like(z, p["sigma0_mm"]))
        cv2.addWeighted(z, 1000., cv2.multiply(noise, sigma), p["noise_scale"], 0., dst=z)
        np.rint(z, out=z)
        z /= 1000
        z[~valid | (z < p["min_depth_m"]) | (z >= 65.535)] = 0
        return _photo(channels, rng, p), z.reshape(depth.shape)

