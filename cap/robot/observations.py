"""Policy observation contract for the G2 camera-only interface.

This module deliberately exposes only the three mounted RGB-D streams.  Joint
angles, carton hinges, contact reports, and safety telemetry stay in the
evaluation side of the runner and are never placed in ``PolicyObservation``.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


CAMERAS = ("head", "left", "right")


@dataclass(frozen=True)
class PolicyObservation:
    rgb: dict[str, np.ndarray]
    depth: dict[str, np.ndarray]

    def __post_init__(self):
        if tuple(self.rgb) != CAMERAS or tuple(self.depth) != CAMERAS:
            raise ValueError("policy observations must contain head, left and right RGB-D")
        for name in CAMERAS:
            image, distance = self.rgb[name], self.depth[name]
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"invalid RGB tensor for {name}")
            if distance.dtype not in (np.float32, np.float64) or distance.shape != image.shape[:2]:
                raise ValueError(f"invalid depth tensor for {name}")


def load_policy_observation(folder: Path, frame: dict) -> PolicyObservation:
    """Load one immutable recorded RGB-D sample for policy replay or audit."""
    rgb, depth = {}, {}
    metadata = frame.get("observation", {})
    for name in CAMERAS:
        entry = metadata.get(name)
        if not entry:
            raise ValueError(f"frame has no RGB-D metadata for {name}")
        from PIL import Image

        rgb[name] = np.asarray(Image.open(folder / entry["rgb"]).convert("RGB"))
        depth[name] = np.load(folder / entry["depth"], allow_pickle=False)
    return PolicyObservation(rgb=rgb, depth=depth)
