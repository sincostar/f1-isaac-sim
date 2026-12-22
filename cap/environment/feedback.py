"""Carton information required by the trajectory policy in its task frame."""
from typing import Optional, Protocol

import numpy as np

FLAPS = ("OuterFrontFlap", "OuterBackFlap", "InnerLeftFlap", "InnerRightFlap")


class CartonGeometry(Protocol):
    @property
    def rebound(self) -> bool:
        """Whether the selected carton uses the segmented rebound model."""
        ...

    def hinge_position(self, flap: str) -> np.ndarray:
        """Hinge origin, xyz metres in the same frame as RobotActions.pose."""
        ...


class CartonFeedback(CartonGeometry, Protocol):
    def is_qualified(self, flap: str) -> bool:
        """Latched evidence that the flap met the opening and contact criteria."""
        ...

    def is_holding(self, flap: str) -> bool:
        """Whether the released flap currently maintains its open position."""
        ...


class VisualCartonFeedback(CartonGeometry, Protocol):
    dimensions: tuple[float, float, float]
    inner_depth: float

    def panel_dimensions(self, flap: str) -> tuple[float, float]:
        """Calibrated panel half span and hinge-to-edge depth, in metres."""
        ...

    def angle(self, flap: str) -> Optional[float]:
        """Current flap angle in degrees from the mounted RGB-D estimator."""
        ...

    def shallow_inner_angle(self, flap: str) -> Optional[float]:
        """Estimate a near-horizontal inner leaf from its observed top face."""
        ...
