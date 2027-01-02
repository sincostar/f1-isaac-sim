"""Portable, blocking robot interface for the unboxing policy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Protocol, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

Goal = Tuple[np.ndarray, Rotation, float]


class ReachabilityError(RuntimeError):
    """An arm target could not be verified with the fixed trunk and joint limits."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details


class RobotActions(Protocol):
    def pose(self, side: str) -> Tuple[np.ndarray, Rotation]:
        """Measured fingertip xyz in metres and tool rotation in the task frame."""
        ...

    def move(self, phase: str, goals: Mapping[str, Goal], ticks: int) -> None:
        """Command l/r tips, tool rotations and profile jaw units (G2 degrees, F1 metres). Keep other targets."""
        ...

    def wait(self, ticks: int, phase: str = "") -> None:
        """Hold current commands while advancing feedback, in 1/120 second units."""
        ...


class CheckedRobotActions(RobotActions, Protocol):
    def parameters(self) -> "RobotParameters": ...

    def preflight(self, checkpoints: Iterable[Tuple[str, str, Goal]]) -> None:
        """Check fixed-trunk arm goals without issuing commands."""
        ...

    def preflight_sequence(self, checkpoints, obstacles, **options):
        """Check (phase, side, goal, ticks) or (phase, "lr", goals_by_side, ticks).

        A dual-arm checkpoint moves both arms over the same time interval.
        Optional table_z sets the world-Z clearance floor.
        With return_to_start, the last dual goal must request the measured
        starting tip poses and will use the original arm configuration.
        """
        ...

    def execute_planned(self, plan) -> None:
        """Execute the joint targets returned by preflight_sequence in order."""
        ...


@dataclass(frozen=True)
class RobotParameters:
    joint_names: Tuple[str, ...]
    joint_limits_rad: np.ndarray  # (N, 2) in joint order, prismatic axes in metres
    movable_joint_names: Tuple[str, ...]
    wrist_to_tip_m: Tuple[float, float, float]
    wrist_to_tip_by_side_m: Mapping[str, Tuple[float, float, float]] | None = None
    gripper_unit: str = "revolute_deg"


class RobotReadback(Protocol):
    def parameters(self) -> RobotParameters:
        """Model and calibration used by the actuator backend."""
        ...

    def joint_positions(self) -> np.ndarray:
        """Measured radians (prismatic axes in metres), in parameters().joint_names order."""
        ...
