"""Passive carton hinge response shared by the stage behavior and the CaP runner."""

import random

import numpy as np


class CartonHinges:
    def __init__(self, prim, view, seed):
        self.view = view
        self.names = list(view.shared_metatype.dof_names)
        joints = [prim.GetChild("Hinges").GetChild(name) for name in self.names]

        def values(attr):
            return np.array([j.GetAttribute("carton:" + attr).Get() for j in joints])

        self.rest = values("restDeg")
        self.fast, self.slow = values("fastDegPerSec"), values("slowDegPerSec")
        self.low, self.high = values("fastBelowDeg"), values("slowBelowDeg")
        self.hold_angle = prim.GetAttribute("carton:holdDeg").Get()
        self.probability = prim.GetAttribute("carton:holdProbability").Get()
        self.rng = [random.Random(f"{seed}/{name}") for name in self.names]
        self.above = np.zeros(len(joints), dtype=bool)
        self.hold = self.above.copy()
        self.modes = {}
        self.rows = np.array([0], dtype=np.int32)
        self.view.set_dof_stiffnesses(np.zeros((1, len(joints)), np.float32), self.rows)
        self.view.set_dof_dampings(
            np.full(
                (1, len(joints)),
                prim.GetAttribute("carton:velocityDamping").Get(),
                np.float32,
            ),
            self.rows,
        )

    def step(self):
        angles = np.rad2deg(self.view.get_dof_positions()[0])
        above = angles > self.high
        for i in np.flatnonzero(above & ~self.above):
            self.hold[i] = self.rng[i].random() < self.probability
        self.hold &= above
        self.above = above
        fast = angles < self.low
        speed = np.where(fast, self.fast, self.slow)
        targets = np.where(self.hold, self.hold_angle, self.rest)
        velocities = np.clip(5.0 * (targets - angles), -speed, speed)
        self.view.set_dof_velocity_targets(
            np.deg2rad(velocities)[None, :].astype(np.float32), self.rows
        )
        # Counter the panel's weight so free motion follows the specified hinge rates.
        # Contacts and the authored torque limits still act through the PhysX solver.
        gravity = self.view.get_gravity_compensation_forces()[:, -len(self.names) :]
        self.view.set_dof_actuation_forces(np.ascontiguousarray(gravity), self.rows)
        modes = np.where(self.hold, "hold", np.where(fast, "fast", "slow"))
        modes = np.where(
            (~self.hold) & (np.abs(angles - self.rest) < 0.5), "rest", modes
        )
        self.modes = dict(zip(self.names, modes.tolist()))
