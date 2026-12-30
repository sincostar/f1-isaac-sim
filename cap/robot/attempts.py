"""Blocking exploration actions using measured wrist poses and RGB-D flap estimates."""
import numpy as np
from .flap_vision import FLAPS, panel_axes
from .interface import ReachabilityError


class Attempts:
    def __init__(self, robot, carton, emit):
        self.robot, self.carton, self.emit = robot, carton, emit
        self.support = {}
        self.stable_angles = {}
        self.manipulated = set()

    def record(self, flap, side, action, result, **evidence):
        if (side in ("l", "r") and action in ("attempt", "opening", "sweep_feedback", "recatch", "press")
                and self.robot.parameters().gripper_unit == "prismatic_m"):
            from .policy_f1 import blade_offset
            pose = getattr(self.robot, "world_pose", self.robot.pose)
            point, wrist = pose(side)
            params = self.robot.parameters()
            jaw_joint = params.joint_names.index(side.upper() + "_D_Claw_Joint")
            jaw = max(0., self.robot.joint_positions()[jaw_joint])
            evidence["blade_centers_world_m"] = {
                blade: (point + wrist.apply(blade_offset(side, blade, jaw))).tolist()
                for blade in ("U", "D")
            }
        self.emit(dict(flap=flap, side=side, action=action, result=result, **evidence))
        return result

    def follows(self, flap, side, before, *, observe=None):
        after = (observe or self.carton.angle)(flap)
        # A moving closed edge can shift several degrees in the depth fit.
        # Require both motion and a visibly lifted panel at the probe endpoint.
        reference = before[1] if isinstance(before, tuple) else before
        ok = reference is not None and after is not None and after - reference >= 12 and after >= 25
        self.record(flap, side, "attempt", "following" if ok else "unconfirmed",
                    before_deg=before, after_deg=after)
        return ok

    def released(self, flap, side, go, reopen=None):
        # If the first release fails, the same hand returns under the flap.
        # A fresh release is meaningful only after vision confirms a lift back
        # above the carton's hold threshold. Bound retries on springy panels.
        for cycle in range(6):
            if cycle:
                lifted = self.carton.angle(flap)
                if lifted is not None and lifted < 85:
                    self.support.pop(side, None)
                    return "not_open"
                # The supporting gripper can hide the panel plane. The next
                # withdrawal gives a fresh, unobstructed measurement; only
                # the three clear samples can qualify it as stable.
                self.record(flap, side, "retest", "lifted" if lifted is not None and lifted > 140
                            else "reobserve", angle_deg=lifted)
            result = self.release_once(flap, side, go, reopen)
            if result in ("stable", "not_open"):
                break
        return result

    def release_once(self, flap, side, go, reopen, *, early_return=False,
                     early_return_limit=139.):
        opened = self.carton.angle(flap)
        self.record(flap, side, "opening", "visible" if opened is not None else "unknown",
                    angle_deg=opened)
        saved, _ = self.robot.pose(side)
        # Withdraw upward with the current wrist orientation and verify actual
        # hand separation before interpreting a stationary panel as self-supporting.
        go(flap + ".release", {side: saved + [0,0,.105]}, 100)
        self.robot.wait(60, flap + ".settle")
        first = self.carton.angle(flap)
        if first is not None and not self.hands_clear(flap, first):
            # Move farther along the panel normal away from its upper surface.
            normal = panel_normal(flap, first, getattr(self.carton, "yaw", 0.))
            tip, _ = self.robot.pose(side)
            go(flap + ".clear", {side: tip + .070*normal}, 64)
        angles = []
        clear = True
        returning = False
        for i in range(3):
            if i:
                self.robot.wait(60, flap + ".observe")
            angle = self.carton.angle(flap)
            angles.append(angle)
            # For a single excursion, reobserve at the same physics tick.
            if i and angle is not None and angles[i-1] is not None and abs(angle-angles[i-1]) > 4:
                repeat = [self.carton.angle(flap) for _ in range(2)]
                valid = [a for a in [angle, *repeat] if a is not None]
                if len(valid) >= 2:
                    angles[i] = float(np.median(valid))
            filtered = angles[-1]
            clear = clear and filtered is not None and self.hands_clear(flap, filtered)
            if (early_return and i == 1 and clear and angles[0] is not None
                    and filtered is not None and filtered <= min(early_return_limit, angles[0]-4.5)):
                # A clear hand and two falling measurements justify an early
                # recatch. Stable classification still requires three views.
                returning = True
                break
            if (early_return and reopen and i == 1 and clear and angles[0] is not None
                    and filtered is not None and 78. <= filtered <= 138.
                    and abs(filtered-angles[0]) <= 3.):
                # The blade can leave the panel parked below the hold latch.
                # Two consistent views are enough to try a recatch here.
                returning = True
                break
        # A late drop can be either a bad frame or the start of rebound.
        # Let the panel move for another sample before declaring it stable.
        if (all(a is not None for a in angles) and min(angles[:2]) > 140.
                and abs(angles[1] - angles[0]) <= 3.
                and angles[2] < angles[1] - 4.):
            self.robot.wait(60, flap + ".observe")
            last = self.carton.angle(flap)
            angles.append(last)
            clear = clear and last is not None and self.hands_clear(flap, last)
        result = "returning" if returning else classify_release(opened, angles, clear)
        self.record(flap, side, "release", result, before_deg=opened,
                    observed_deg=angles, hands_clear=bool(clear))
        if result == "not_open":
            self.stable_angles.pop(flap, None)
            self.support.pop(side, None)
            return result
        if result == "stable":
            self.stable_angles[flap] = float(np.median(angles))
            self.support.pop(side, None)
        else:
            self.stable_angles.pop(flap, None)
            valid_angles = [angle for angle in angles if angle is not None]
            times = [i*.5 for i, angle in enumerate(angles) if angle is not None]
            recatch_floor = 78. if early_return else 85.
            if reopen and valid_angles and valid_angles[-1] >= recatch_floor:
                # Two successive RGB-D estimates are half a second apart.
                speed = (np.clip((valid_angles[0]-valid_angles[-1])/(times[-1]-times[0]), 0., 48.)
                         if len(times) > 1 else 0.)
                predicted = float(np.clip(valid_angles[-1]-(.40+.5*(len(angles)-1)-times[-1])*speed,
                                          recatch_floor, 150.))
                reopen(predicted)
                lifted = self.carton.angle(flap)
                self.record(flap, side, "recatch", "lifted" if lifted is not None
                            and lifted>140 else "unconfirmed", predicted_deg=predicted,
                            before_deg=valid_angles[-1], after_deg=lifted)
            else:
                try:
                    go(flap + ".support", {side: saved}, 100)
                except ReachabilityError:
                    predicted = valid_angles[-1] if valid_angles else opened
                    if reopen is None or predicted is None or predicted < recatch_floor:
                        raise
                    reopen(float(np.clip(predicted, recatch_floor, 150.)))
            self.support[side] = flap
        return result

    def hands_clear(self, flap, angle, *, hands=("l", "r")):
        hinge = self.carton.hinge_position(flap)
        outer = flap in FLAPS[:2]
        inward, tangent = panel_axes(flap, getattr(self.carton, "yaw", 0.))
        a = np.deg2rad(angle)
        radial = inward*np.cos(a) + np.array([0.,0.,np.sin(a)])
        width, depth = (self.carton.panel_dimensions(flap) if hasattr(self.carton, "panel_dimensions")
                        else (.20 if outer else .15, .15))
        params = self.robot.parameters()
        for hand in hands:
            tip, rot = self.robot.pose(hand)
            offsets = getattr(params, "wrist_to_tip_by_side_m", None)
            if getattr(params, "gripper_unit", None) == "prismatic_m":
                # F1's flange and both blades form a bent assembly. Sample
                # the gripper cylinder and the two physical jaw envelopes.
                from .policy_f1 import blade_offset
                datum = np.asarray(offsets[hand])
                q = self.robot.joint_positions()
                jaw = max(0., q[params.joint_names.index(hand.upper() + "_D_Claw_Joint")])
                local = [np.linspace([0., 0., .1105], [0., 0., .2525], 17)-datum]
                for blade in ("D", "U"):
                    edge = blade_offset(hand, blade, jaw)
                    root = [-datum[0], edge[1], edge[2]]
                    local.extend(np.linspace(root, edge, 12) + [0., 0., dz]
                                 for dz in (-.030, 0., .030))
                shaft = tip + rot.apply(np.concatenate(local))
            else:
                length = np.linalg.norm(offsets[hand] if offsets else params.wrist_to_tip_m)
                shaft = tip - np.linspace(0, length, 25)[:, None]*rot.apply([1., 0., 0.])
            relative = shaft - hinge
            nearest = (np.clip(relative @ tangent,-width,width)[:,None]*tangent
                       + np.clip(relative @ radial,0,depth)[:,None]*radial)
            if np.linalg.norm(relative-nearest,axis=1).min() < .045:
                return False
        return True


def classify_release(opened, samples, clear):
    observed = [(i, a) for i, a in enumerate(samples) if a is not None]
    if len(observed) < 2:
        return "unknown"
    values = np.array([a for _, a in observed])
    if max(values) < 85:
        return "not_open"
    if len(samples) >= 3 and samples[-1] is not None and samples[-2] is not None:
        if len(samples) == 4 and samples[-1] <= samples[-2]-4.:
            return "returning"
        if len(samples) == 3 and samples[-1] < samples[-2]-4. and abs(values[0]-values[1]) <= 3.:
            return "unknown"
    if clear and len(values) == len(samples) and len(values) >= 3:
        consensus = values[np.abs(values-np.median(values)) <= 3.]
        if len(consensus) >= 2 and np.min(consensus) > 140 and np.ptp(consensus) <= 3:
            return "stable"
    if all(b-a >= 1 and earlier-later >= 4*(b-a)
           for (a, earlier), (b, later) in zip(observed, observed[1:])):
        return "returning"
    return "unknown"


def panel_normal(flap, angle, yaw=0.):
    inward, _ = panel_axes(flap, yaw)
    a = np.deg2rad(angle)
    normal = -inward*np.sin(a) + np.array([0., 0., np.cos(a)])
    return normal if normal[2] >= 0 else -normal
