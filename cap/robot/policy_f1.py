"""F1 arm-only carton opening using mounted RGB-D and checked blade motions."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from ..environment.feedback import FLAPS, VisualCartonFeedback
from .interface import CheckedRobotActions, ReachabilityError

if TYPE_CHECKING:
    from .attempts import Attempts

UP = np.array([0., 0., 1.])
FORWARD = np.array([0., 1., 0.])

# Entry yaw, pitch and roll, followed by their change through the sweep.
# The remaining fields give entry bite, sweep bite, relative radius and
# its change, staging rise, contact edge, and normal preload.
OUTER_SWEEPS = {
    "l": {
        "low": (
            (-.157, -.019, -85.3, .093, .080, -22.3, .0073, .0156, .903, -.101, .080, .003, .0138),
            (-.109, -.040, -66.3, .076, .002, -27.3, .0098, .0156, .880, -.033, .114, -.009, .0166),
            (-.095, -.012, -68.9, .128, -.009, -29.6, .0064, .0185, .911, .025, .137, -.0148, .0081),
        ),
        "compact": (
            (.007, -.014, -94.2, -.109, -.091, 15.1, .0080, .0158, .654, -.113, .163, -.0204, .0091),
            (-.011, -.217, -58.2, .128, .322, 1.8, .0079, .023, .662, -.100, .122, .0113, .018),
            (-.011, -.217, -58.2, .128, .322, 1.8, .0079, .0158, .662, -.100, .122, .0113, .0152),
            (-.069, -.157, -71.1, .100, .059, -24.3, .0114, .024, .894, .073, .156, -.0086, .012),
            (-.164, -.106, -93.6, .178, .200, -1.4, .0090, .025, .885, .100, .166, -.0106, .0124),
            (-.164, -.106, -93.6, .178, .200, -1.4, .0090, .0154, .885, .100, .166, -.0106, .0124),
            (-.042, -.032, -82.8, .135, -.001, 23., .0133, .0156, .853, -.119, .125, .0019, .014),
            (.025, -.237, -62.1, .039, .175, -24.8, .0082, .0165, .860, .061, .157, -.0229, .007),
            (-.072, -.182, -86.8, .162, .144, -23.5, .0125, .019, .910, .101, .122, -.0111, .0147),
        ),
    },
    "r": {
        "wide": (
            (-.091, -.033, -63., .022, .013, 18., .0085, .0157, .817, -.071, .1295, -.0125, .0118),
            (-.060, -.016, -45.6, -.006, .072, 19., .0117, .0162, .746, .005, .091, .0139, .013),
            (-.061, -.034, -53.8, .010, .036, 4.3, .0044, .0162, .826, .025, .168, .009, .0101),
            (-.060, -.016, -45.6, -.006, .072, -1.7, .0117, .0162, .746, .005, .091, .0139, .0151),
            (-.091, -.033, -63., .022, .013, 4.9, .0085, .0157, .817, .013, .1295, -.0125, .0118),
        ),
        "compact": (
            (.030, -.029, -86.7, -.044, -.033, -.26, .0088, .0114, .630, -.168, .1555, .0202, .0095),
            (.064, .020, -91.2, -.109, -.095, 19.2, .0044, .0147, .655, -.081, .1544, .0246, .0082),
            (.007, -.014, -98., -.109, -.091, 12., .0075, .0155, .654, -.113, .163, .023, .008),
            (.007, -.014, -94.2, -.109, -.091, 15.1, .0070, .0150, .654, -.113, .163, .023, .008),
            (.005, -.134, -58.3, -.078, .097, -19.8, .0105, .0156, .654, -.002, .091, -.0001, .014),
            (.004, -.128, -82.3, -.205, .196, 27.7, .0067, .0151, .687, .059, .128, .0124, .0133),
            (.007, -.014, -94.2, -.109, -.091, 15.1, .0080, .0158, .654, -.113, .163, .0204, .0105),
            (-.001, .057, -70.4, -.163, .047, 1.4, .0061, .0170, .690, -.075, .161, .0192, .0120),
            (-.001, .057, -70.4, -.163, .047, 1.4, .0061, .0155, .909, .029, .161, .0192, .0095),
            (.011, -.167, -61.3, -.093, .306, -17.7, .0047, .0152, .815, -.011, .096, -.0215, .0155),
            (.016, -.150, -70.1, -.147, .302, -20.4, .0063, .0152, .774, .051, .160, .0012, .0104),
        ),
    },
}

# On the short carton, the left jaw's smaller gap retains the rear
# leaf through the crest. Reposition the left wrist between outer leaves.
COMPACT_REAR_LEFT_SWEEPS = (
    (-.10688, -.05289, -71.1782, .05418, -.09482, 17.97809, .01292, .01517,
     .65883, -.00061, .09913, -.01969, .00871),
    (-.05807, -.24458, -63.88998, -.08310, .26165, 1.89848, .00599, .01607,
     .80413, -.08526, .15411, -.01274, .01125),
    (-.04271, -.26856, -52.41126, -.24440, .26715, 5.62365, .00914, .01564,
     .88210, .05419, .12179, .00780, .01124),
)

# Wrist rotation vectors in the task frame at entry, followed by two
# changes in orientation. Lengths below are in metres. Radius and lateral
# placement are fractions of the observed leaf depth and half span.
INNER_SWEEPS = {
    ("l", FLAPS[2]): (
        ((-.262, 2.372, 1.579), (-.215, -.222, -.248), (.405, -1.201, .396),
         (.979, .974), (.156, .090), .0021, .0267, .03897, .0032, .083),
        ((-.269, 2.370, 1.583), (-.064, 0., -.224), (.507, -1.254, -.889),
         (.980, .988), (.348, -.022), .0021, .0267, .03886, .0021, .083),
        ((-.271, 2.371, 1.588), (-.143, -.402, -.045), (.641, -.903, -.878),
         (.980, .950), (.478, -.650), .0022, .0263, .03883, .0022, .083),
    ),
    ("r", FLAPS[3]): (
        ((3.131, -.018, -.643), (.448, .300, -.211), (-.427, 1.314, -1.110),
         (.975, .990), (-.494, -.112), .019, .0298, .021, .015, .083),
        ((3.131, -.018, -.643), (.448, .300, -.211), (-.427, 1.314, -1.110),
         (.971, .990), (-.494, -.112), .014, .0297, .023, .013, .083),
        ((3.134, -.013, -.657), (.608, .491, -.291), (-.976, 1.392, -1.037),
         (.921, .970), (-.442, .323), .011, .0265, .01435, .004, .083),
        ((3.128, -.008, -.658), (.653, .508, -.363), (-.920, 1.104, -.586),
         (.945, .984), (-.511, .017), .008, .0263, .0222, .0034, .083),
        ((3.131, -.018, -.643), (.448, .300, -.211), (-.427, 1.314, -1.110),
         (.979, .999), (-.494, -.112), .008, .0269, .01757, .0032, .083),
    ),
}

RIGHT_CAVITY_SWEEPS = (
    ((-2.5437, -.0086, -.0666), (.0059, 1.0688, .0170), (-.1908, 1.3930, -.3187),
     (.9499, .9955), (.0318, -.1054), .02256, .02612, .02408, .02204, .135),
    ((-2.3548, -.0020, -.0322), (-.0797, 1.0639, .0562), (-.1871, 1.3637, .3170),
     (.9475, .9987), (.3848, .3445), .01823, .02305, .02441, .01755, .180),
    ((-2.5671, .0056, -.0223), (.0011, 1.0674, .0288), (-.2802, 1.2510, .1061),
     (.9493, .9982), (-.2126, -.2945), .01601, .02554, .01802, .01148, .180),
)

COMPACT_RIGHT_INNER_SWEEPS = (
    ((-2.694, .126, .657), (.439, .364, -.416), (-.513, .994, -.996),
     (.950, .988), (-.317, .530), .01103, .02686, .02590, .00223, .083),
    ((-2.704, .123, .669), (.472, .617, -.103), (-.289, 1.228, -.440),
     (.949, .974), (-.312, -.653), .01111, .02668, .02366, .00383, .083),
    ((-2.682, .129, .665), (.101, .521, .162), (-.377, 1.194, -.795),
     (.950, .987), (-.261, .532), .01113, .02675, .02374, .00259, .083),
    ((-2.670, .123, .672), (-.136, .678, .057), (-.007, 1.299, -.643),
     (.949, .952), (-.356, -.224), .01118, .02670, .02506, .00242, .083),
)

# Compact right cavity. Jointly vary the wrist and the leading corner of
# the U pad to keep the housing between the open leaves. Each row gives
# the rotation vector, distance from the free edge toward the hinge,
# lateral position and height in mm. Positive lateral is toward the rear.
CAVITY_INSERT = (
    ((-1.93138, 0.54951, 1.32017), -6.90, 9.44, -5.55),
    ((-1.98815, 0.50755, 1.32319), -4.90, 0.76, -5.43),
    ((-2.03969, 0.47626, 1.31506), -2.90, -7.69, -5.54),
    ((-2.08421, 0.45852, 1.29897), -0.90, -15.45, -5.88),
    ((-2.12184, 0.45258, 1.27648), 1.07, -22.59, -6.23),
    ((-2.15315, 0.44899, 1.25318), 3.05, -28.42, -6.65),
    ((-2.18586, 0.43249, 1.22644), 5.02, -30.45, -6.14),
)
CAVITY_LIFT = (
    ((-2.248787, 0.397037, 1.195895), 6.048, -34.230, -3.889),
    ((-2.253322, 0.393353, 1.181532), 5.162, -34.521, -1.418),
    ((-2.261541, 0.388196, 1.181293), 6.137, -34.122, 3.872),
    ((-2.263292, 0.38738, 1.186246), 6.992, -34.380, 9.865),
    ((-2.268692, 0.384077, 1.18781), 9.802, -35.014, 17.577),
    ((-2.27187, 0.382427, 1.194993), 13.043, -35.706, 25.159),
    ((-2.274045, 0.381174, 1.197651), 19.108, -37.124, 33.751),
    ((-2.2827, 0.39269, 1.19677), 26.600, -38.940, 44.570),
    ((-2.28844, 0.39696, 1.13775), 33.438, -40.540, 56.004),
    ((-2.2939, 0.40185, 1.06706), 42.248, -42.460, 67.994),
    ((-2.2732, 0.41501, 0.9626), 53.168, -43.880, 76.790),
)

COMPACT_LEFT_INNER_SWEEPS = (
    ((.60806, -3.10065, -1.87009), (.40662, .28519, .20927),
     (-.63804, -1.05685, .95185), (.99177, .95907), (.44336, .74246),
     .00190, .03059, .03894, .00103, .024),
    ((.61630, -3.08882, -1.84613), (.14561, .03437, -.27524),
     (.40926, -.87404, .28629), (.99188, .99270), (.43972, .33959),
     .00156, .03097, .03891, .00108, .024),
    ((.55057, -3.09987, -1.81861), (.55913, .03652, .28151),
     (-.27227, -.94116, -.19491), (.99146, .98455), (.46232, -.46871),
     .00159, .03077, .03850, .00101, .045),
)

LOW_LEFT_INNER_SWEEPS = (
    ((-.271, 2.371, 1.588), (-.143, -.402, -.045), (.641, -.903, -.878),
     (.9473, .950), (.591, -.650), .00606, .02910, .03804, .01822, .083),
    ((-.262, 2.372, 1.579), (-.215, -.222, -.248), (.405, -1.201, .396),
     (.932, .974), (.218, .090), .00569, .02206, .03843, .00895, .083),
    ((-.262, 2.372, 1.579), (-.215, -.222, -.248), (.405, -1.201, .396),
     (.918, .955), (.176, .092), .0084, .02206, .03843, .0102, .095),
    ((-.262, 2.372, 1.579), (-.215, -.222, -.248), (.405, -1.201, .396),
     (.955, .974), (.154, .090), .0092, .02550, .03843, .0066, .101),
)

# Press near the right hinge so the gripper housing stays clear of the
# left wrist's descent. Each candidate uses the upper blade.
HINGE_PRESS = (
    ((-.00205, -3.02516, .48091), (.17761, .90115, -.02525),
     .07543, -.62686, .00794, .02650, .00273, .095),
    ((-.03469, -3.01377, .50519), (.22046, .67823, .03511),
     .07575, -.42105, .00164, .01083, -.00789, .095),
    ((.04863, -3.02832, .65825), (.15045, .83650, .06251),
     .06000, -.67893, .00892, .02650, -.00088, .095),
    ((.10491, -2.98523, .57236), (.25397, .78415, -.03146),
     .15323, -.42460, .00214, .01634, -.00381, .095),
    ((.10788, -2.94539, -1.06411), (-.11332, .34001, -.03446),
     .13136, .29079, .02899, .00082, .00243, .095),
    ((.13896, -3.04480, -.03919), (.29436, .27799, -.02939),
     .09557, -.42692, .02353, .02105, .00431, .095),
    ((-.18280, -2.99034, .36045), (-.03258, .17498, .18858),
     .09381, .59996, .02784, .02192, .00270, .095),
    ((-.11042, 3.06095, .65767), (-.36019, .27420, -.00139),
     .16496, -.08674, .00962, .00294, -.00558, .095),
    ((-.06812, 2.69716, -.41541), (.45197, .72689, -.10681),
     .09761, -.02539, -.00951, .01026, -.00107, .095),
)

# A press farther from the hinge supplies another approach if the
# short lever arm near the hinge does not work.
SEAM_PRESS = {
    "r": ((2.51005, -1.94854, -2.16591), (.12880, -.24294, .70443),
          .58488, .03667, .02895, .02486, .00807, .105),
}

@lru_cache(maxsize=1)
def blade_calibration():
    path = Path(__file__).resolve().parents[2] / "asset/f1/joint_mapping.json"
    return json.loads(path.read_text(encoding="utf-8"))["wrist_to_tip"]


def blade_offset(side, blade, stroke=0.):
    """Vector from the tool datum to the requested physical blade, in link7."""
    calibration = blade_calibration()[side.upper()]
    closed, opened = (calibration[k] for k in ("closed", "open"))
    a = np.array(closed["individual_tip_centers_m"][blade])
    b = np.array(opened["individual_tip_centers_m"][blade])
    fraction = stroke / ((opened["contact_gap_mm"] - closed["contact_gap_mm"]) / 2000)
    return a + fraction * (b - a) - closed["wrist_to_tip_m"]


def blade_goal(side, blade, point, wrist, jaw=0., offset=(0., 0., 0.)):
    return np.array(point) - wrist.apply(blade_offset(side, blade, jaw) + offset), wrist, jaw


def wrist_frame(direction, flange, roll=0.):
    """Aim +X along the blade and align +Z with the projected flange heading."""
    x = direction / np.linalg.norm(direction)
    z = flange - (flange @ x) * x
    z /= np.linalg.norm(z)
    return Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z))) * Rotation.from_euler(
        "x", roll, degrees=True)


def panel_axes(flap):
    i = FLAPS.index(flap)
    inward = np.eye(3)[1 if i < 2 else 0] * (-1 if i % 2 else 1)
    tangent = np.eye(3)[0 if i < 2 else 1]
    return inward, tangent


def leaf_point(hinge, inward, angle, radius, normal_offset=0.):
    a = np.deg2rad(angle)
    return hinge + radius*(np.cos(a)*inward + np.sin(a)*UP) + normal_offset*(
        -np.sin(a)*inward + np.cos(a)*UP)


class Opening:
    def __init__(self, robot, carton, attempts):
        self.robot, self.carton, self.attempts = robot, carton, attempts
        self.ready = {side: robot.pose(side) for side in "lr"}
        self.release_paths = {}

    def panels(self):
        # Use the measured visible panels. An untouched inner panel can be
        # hidden beneath an observed shallow outer leaf.
        estimates = {f: self.carton.angle(f) for f in FLAPS}
        panels = []
        for i, flap in enumerate(FLAPS):
            angle = estimates[flap]
            if i >= 2 and (angle is None or angle < 25.):
                shallow = self.carton.shallow_inner_angle(flap)
                if shallow is not None:
                    angle = shallow
            if angle is None and flap in self.attempts.stable_angles:
                remembered = self.attempts.stable_angles[flap]
                angle = remembered - 4., remembered + 4.
            if angle is None and i >= 2 and flap not in self.attempts.manipulated:
                closed = [a for f in FLAPS[:2] if (a := estimates[f]) is not None and a < 25.]
                if closed:
                    angle = -2., min(closed) + 3.
            if isinstance(angle, (float, int, np.floating)):
                angle = angle - 5., angle + 5.
            width, depth = self.carton.panel_dimensions(flap)
            panels.append(dict(name=flap, hinge=self.carton.hinge_position(flap), angle=angle,
                               inward_sign=1 if i % 2 == 0 else -1,
                               flap_axis="y" if i < 2 else "x", half_width=width, depth=depth))
        return panels

    def check(self, side, route, panels, intervals=None):
        def obstacles(i):
            ranges = intervals[i] if intervals is not None else {}
            return [dict(p, angle=ranges[p["name"]]) if p["name"] in ranges else p for p in panels]
        return self.robot.preflight_sequence(
            [(name, side, goal, ticks) for name, goal, ticks in route], obstacles)

    def select(self, flap, side, routes, panels):
        rejected = {}
        for label, route, intervals in routes:
            try:
                plan, quality = self.check(side, route, panels, intervals)
            except ReachabilityError as exc:
                details = exc.details or {}
                key = tuple(details.get(k) for k in ("phase", "reason", "link", "obstacle"))
                if key not in rejected:
                    rejected[key] = details
                    self.attempts.record(flap, side, "preflight", "rejected", route=label,
                                         rejected_goal=details)
                continue
            self.attempts.record(flap, side, "preflight", "selected", route=label,
                                 clearance_above_buffer_mm=round(quality[-1]*1000, 2),
                                 commanded_joint_margin_deg=round(quality[2], 2))
            return plan, label
        return None, None

    def outer_routes(self, side, flap, start_angle):
        hinge = self.carton.hinge_position(flap)
        _, depth = self.carton.panel_dimensions(flap)
        family = "compact" if depth < .12 else "low" if hinge[2] < .98 else "wide"
        configs = OUTER_SWEEPS[side].get(family, OUTER_SWEEPS[side].get("wide", ()))
        if side == "l" and flap == FLAPS[1] and family == "compact":
            configs = COMPACT_REAR_LEFT_SWEEPS + configs
        for cfg in configs:
            yield self.deep_outer_route(side, flap, start_angle, cfg)
        candidates = (
            (-.419, -.197, -64., .0044, .706, .107, -.0125),
            (-.089, -.031, -56.4, .0048, .862, .168, .0121),
            (-.121, .055, -56.4, .0075, .691, .142, .016),
            (.040, -.121, -64.5, .0052, .759, .148, .0073),
            (-.048, -.109, -52.5, .0064, .831, .103, .0067),
            (-.319, -.196, 30.2, .0068, .707, .179, .0162),
        )
        if side == "r":
            candidates = (*[(y, p, r, i, d, h, z) for y, p, r, i, d, h, _ in
                            (candidates[2], candidates[4], candidates[3], candidates[1])
                            for z in (-.014, -.008, -.002)],
                          candidates[2], candidates[4], candidates[3],
                          candidates[5], candidates[1], candidates[0])
        for yaw, pitch, roll, inset, rad, rise, corner in candidates:
            profiles = ((.012, .012, -17.), (.008, .010, -12.), (.005, .010, 0.),
                        (.003, .006, -16.), (.009, .014, 0.), (0., .009, 0.))
            if side == "r":
                profiles = ((.012, .010, 18.), (.010, .012, 12.), (.008, .009, 9.),
                            (.005, .010, 0.), (.009, .012, 0.))
            for overlap, preload, finish_roll in profiles:
                yield self.outer_route(side, flap, start_angle,
                                       (yaw, pitch, roll, inset, rad, rise, corner,
                                        overlap, preload, finish_roll))

    def outer_route(self, side, flap, start_angle, config):
        if len(config) == 13:
            return self.deep_outer_route(side, flap, start_angle, config)
        hinge = self.carton.hinge_position(flap)
        inward, tangent = panel_axes(flap)
        width, depth = self.carton.panel_dimensions(flap)
        sign = 1 if side == "l" else -1
        yaw, pitch, roll, inset, rad, rise, corner, overlap, preload, finish_roll = config
        wrist = wrist_frame(sign*tangent + yaw*FORWARD + pitch*UP, FORWARD, sign*roll)
        # The U edge lies on opposite sides of the distal datum on L and R.
        # Use its upper face, and leave the right D spatula on the other
        # side of the asymmetric stop throughout entry.
        face = (-.003, -sign*.0049, corner)
        radius = rad*depth
        along = -sign*(width-inset)*tangent
        def goal(angle, offset=0.):
            # Drive the blade in a little farther once it clears the rim
            # so it cannot walk off the side edge near vertical.
            bite = np.interp(angle, [32., 60.] if side == "r" else [82., 115.], [0., overlap])
            push = np.interp(angle, [30., 60.] if side == "r" else [70., 115.], [0., preload])
            terminal = np.interp(angle, [108., 158.], [0., .026]) if side == "r" else 0.
            point = (leaf_point(hinge, inward, angle, radius, offset + push)
                     + along + sign*bite*tangent - terminal*(inward - .50*UP))
            correction = np.interp(angle, [84., 153.], [0., finish_roll])
            return blade_goal(side, "U", point, wrist * Rotation.from_euler(
                "x", sign*correction, degrees=True), offset=face)
        entry = goal(max(5., start_angle-3.), -.002)
        outside = (entry[0] - sign*(inset+.042)*tangent, wrist, 0.)
        hover = (outside[0] + rise*UP, wrist, 0.)
        route = [(flap+".align", hover, 280), (flap+".lower", outside, 200),
                 (flap+".insert", entry, 160)]
        intervals = [{flap: (start_angle-4., start_angle+4.)}]*len(route)
        prev = start_angle
        for a in np.linspace(max(16.,start_angle+3.), 158., 24):
            route.append((flap+(".probe" if a < 48. else ".sweep"), goal(a, .002), 42))
            intervals.append({flap: (max(0., prev-12.), min(175., a+12.))})
            prev = a
        return config, route, intervals

    def deep_outer_route(self, side, flap, start_angle, config):
        hinge = self.carton.hinge_position(flap)
        inward, tangent = panel_axes(flap)
        width, depth = self.carton.panel_dimensions(flap)
        sign = 1. if side == "l" else -1.
        yaw, pitch, roll, dy, dp, dr, inset, deep, rad, delta_rad, rise, corner, push = config
        scale = min(1., depth/.150 + .15)

        def goal(angle):
            progress = np.interp(angle, (59., 159.), (0., 1.))
            axis = sign*tangent + (yaw+dy*progress)*FORWARD + (pitch+dp*progress)*UP
            # The link and camera trail the blade. Cant the flange through
            # the crest so the hardware stays outside the side edge.
            wrist = wrist_frame(axis, FORWARD, sign*(roll+dr*progress))
            full_bite_angle = 62. if depth < .12 and deep >= .020 else 91.
            along = np.interp(angle, (14., full_bite_angle), (inset, deep))
            load = np.interp(angle, (8., 20., 75., 150.), (-.002, .002, .65*push, push))*scale
            point = (leaf_point(hinge, inward, angle, (rad+delta_rad*progress)*depth, load)
                     - sign*(width-along)*tangent)
            if side == "l" and depth < .12 and deep >= .020:
                crest = np.interp(angle, (104., 158.), (0., .021))
                point += crest * (-inward + .45*UP)
            jaw = (np.interp(angle, (50., 100.), (0., .016))
                   if side == "r" and depth >= .12 else 0.)
            return blade_goal(side, "U", point, wrist, jaw, offset=(-.003, -sign*.0049, corner))

        entry = goal(max(5., start_angle-3.))
        outside = (entry[0]-sign*(inset+.039)*tangent, entry[1], 0.)
        hover = (outside[0]+rise*UP, entry[1], 0.)
        route = [(flap+".align", hover, 210), (flap+".lower", outside, 144),
                 (flap+".insert", entry, 128)]
        intervals = [{flap: (start_angle-4., start_angle+4.)}]*len(route)
        prev = start_angle
        for angle in np.r_[max(15., start_angle+3.), np.arange(19., 157., 7.), 158.]:
            if angle <= prev:
                continue
            route.append((flap+(".probe" if angle < 48. else ".sweep"), goal(angle), 36))
            intervals.append({flap: (max(0., prev-12.), min(175., angle+11.))})
            prev = angle
        return config, route, intervals

    def open_outer(self, side, flap):
        before = self.carton.angle(flap)
        if before is None or not 0. <= before <= 28.:
            return False
        tried = set()
        for _ in range(3):
            routes = (candidate for candidate in self.outer_routes(side, flap, before-3.)
                      if candidate[0] not in tried)
            plan, config = self.select(flap, side, routes, self.panels())
            if plan is None:
                return False
            tried.add(config)
            probe_end = next(i for i, p in enumerate(plan) if p[0].endswith(".sweep"))
            self.robot.execute_planned(plan[:probe_end])
            following = self.attempts.follows(flap, side, before)
            if not following and self.carton.panel_dimensions(flap)[1] < .12:
                # The head can lose the small rear leaf behind the wrist
                # when the wrist views fail their calibration check. Try
                # one more checked probe before abandoning an occluded leaf.
                if self.carton.angle(flap) is None:
                    self.robot.execute_planned(plan[probe_end:probe_end+1])
                    probe_end += 1
                    following = self.attempts.follows(flap, side, before)
            if following:
                self.robot.execute_planned(plan[probe_end:])
            angle = self.carton.angle(flap)
            self.attempts.record(flap, side, "opening", "visible" if angle is not None else "unknown",
                                 angle_deg=angle)
            if angle is None:
                return False
            if angle >= 140. or (angle >= 78. and self.finish_outer(side, flap, config, angle)):
                _, route, intervals = self.outer_route(side, flap, before-3., config)
                return self.release(side, flap, route, intervals)
            # A shallow panel can be approached again with a different
            # checked path. A partly raised one still needs a recatch.
            before = self.carton.angle(flap)
            if before is None or not 0. <= before <= 28.:
                return False
        return False

    def finish_outer(self, side, flap, config, start):
        """Re-enter from the side at the observed angle and push over the crest."""
        hinge = self.carton.hinge_position(flap)
        inward, tangent = panel_axes(flap)
        width, depth = self.carton.panel_dimensions(flap)
        sign = 1 if side == "l" else -1
        corner = config[11] if len(config) == 13 else config[6]
        if not self.withdraw(side, flap, distance=.058):
            return False
        observed = self.carton.angle(flap)
        if observed is None or observed < 60.:
            return False
        start = observed
        panels = self.panels()
        def routes():
            for yaw, pitch, roll, rad, bite in ((-.24,-.20,-48.,.57,.019),
                                               (-.30,-.25,-59.,.60,.018),
                                               (-.05,-.20,-46.,.67,.015),
                                               (-.25,-.14,-66.,.63,.023),
                                               (-.2,-.30,-39.,.70,.018)):
                wrist = wrist_frame(sign*tangent + yaw*FORWARD + pitch*UP, FORWARD, sign*roll)
                def goal(angle, overlap, stretch):
                    a = np.deg2rad(angle)
                    point = (leaf_point(hinge, inward, angle, rad*depth, .004)
                             - sign * (width-overlap)*tangent
                             - stretch*inward + max(0., -np.cos(a)) * .005 * UP)
                    return blade_goal(side, "U", point, wrist,
                                      offset=(-.003,-sign*.0049,corner))
                begin = max(55., start-17.)
                outside = goal(begin, -.045, -.012)
                route = [(flap+".recatch.align", outside, 48),
                         (flap+".recatch.insert", goal(begin, bite, -.010), 40)]
                bounds = [{flap: (max(0., start-12.), start+5.)},
                          {flap: (max(0., start-22.), start+5.)}]
                prev = begin
                for a in np.linspace(begin+6., 158., 13):
                    extra = np.interp(a, [108., 158.], [0., .022])
                    route.append((flap+".recatch.sweep", goal(a, bite, extra), 36))
                    bounds.append({flap: (max(40.,prev-22.), min(175.,a+13.))})
                    prev = a
                yield (yaw,pitch,roll,rad,bite), route, bounds
        plan, _ = self.select(flap, side, routes(), panels)
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        observed = self.carton.angle(flap)
        self.attempts.record(flap, side, "recatch", "lifted" if observed is not None
                             and observed > 140. else "unconfirmed", before_deg=start, after_deg=observed)
        return observed is not None and observed > 140.

    def current_jaw(self, side):
        params = self.robot.parameters()
        index = params.joint_names.index(side.upper()+"_D_Claw_Joint")
        limit = .04 if side == "l" else .02685
        return float(np.clip(self.robot.joint_positions()[index], 0., limit))

    def withdraw(self, side, flap, distance=.084):
        """Clear the blade via the side edge or the underside of the panel."""
        tip, wrist = self.robot.pose(side)
        inward, tangent = panel_axes(flap)
        sign = -1. if side == "l" else 1.
        angle = self.carton.angle(flap)
        panels = self.panels()
        jaw = self.current_jaw(side)
        if angle is None:
            return False
        a = np.deg2rad(angle)
        normal = -np.sin(a)*inward + np.cos(a)*UP
        if flap in FLAPS[:2]:
            away = sign*tangent
        else:
            away = np.cross(tangent, UP)*sign
        def routes():
            for step in (distance*away + .012*UP, distance*away + .036*UP,
                         .75*distance*away - .037*normal + .026*UP,
                         .55*distance*away - .040*normal + .040*UP,
                         .020*away - .025*normal + .081*UP):
                # A short first motion avoids committing to an extrapolated
                # panel angle for the entire withdrawal.
                ticks = 52
                low = angle-12. if angle >= 100. else angle-24.
                yield (tuple(step), [(flap+".release", (tip+step, wrist, jaw), ticks)],
                       [{flap: (low, angle+5.)}])
        plan, _ = self.select(flap, side, routes(), panels)
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        return True

    def release(self, side, flap, sweep, intervals):
        """Withdraw along the flap edge and use the blocking release test."""
        sign = -1 if side == "l" else 1
        outer = flap in FLAPS[:2]
        def go(label, goals, duration):
            tip, wrist = self.robot.pose(side)
            panels = self.panels()
            jaw = self.current_jaw(side)
            targets = [goals[side]]
            if label.endswith(".release") and outer:
                if self.withdraw(side, flap):
                    return
                targets = [tip + [sign*dx, 0., dz]
                           for dx, dz in ((.082,.005), (.070,.025), (.055,.055), (.010,.105))]
            error = None
            for target in targets:
                try:
                    path, _ = self.check(side, [(label, (target, wrist, jaw), duration)], panels)
                except ReachabilityError as exc:
                    error = exc
                    continue
                self.robot.execute_planned(path)
                return
            raise error

        def recatch(predicted):
            panels = self.panels()
            choices = [(goal, bounds[flap]) for (label, goal, _), bounds in
                       zip(sweep, intervals, strict=True) if label.endswith(".sweep")]
            error = None
            inward, _ = panel_axes(flap)
            if side == "r" and flap == FLAPS[3] and self.carton.inner_depth < .12:
                # The compact flap returns while the hand is withdrawing.
                # Re-enter over its free edge, a little higher than the
                # loaded sweep, then join the last part of the checked arc.
                for count in (6, 5, 7):
                    tail = choices[-count:]
                    point, wrist, jaw = tail[0][0]
                    stage = (point + .020*inward + .020*UP, wrist, jaw)
                    route = [(flap+".reopen.align", stage, 48)]
                    bands = [{flap: (predicted-16., predicted+13.)}]
                    for i, ((p, rot, stroke), (low, high)) in enumerate(tail):
                        height = .007*max(0., 1.-i/3.)
                        route.append((flap+".reopen", (p+height*UP, rot, stroke), 32))
                        if i == 0:
                            low, high = min(predicted-22., low), max(predicted+13., high)
                        elif i < 3:
                            high = max(high, predicted+8.)
                        bands.append({flap: (low, high)})
                    try:
                        path, _ = self.check(side, route, panels, bands)
                    except ReachabilityError as exc:
                        error = exc
                        continue
                    self.robot.execute_planned(path)
                    self.robot.wait(18, flap+".support.observe")
                    return
            if outer:
                lead_angles = (-12., -19., -6.)
            elif side == "r":
                # Start farther under the edge. Approaching at the current
                # angle can touch the tip briefly and then slide past it.
                lead_angles = (-29., -22., -16., -9.)
            else:
                lead_angles = (-16., -25., -9., -32.)
            offsets = ((.024, .012), (.035, .028), (.044, .018), (.015, .028)) if (
                not outer and side == "r") else ((.024, .012),)
            for angle_bias, (inset, lift) in (
                    (lead, offset) for lead in lead_angles for offset in offsets):
                index = min(range(len(choices)),
                            key=lambda i: abs(np.mean(choices[i][1])-predicted-angle_bias))
                if outer:
                    route = [(flap+".reopen", goal, 28) for goal, _ in choices[index:]]
                    bands = [{flap: bounds} for _, bounds in choices[index:]]
                else:
                    # Lead with the blade on the cavity side. Join the lift
                    # arc under the moving edge before following it back up.
                    (point, wrist, jaw), (low, high) = choices[index]
                    stage = (point + inset*inward + lift*UP, wrist, jaw)
                    route = [(flap+".reopen.align", stage, 48),
                             (flap+".reopen", choices[index][0], 36)]
                    approach_band = (min(low, predicted-15.), max(high, predicted+10.))
                    # At the first approach the leaf is still near the
                    # release observation. Reserve the larger sweep range
                    # for the second move, when the blade starts carrying it.
                    entry_band = ((max(low, predicted-18.), max(high, predicted+11.))
                                  if side == "r" else approach_band)
                    bands = [{flap: entry_band}, {flap: approach_band}]
                    for (a, a_band), (b, b_band) in zip(choices[index:], choices[index+1:]):
                        des = (b[1]*a[1].inv()).as_rotvec()
                        for t in (1./3, 2./3, 1.):
                            goal = ((1.-t)*a[0]+t*b[0], Rotation.from_rotvec(t*des)*a[1], b[2])
                            route.append((flap+".reopen", goal, 24))
                            bands.append({flap: ((1.-t)*a_band[0]+t*b_band[0],
                                                 (1.-t)*a_band[1]+t*b_band[1])})
                try:
                    path, _ = self.check(side, route, panels, bands)
                except ReachabilityError as exc:
                    error = exc
                    continue
                self.robot.execute_planned(path[:-4])
                hold_goal = 155. if outer and side == "l" else 146.
                for waypoint in path[-4:]:
                    self.robot.execute_planned([waypoint])
                    lifted = self.carton.angle(flap)
                    if lifted is not None and lifted >= hold_goal:
                        self.robot.wait(18, flap+".support.observe")
                        held = self.carton.angle(flap)
                        if held is not None and held > 145. and held >= lifted-1.1:
                            return
                return
            if outer:
                current = self.carton.angle(flap)
                if current is not None and current >= 78.:
                    # The same sweep is a suitable first recatch. If the
                    # original edge is occluded, re-enter with a checked cant.
                    configs = OUTER_SWEEPS[side].get("wide") or OUTER_SWEEPS[side]["low"]
                    if self.finish_outer(side, flap, configs[0], current):
                        return
            raise error

        early_inner = flap == FLAPS[3] and side == "r"
        def recatch_with_retry(predicted):
            recatch(predicted)
            # A spring-loaded right inner flap may brush the blade and keep
            # falling. Replan once from a fresh angle while it is still high
            # enough to reach safely from the cavity.
            if early_inner:
                angle = self.carton.angle(flap)
                if angle is not None and 100. <= angle <= 140.:
                    recatch(angle - 6.)

        result = self.attempts.release_once(
            flap, side, go, recatch_with_retry, early_return=outer or early_inner,
            early_return_limit=149. if early_inner else 139.)
        if result == "stable":
            return True
        held = self.carton.angle(flap)
        supported = (self.attempts.support.get(side) == flap and held is not None
                     and held > 140. and not self.attempts.hands_clear(flap, held, hands=(side,)))
        if supported:
            self.release_paths[(side, flap)] = (sweep, intervals)
        else:
            self.attempts.support.pop(side, None)
        return supported

    def free_support(self, side):
        """Retest a supported leaf only when another action needs its wrist."""
        flap = self.attempts.support.get(side)
        path = self.release_paths.get((side, flap))
        if path is None:
            return False
        for _ in range(3):
            before = self.carton.angle(flap)
            if before is None or before <= 140.:
                return False
            self.attempts.record(flap, side, "retest", "supported", angle_deg=before)
            if not self.release(side, flap, *path):
                return False
            if side not in self.attempts.support:
                return True
        return False

    def verify_open(self):
        for flap in FLAPS:
            angle = self.carton.angle(flap)
            side = next((hand for hand, leaf in self.attempts.support.items() if leaf == flap), None)
            supported = (angle is not None and side is not None
                         and not self.attempts.hands_clear(flap, angle, hands=(side,)))
            if angle is None or angle <= 140. or not (
                    supported or flap in self.attempts.stable_angles):
                return False
        return True

    def transfer(self, source, receiver):
        """Take a supported outer flap at its other end before freeing the source."""
        flap = self.attempts.support.get(source)
        if flap not in FLAPS[:2] or receiver in self.attempts.support:
            return False
        angle = self.carton.angle(flap)
        if angle is None or angle < 140.:
            return False
        hinge = self.carton.hinge_position(flap)
        inward, tangent = panel_axes(flap)
        width, depth = self.carton.panel_dimensions(flap)
        sign = 1. if receiver == "l" else -1.
        panels = self.panels()
        def routes():
            for yaw, pitch, roll, radius, corner in (
                (-.06, -.08, -58., .62, -.010), (-.23, -.18, -68., .60, -.013),
                (-.04, .15, -85., .66, .014), (-.16, -.08, -75., .78, .004),
                (.10, -.20, -46., .55, -.007), (-.33, -.10, -62., .72, .009),
            ):
                wrist = wrist_frame(sign*tangent+yaw*FORWARD+pitch*UP, FORWARD, sign*roll)
                jaw = .008 if receiver == "r" else 0.
                def place(a, bite, offset):
                    point = leaf_point(hinge, inward, a, radius*depth, offset)
                    return blade_goal(receiver, "U", point-sign*(width-bite)*tangent,
                                      wrist, jaw, (-.003, -sign*.0049, corner))
                outside = place(angle, -.061, -.012)
                hover = (outside[0]+.068*UP, wrist, jaw)
                route = [(flap+".transfer.align", hover, 120),
                         (flap+".transfer.lower", outside, 88),
                         (flap+".transfer.insert", place(angle, .020, -.009), 100),
                         (flap+".transfer.support", place(min(164., angle+3.), .020, .004), 80)]
                yield (yaw, pitch, roll, radius, corner), route, None
        plan, _ = self.select(flap, receiver, routes(), panels)
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        if not self.withdraw(source, flap):
            return False
        self.robot.wait(66, flap+".transfer.observe")
        after = self.carton.angle(flap)
        ok = (after is not None and after > 140.
              and self.attempts.hands_clear(flap, after, hands=(source,))
              and not self.attempts.hands_clear(flap, after, hands=(receiver,)))
        self.attempts.record(flap, receiver, "transfer", "supported" if ok else "unconfirmed",
                             source=source, before_deg=angle, after_deg=after)
        if ok:
            del self.attempts.support[source]
            self.attempts.support[receiver] = flap
        return ok

    def park(self, side, start_leaf=None, leaf_range=(-28., 8.)):
        """Withdraw a free wrist before bringing the other wrist into the cavity."""
        p, wrist = self.robot.pose(side)
        ready_p, ready_wrist = self.ready[side]
        high = ready_p + .04*UP
        if (np.linalg.norm(p-high) < .012
                and (wrist*ready_wrist.inv()).magnitude() < np.deg2rad(5.)):
            return True
        sign = -1. if side == "l" else 1.
        panels = self.panels()
        angle = self.carton.shallow_inner_angle(start_leaf) if start_leaf else None
        def routes():
            if angle is not None and angle < -17.:
                jaw = self.current_jaw(side)
                for dx, dy, rise in ((.010, 0., .020), (0., 0., .025),
                                     (.020, -.020, .030), (.020, .020, .030)):
                    stage = p + [sign*dx, dy, rise]
                    above = stage + [sign*.021, 0., .065]
                    route = [("transfer.clear_press", (stage, wrist, jaw), 24),
                             ("transfer.lift_press", (above, wrist, jaw), 65),
                             ("transfer.park", (high, ready_wrist, 0.), 180)]
                    yield (dx, dy, rise), route, [
                        {start_leaf: (angle-3., angle+6.)},
                        {start_leaf: leaf_range},
                        {start_leaf: leaf_range},
                    ]
            for lateral, rise in ((.04, .07), (.075, .04), (.02, .10), (0., .14)):
                stage = p + [sign*lateral, 0., rise]
                route = [("transfer.withdraw", (stage, wrist, 0.), 108),
                         ("transfer.park", (high, ready_wrist, 0.), 200)]
                bands = None if start_leaf is None else [{start_leaf: leaf_range}]*len(route)
                yield (lateral, rise), route, bands
        plan, _ = self.select(start_leaf or "transfer", side, routes(), panels)
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        return True

    def inner_route(self, side, flap, config, seam=False):
        """Enter the cavity at the free edge and lift along the hinge arc."""
        yaw, pitch, roll, lateral, dip, inset, blade, *placement = config
        hinge = self.carton.hinge_position(flap)
        inward, tangent = panel_axes(flap)
        width, depth = self.carton.panel_dimensions(flap)
        sign = inward[0]
        jaw, edge, axial = placement or (0., 0., -1.)
        wrist = wrist_frame(axial*inward + yaw*FORWARD + pitch*UP, -UP, sign*roll)
        lateral *= width

        def goal(radial, height):
            return blade_goal(side, blade, hinge + radial*inward + lateral*tangent + height*UP,
                              wrist, jaw, (0., 0., edge))

        gap = self.carton.dimensions[0] - 2*depth
        entry = depth + (.015 if seam else min(.034, gap/3.))
        route = [(flap+".align", goal(entry, .15), 260),
                 (flap+".lower", goal(entry, .062), 120),
                 (flap+".lower", goal(entry, .015), 124),
                 (flap+".insert", goal(depth+.005, -dip), 112),
                 (flap+".insert", goal(depth-inset, -dip), 112)]
        intervals = [{flap: (-5., 6.)}]*len(route)
        prev = 0.
        for angle in np.linspace(0., 158., 30):
            r = depth-inset
            a = np.deg2rad(angle)
            # Rise above the hinge once the blade goes nearly vertical.
            # Follow the underside toward the outside wall.
            push = np.interp(angle, [0., 24., 85., 158.], [-dip, .003, .010, .007])
            along = r*np.cos(a) - push*np.sin(a)
            height = r*np.sin(a) + push*np.cos(a)
            route.append((flap+(".probe" if angle < 44. else ".sweep"), goal(along, height), 44))
            intervals.append({flap: (max(-5., prev-15.), min(175., angle+15.))})
            prev = angle
        return config, route, intervals

    def articulated_inner_route(self, side, flap, config, before, *, crest=(0., 0., 0.),
                                compact_entry=False, seating=0., approach_slide=(.011, 0.)):
        """Keep the wrist above the cavity while the blade follows the leaf."""
        entry, middle, final, radii, lateral, dip, edge, jaw, gap, rise = config
        hinge = self.carton.hinge_position(flap)
        inward, tangent = panel_axes(flap)
        width, depth = self.carton.panel_dimensions(flap)
        wrist = Rotation.from_rotvec(entry)
        face = (0., 0., edge)
        approach = (hinge + (depth+gap)*inward + lateral[0]*width*tangent
                    + depth*np.sin(np.deg2rad(before))*UP)
        slide = approach_slide[0] * inward + approach_slide[1] * tangent if seating else 0.
        route = [(flap+phase, blade_goal(side, "U", approach+dz*UP, wrist, jaw, face), ticks)
                 for phase, dz, ticks in ((".align", .047+rise, 192), (".lower", .047, 100))]
        if seating >= .014:
            # Lower on the depressed side, then cross the seam below the
            # unpressed leaf. A diagonal descent can catch its top face.
            far = approach + slide + .012*inward
            route.extend((flap+phase, blade_goal(side, "U", far+dz*UP, wrist, jaw, face), ticks)
                         for phase, dz, ticks in ((".seam.align", .039, 52),
                                                  (".seam.descend", -dip-seating, 100)))
        route.append((flap+".insert", blade_goal(
            side, "U", approach+slide-(dip+seating)*UP, wrist, jaw, face), 100))
        intervals = [{flap: (before-4., before+6.)} for _ in route]
        for angle in (before, 4., 10., 19., 30., 43., 58., 75., 94., 113., 132., 151., 158.):
            if angle < before:
                continue
            progress = np.interp(angle, (0., 63., 158.), (0., 1., 2.))
            delta = min(progress, 1.)*np.array(middle) + max(0., progress-1.)*np.array(final)
            wr = Rotation.from_rotvec(delta)*wrist
            r = np.interp(angle, (0., 158.), radii)*depth
            y = np.interp(angle, (0., 158.), lateral)*width
            n = np.interp(angle, (0., 25., 85., 158.), (-dip, .001, .009, .005))
            if seating:
                # Insert into the opening below the edge before lifting.
                # Use a deeper bite only while establishing contact.
                taper = np.interp(angle, (0., 10., 38.), (1., 1., 0.))
                if seating >= .014:
                    # Keep the housing over the seam during the first
                    # degrees of lift. The transverse blade reaches under
                    # the panel from that position.
                    early = np.interp(angle, (0., 10., 36.), (1., 1., 0.))
                    n -= seating * taper
                    r += .010 * early
                else:
                    n -= seating * taper
                    r -= seating * taper
            if crest != (0., 0., 0.):
                # Retain the blade around vertical while rotating the
                # housing away from the moving face.
                weight = np.interp(angle, (63., 105., 151.), (0., 1., 0.))
                r -= weight * crest[0]
                n += weight * crest[1]
                wr = wr * Rotation.from_euler("x", weight * crest[2], degrees=True)
            if side == "r" and config in RIGHT_CAVITY_SWEEPS:
                r -= depth*np.interp(angle, (59., 92., 125., 158.), (0., .080, .032, .015))
                n += np.interp(angle, (50., 89., 118., 158.), (0., .012, .007, .004))
            point = leaf_point(hinge, inward, angle, r, n) + y*tangent
            route.append((flap+(".probe" if angle < 43. else ".sweep"),
                          blade_goal(side, "U", point, wr, jaw, face), 50))
            upper = 5. if compact_entry and angle < 28. else 10.
            intervals.append({flap: (max(before-(3. if compact_entry else 4.), angle-16.),
                                     angle+upper)})
        return config, route, intervals

    def compact_right_route(self, before):
        """Insert the front corner under the leaf, then roll onto the broad pad."""
        flap = FLAPS[3]
        hinge = self.carton.hinge_position(flap)
        inward, tangent = panel_axes(flap)
        depth = self.carton.inner_depth
        tip, attitude = self.robot.pose("r")
        _, approach, _ = self.articulated_inner_route(
            "r", flap, COMPACT_RIGHT_INNER_SWEEPS[2], 0.)
        label, (point, wrist, stroke), duration = approach[0]
        route = [(flap+".stage", (tip+[.045, .040, .092], attitude, self.current_jaw("r")), 120),
                 (label, (point-.025*UP, wrist, stroke), duration), approach[1]]
        # 26.8 mm per slider is just below full stroke from the Option B
        # stop. The rounded edge lies at the -Z end of the upper pad.
        jaw = .0268
        edge = (-.000422, -.004500, -.029126)
        def goal(row, lift=0.):
            rv, inset, y, z = row
            contact = (hinge + (depth-inset*.001)*inward + .001*y*tangent
                       + (.001*z+lift)*UP)
            return blade_goal("r", "U", contact, Rotation.from_rotvec(rv), jaw, edge)

        for height, ticks in ((.064, 150), (.025, 76), (.008, 52)):
            route.append((flap+".descend", goal(CAVITY_INSERT[0], height), ticks))
        for row in CAVITY_INSERT:
            route.append((flap+".insert", goal(row), 40))
        intervals = [{}] + [{flap: (before-4., before+6.)} for _ in route[1:]]
        # Feed the blade toward the hinge as the corner rolls onto the pad.
        def seat(target, angle, bite):
            point, rotation, stroke = target
            a = np.deg2rad(angle)
            radial = np.cos(a)*inward + np.sin(a)*UP
            return point-bite*radial, rotation, stroke

        # Interpolate short moves at the lip. The contact transfers between
        # pads during lift, so the expected panel pitch leads the wrist.
        previous = 3.
        angles = (5.6, 7.3, 10.5, 14.4, 19.5, 25., 31., 37., 44., 52., 60.)
        for angle, row in zip(angles, CAVITY_LIFT, strict=True):
            point, rotation, stroke = goal(row)
            start, rot, _ = route[-1][1]
            delta = (rotation*rot.inv()).as_rotvec()
            divisions = 4 if angle <= 37. else 2
            duration = 40 if angle == angles[0] else 32
            for k in range(1, divisions+1):
                f = k/divisions
                waypoint = start+f*(point-start), Rotation.from_rotvec(f*delta)*rot, stroke
                route.append((flap+".probe", waypoint, duration//divisions))
                intervals.append({flap: (max(-4., previous+(k-1)/divisions*(angle-previous)-6.),
                                         previous+f*(angle-previous)+2.)})
            previous = angle
        _, sweep, _ = self.articulated_inner_route(
            "r", flap, COMPACT_RIGHT_INNER_SWEEPS[0], 0.)
        crest = [step for step in sweep if step[0].endswith(".sweep")]
        previous = 53.
        for (angle, tilt, bite), (name, target, _) in zip((
                (61., 60., .013), (73., 74., .013), (88., 90., .011), (106., 107., .008),
                (125., 125., .008), (142., 141., .007), (154., 154., .006), (161., 161., .004)),
                crest, strict=True):
            point, rotation, stroke = seat(target, tilt, bite)
            start, rot, _ = route[-1][1]
            delta = (rotation*rot.inv()).as_rotvec()
            for f in (.5, 1.):
                waypoint = start+f*(point-start), Rotation.from_rotvec(f*delta)*rot, stroke
                route.append((name, waypoint, 28))
                intervals.append({flap: (previous+(f-.5)*(angle-previous)-10.,
                                         previous+f*(angle-previous)+8.)})
            previous = angle
        return ("cavity", jaw), route, intervals

    def open_inner(self, side, flap, *, pressed=None, depressed=None):
        other_flap = FLAPS[3] if flap == FLAPS[2] else FLAPS[2]
        before = self.carton.shallow_inner_angle(flap)
        if before is None:
            before = self.carton.angle(flap)
        if before is None or before > 22.:
            return False
        panels = self.panels()
        if pressed:
            panels = [dict(p, angle=(depressed-4., depressed+5.)) if p["name"] == other_flap
                      else p for p in panels]
        other_angle = self.carton.angle(other_flap)
        articulated = INNER_SWEEPS.get((side, flap), ())
        low_left = (side == "l" and flap == FLAPS[2]
                    and .895 < self.carton.hinge_position(flap)[2] < .975)
        if low_left:
            articulated = LOW_LEFT_INNER_SWEEPS + articulated
        elif side == "l" and flap == FLAPS[2] and self.carton.hinge_position(flap)[2] >= .975:
            articulated = articulated[:1] + LOW_LEFT_INNER_SWEEPS[1:] + articulated[1:]
        if (side == "r" and flap == FLAPS[3] and (pressed or
                (other_angle is not None and other_angle > 140.))):
            articulated = RIGHT_CAVITY_SWEEPS + articulated
            if self.carton.inner_depth < .12:
                articulated = COMPACT_RIGHT_INNER_SWEEPS + articulated
        if pressed and side == "l" and flap == FLAPS[2] and self.carton.inner_depth < .12:
            articulated = COMPACT_LEFT_INNER_SWEEPS + articulated

        def routes():
            if abs(before) < 5.:
                if (side == "r" and flap == FLAPS[3] and self.carton.inner_depth < .12
                        and other_angle is not None and other_angle > 140.):
                    yield self.compact_right_route(before)
                for configuration in articulated:
                    if configuration in COMPACT_LEFT_INNER_SWEEPS:
                        for seating, slide in ((.018, (.009, 0.)),
                                               (.014, (.009, -.020)),
                                               (.014, (.009, 0.)),
                                               (.020, (.019, 0.)),
                                               (.016, (.018, -.008)),
                                               (.010, (.023, .020)),
                                               (.008, (.019, .025)),
                                               (.007, (.023, 0.)),
                                               (.006, (.011, .018)),
                                               (.004, (.011, 0.)), (0., (0., 0.))):
                            _, path, bounds = self.articulated_inner_route(
                                side, flap, configuration, before,
                                compact_entry=True, seating=seating, approach_slide=slide)
                            yield (configuration, (seating, slide)), path, bounds
                        continue
                    if low_left and configuration == LOW_LEFT_INNER_SWEEPS[1]:
                        for crest in ((.006, .004, -9.), (.009, .004, -12.),
                                      (.004, .002, -5.), (0., 0., 0.)):
                            _, path, bounds = self.articulated_inner_route(
                                side, flap, configuration, before, crest=crest)
                            yield (configuration, crest), path, bounds
                        continue
                    variant, path, bounds = self.articulated_inner_route(
                        side, flap, configuration, before)
                    if configuration in COMPACT_RIGHT_INNER_SWEEPS:
                        # If the left wrist is holding a leaf, the direct
                        # approach can pass through its forearm. Step out
                        # first and approach the cavity from the right.
                        current, wrist = self.robot.pose(side)
                        label, (tip, orientation, jaw), ticks = path[0]
                        for seat, slide, radial, lift in (
                            (.006, (-.003, 0.), .007, .003),
                            (.006, (-.003, -.006), .003, .008),
                            (.005, (-.003, .006), .009, .008),
                        ):
                            _, edge_path, edge_bounds = self.articulated_inner_route(
                                side, flap, configuration, before, compact_entry=True,
                                seating=seat, approach_slide=slide)
                            inward, tangent = panel_axes(flap)
                            first = next(i for i, step in enumerate(edge_path) if step[0].endswith(".probe"))
                            for i in range(first, len(edge_path)):
                                phase, (point, attitude, stroke), duration = edge_path[i]
                                weight = np.interp(i-first, (0., 2., 6.), (1., .80, 0.))
                                point = point + weight*(radial*inward + lift*UP + slide[1]*tangent)
                                edge_path[i] = phase, (point, attitude, stroke), duration
                            stage = (.045, .040, .092)
                            staging = (flap+".stage", (current+stage, wrist, self.current_jaw(side)), 120)
                            align = (label, (tip-.025*UP, orientation, jaw), ticks)
                            yield ((variant, seat, slide, radial, lift),
                                   [staging, align, *edge_path[1:]], [{}, *edge_bounds])
                        for stage, rise in (((.045, .040, .092), -.025),
                                            ((.045, 0., .135), -.025),
                                            ((.045, -.040, .092), -.025),
                                            ((.085, .040, .092), 0.)):
                            staging = (flap+".stage", (current+stage, wrist, self.current_jaw(side)), 120)
                            align = (label, (tip+rise*UP, orientation, jaw), ticks)
                            yield (variant, stage, rise), [staging, align, *path[1:]], [{}, *bounds]
                    yield variant, path, bounds
            for configuration in (
                (-.24, .16, -20., .28, .012, .020, "U"),
                (-.18, .16, -34., -.35, .013, .016, "U"),
                (-.42, .24, -18., .40, .016, .014, "U"),
                (-.12, .30, 15., -.38, .012, .017, "D"),
                (.25, .14, 25., -.45, .014, .016, "U"),
                (.30, -1.22, -35., -.34, .015, .014, "U", .014, -.010, 1.),
                (.30, -1.38, -12., .20, .013, .012, "D", .012, .012, 1.),
                (.50, -1.62, 30., -.30, .012, .022, "U", .016, -.015, 1.),
            ):
                yield self.inner_route(side, flap, configuration, seam=bool(pressed))
        def recover(angle):
            # A shallow lift can be retried once it has returned to the
            # entry plane. Keep the entire observed fall in the park check.
            if pressed:
                return False
            if angle is None:
                angle = self.carton.shallow_inner_angle(flap)
            if angle is None or angle >= 85.:
                return False
            if abs(angle-before) > 5.:
                if not self.park(side, start_leaf=flap, leaf_range=(-6., angle+8.)):
                    return False
                self.robot.wait(160, flap+".retry.observe")
            shallow = self.carton.shallow_inner_angle(flap)
            return shallow is not None and abs(shallow-before) <= 5.

        attempted_entries = set()
        for config, route, intervals in routes():
            entry = (config[0] if len(config) == 3 and
                     config[0] in COMPACT_RIGHT_INNER_SWEEPS else config)
            if entry in attempted_entries:
                continue
            split = None
            plan, _ = self.select(flap, side, [(config, route, intervals)], panels)
            if (plan is None and pressed and len(config) == 2
                    and config[0] in COMPACT_LEFT_INNER_SWEEPS):
                # Hold the depressed leaf until the other wrist has cleared
                # the seam. The press wrist can then park before the crest.
                split = next(i for i, segment in enumerate(route)
                             if segment[0].endswith(".sweep")) + 2
                plan, _ = self.select(flap, side, [(config, route[:split], intervals[:split])], panels)
            if plan is None:
                continue
            attempted_entries.add(entry)
            end = next(i for i, p in enumerate(plan) if p[0].endswith(".sweep"))
            self.attempts.manipulated.add(flap)
            self.robot.execute_planned(plan[:end])
            following = self.attempts.follows(flap, side, before)
            if not following:
                shallow = self.carton.shallow_inner_angle(flap)
                if shallow is not None and shallow >= 25. and shallow-before >= 12.:
                    following = True
                    self.attempts.record(flap, side, "probe", "following",
                                         before_deg=before, after_deg=shallow)
                elif (low_left or self.carton.inner_depth < .12) and (
                        shallow is None or shallow - before >= 12.):
                    # The wrist can occlude the 30-degree waypoint. Use
                    # the next checked waypoint to see the leaf. In the
                    # narrow seam, a press wrist can also obstruct that view.
                    # With only the head view, the wrist can occlude a
                    # compact leaf until it reaches the far side of vertical.
                    extra = 6 if pressed and self.carton.inner_depth < .12 else 1
                    limit = min(len(plan), end + extra)
                    while not following and end < limit:
                        self.robot.execute_planned(plan[end:end+1])
                        end += 1
                        following = self.attempts.follows(flap, side, before)
                        if not following and self.carton.angle(flap) is not None:
                            break
            if following:
                self.robot.execute_planned(plan[end:])
                if split is not None:
                    if not self.park(pressed, start_leaf=other_flap):
                        return False
                    compact_handoff = self.select(
                        flap, side, [(config, route[split:], intervals[split:])], self.panels())[0]
                    if compact_handoff is None:
                        return False
                    self.robot.execute_planned(compact_handoff)
                angle = self.carton.angle(flap)
                self.attempts.record(flap, side, "opening", "visible" if angle is not None else "unknown",
                                     angle_deg=angle)
                if angle is not None and angle >= 140.:
                    return self.release(side, flap, route, intervals)
            else:
                angle = self.carton.angle(flap)
            shallow = self.carton.shallow_inner_angle(flap)
            if shallow is None or abs(shallow-before) > 5.:
                if not recover(angle):
                    return False
            panels = self.panels()
            if pressed:
                depression = self.carton.shallow_inner_angle(other_flap)
                if depression is None or depression > -17.:
                    return False
                panels = [dict(p, angle=(depression-4., depression+5.)) if p["name"] == other_flap
                          else p for p in panels]
        return False

    def press(self, side, flap):
        """Make room for the other blade by depressing the visible inner leaf."""
        hinge = self.carton.hinge_position(flap)
        inward, tangent = panel_axes(flap)
        width, depth = self.carton.panel_dimensions(flap)
        before = self.carton.shallow_inner_angle(flap)
        if before is None or abs(before) > 12.:
            return None
        panels = self.panels()
        def routes():
            for config in (HINGE_PRESS + (SEAM_PRESS["r"],) if side == "r" else ()):
                entry, change, radius, lateral, edge, jaw, load, rise = config
                wrist = Rotation.from_rotvec(entry)
                def position(angle, lift=0.):
                    rot = Rotation.from_rotvec(np.clip(-angle/25., 0., 1.)*np.array(change))*wrist
                    point = (leaf_point(hinge, inward, angle, radius*depth, load)
                             + lateral*width*tangent + lift*UP)
                    return blade_goal(side, "U", point, rot, jaw, (0., 0., edge))

                route = [(flap+".press.align", position(before, rise), 210),
                         (flap+".press.lower", position(before, .025), 116)]
                intervals = [{flap: (before-4., before+6.)}]*2
                for height, lower, upper in ((.018, -14., 4.), (.012, -19., -5.),
                                             (.006, -25., -11.)):
                    route.append((flap+".press.depress", position(before, height), 20))
                    intervals.append({flap: (lower+before, upper+before)})
                for angle in (before, -5., -10., -15., -20., -25.):
                    route.append((flap+".press.depress", position(angle), 60))
                    intervals.append({flap: (angle-6., min(before+6., angle+10.))})
                yield config, route, intervals
            for yaw, pitch, roll, lateral, edge in (
                (.09, -.24, -80., -.29, .024), (.01, -.39, -92., .29, .024),
                (-.11, -.52, -71., -.38, .025), (.20, -.22, -64., .26, .023),
                (.50, -.65, 0., -.60, 0.), (.72, -.58, -15., -.45, 0.),
                (-.22, -.75, -12., -.43, 0.), (.33, -.40, 22., -.65, 0.),
            ):
                wrist = wrist_frame(inward + yaw*FORWARD + pitch*UP, FORWARD, inward[0]*roll)
                def goal(angle, lift):
                    point = (leaf_point(hinge, inward, angle, depth-.017, .006)
                             + lateral*width*tangent + lift*UP)
                    return blade_goal(side, "U", point, wrist, offset=(-.003, 0., edge))
                route = [(flap+".press.align", goal(before, .145), 260),
                         (flap+".press.lower", goal(before, .022), 160)]
                intervals = [{flap: (before-4., before+4.)}]*len(route)
                for a in (before, -5., -10., -15., -20., -25.):
                    route.append((flap+".press.depress", goal(a, -.004), 80))
                    intervals.append({flap: (a-6., min(6., a+10.))})
                yield (yaw, pitch, roll, lateral, edge), route, intervals
        plan, _ = self.select(flap, side, routes(), panels)
        if plan is None:
            return None
        self.attempts.manipulated.add(flap)
        self.robot.execute_planned(plan[:2])
        angle = None
        for waypoint in plan[2:]:
            self.robot.execute_planned([waypoint])
            angle = self.carton.shallow_inner_angle(flap)
            if angle is not None and angle < -18. and before-angle > 15.:
                break
        ok = angle is not None and angle < -17. and before-angle > 15.
        self.attempts.record(flap, side, "press", "depressed" if ok else "unconfirmed",
                             before_deg=before, after_deg=angle)
        return angle if ok else None


def main(robot: CheckedRobotActions, carton: VisualCartonFeedback, params, *,
         attempts: Attempts | None = None) -> bool:
    """Open the carton from its observed hinges with the F1 trunk locked."""
    if attempts is None:
        raise ValueError("F1 requires --attempts for onboard RGB-D feedback")
    opening = Opening(robot, carton, attempts)
    front, back = FLAPS[:2]
    if not opening.open_outer("l", front):
        return False
    compact = carton.panel_dimensions(back)[1] < .12
    side = "r"
    if compact:
        if "l" in attempts.support:
            opening.free_support("l")
        if "l" not in attempts.support and opening.park("l"):
            side = "l"
    if not opening.open_outer(side, back):
        # A flagged wrist-camera calibration can leave the compact rear
        # panel occluded on the nominal hand. Re-use the free wrist with its
        # checked compact rear route before declaring the carton unreachable.
        alternate = "r" if side == "l" else "l"
        if (not compact or alternate in attempts.support
                or not opening.park(side) or not opening.open_outer(alternate, back)):
            return False
        side = alternate
    seam = carton.dimensions[0] - 2 * carton.inner_depth
    if seam < .020:
        for side in tuple(attempts.support):
            if not opening.free_support(side):
                return False
        if side == "l" and not opening.park("l"):
            return False
        for press_side, lift_side, leaf, target in (("r", "l", FLAPS[3], FLAPS[2]),
                                                   ("l", "r", FLAPS[2], FLAPS[3])):
            if press_side in attempts.support or lift_side in attempts.support:
                continue
            depressed = opening.press(press_side, leaf)
            if depressed is not None:
                if not opening.open_inner(lift_side, target, pressed=press_side, depressed=depressed):
                    return False
                if not opening.park(press_side, start_leaf=leaf):
                    return False
                robot.wait(72, leaf + ".press.settle")
                return opening.open_inner(press_side, leaf) and opening.verify_open()
        return False
    if "l" in attempts.support and "r" not in attempts.support:
        opening.free_support("l")
    order = [("l", FLAPS[2]), ("r", FLAPS[3])]
    # Open the free wrist's leaf first. It can then take over the
    # outer support from its partner if its own leaf stays open.
    order.sort(key=lambda pair: pair[0] in attempts.support)
    for side, flap in order:
        other = "r" if side == "l" else "l"
        if side in attempts.support and other in attempts.support:
            if not opening.free_support(side) and not opening.free_support(other):
                return False
        if side in attempts.support and not opening.transfer(side, other):
            if not opening.open_inner(other, flap):
                return False
            continue
        if opening.open_inner(side, flap):
            continue
        if (flap in attempts.manipulated or other in attempts.support
                or not opening.open_inner(other, flap)):
            return False
    return opening.verify_open()

