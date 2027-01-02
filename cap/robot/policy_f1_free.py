"""Dual-arm stabilization with a moving, visually measured carton frame.

Keep the proven F1 arc generators in carton coordinates. Convert their goals,
wrist frames and swept panel bounds together at the checked robot interface.
"""
from itertools import chain

import numpy as np
from scipy.spatial.transform import Rotation

from .clearance import split_panel_interval
from .policy_f1 import (
    COMPACT_LEFT_INNER_SWEEPS,
    COMPACT_REAR_LEFT_SWEEPS,
    OUTER_SWEEPS,
    Opening,
    UP,
    FORWARD,
    FLAPS,
    INNER_SWEEPS,
    LOW_LEFT_INNER_SWEEPS,
    MIN_PRESSED_EDGE_DROP,
    RIGHT_CAVITY_SWEEPS,
    wrist_frame,
    blade_goal,
    blade_offset,
)
from .attempts import Attempts
from .flap_vision import BOARD_THICKNESS
from .interface import ReachabilityError


LEFT_INNER_ENTRY_WRISTS = (
    (-0.468, 2.386, 1.758),
    (-0.421, 2.366, 1.813),
    (-0.509, 2.371, 1.920),
    (-0.498, 2.400, 1.745),
    (-0.5326, 2.4312, 1.67085),
)
REPOSITION_CENTER_M = (.68, .24)
REPOSITION_YAW_RAD = 0.


class CartonFrame:
    """Expose local hinges and measured angles to the F1 trajectory generators."""

    def __init__(self, visual):
        self.visual = visual
        self.edge_view = None
        self.dimensions = visual.dimensions
        self.inner_depth = visual.inner_depth
        self.panel_dimensions = visual.panel_dimensions
        self.shallow_inner_angle = visual.shallow_inner_angle
        self.inner_edge_angle = visual.inner_edge_angle

    def angle(self, flap):
        angle = self.visual.angle(flap)
        if (
            angle is None
            and flap in FLAPS[2:]
            and (self.edge_view == flap
                 or all(view["flagged"] for view in self.visual.consistency.values()))
        ):
            return self.visual.inner_edge_angle(flap)
        return angle

    @property
    def origin(self):
        return np.array([*self.visual.center, 0.0])

    @property
    def rotation(self):
        return Rotation.from_euler("z", self.visual.yaw)

    def hinge_position(self, flap):
        return self.rotation.inv().apply(self.visual.hinge_position(flap) - self.origin)


class LocalArms:
    """Transform all goals and obstacles once, before robot IK and swept checks."""

    def __init__(self, robot, frame):
        self.frame = frame
        self.robot = robot
        self.wait = robot.wait
        self.parameters = robot.parameters
        self.joint_positions = robot.joint_positions
        self.execute_planned = robot.execute_planned

    def pose(self, side):
        p, r = self.robot.pose(side)
        inv = self.frame.rotation.inv()
        return inv.apply(p - self.frame.origin), inv * r

    def world_pose(self, side):
        return self.robot.pose(side)

    def move(self, label, goals, duration):
        rotation, origin = self.frame.rotation, self.frame.origin
        world = {side: (origin + rotation.apply(point), rotation * wrist, jaw)
                 for side, (point, wrist, jaw) in goals.items()}
        return self.robot.move(label, world, duration)

    def preflight_sequence(self, checkpoints, obstacles, **options):
        rot, origin = self.frame.rotation, self.frame.origin

        def world_goal(goal):
            p, r, jaw = goal
            return origin + rot.apply(p), rot * r, jaw

        def world_panels(index):
            panels = obstacles(index) if callable(obstacles) else obstacles
            return [
                dict(ob, hinge=origin + rot.apply(ob["hinge"]), yaw=self.frame.visual.yaw)
                for ob in panels
            ]

        goals = [
            (phase, side, {s: world_goal(goal[s]) for s in "lr"}
             if side == "lr" else world_goal(goal), ticks)
            for phase, side, goal, ticks in checkpoints
        ]
        # The TCP can rise while a rolling wrist sweeps a claw down.
        # Include both blades in tabletop clearance across every segment.
        preflight = self.robot.preflight_sequence
        if goals and goals[0][0] == "transfer.withdraw":
            options.setdefault("table_z", self.frame.visual.table_z + .002)
        elif opening_preflight := getattr(self.robot, "preflight_opening_sequence", None):
            options.setdefault("table_z", self.frame.visual.table_z + .002)
            preflight = opening_preflight
        return preflight(goals, world_panels, **options)


class StabilizedOpening(Opening):
    def __init__(self, robot, visual, attempts):
        frame = CartonFrame(visual)
        arms = LocalArms(robot, frame)
        # Release tests read measured wrist poses as well as flap angles.
        # Keep both the saved poses and the recovery goals in this same frame.
        local = Attempts(arms, frame, attempts.emit)
        local.support = attempts.support
        local.stable_angles = attempts.stable_angles
        local.manipulated = attempts.manipulated
        super().__init__(arms, frame, local)
        self.world_robot = robot
        self.braces = {}
        self.brace_frames = {}
        self.sidewall_braces = set()
        self.retry = False
        self.tried_outer_routes = {}
        self.initial_frame = frame.origin, visual.yaw
        self.moving_rim = False
        self.tried_inner_routes = set()
        self.probe_retreat_blocked = False
        self.reposition_stuck = False
        self.repositioned = False
        self.reposition_ready = {
            side: (frame.origin + frame.rotation.apply(p), frame.rotation * r)
            for side, (p, r) in self.ready.items()
        }


    @property
    def tall_carton(self):
        return self.carton.dimensions[2] >= 0.25

    @property
    def short_panel(self):
        # Allow for rim thickness and depth noise near the short-arc transition.
        return self.carton.inner_depth < .125

    def retrack(self, flap, side, reason, *, max_step_m=None):
        pair = (self.moving_rim or reason == "reposition") and all(
            leaf in self.attempts.stable_angles for leaf in FLAPS[:2]
        )
        # With the outer pair open, a loaded wrist can hide the far wall.
        # A seated stop only travels a few millimetres into the rim, even
        # on a low box. Keep the last RGB-D fit on a larger wall jump.
        if flap in FLAPS[2:] and self.braces:
            if reason == "before_open":
                limit = min(.25*self.carton.inner_depth, 2 * BOARD_THICKNESS)
                max_step_m = limit if max_step_m is None else min(limit, max_step_m)
            elif self.tall_carton:
                limit = .25*self.carton.inner_depth
                max_step_m = limit if max_step_m is None else min(limit, max_step_m)
        observation = self.carton.visual.refresh_pose(
            open_pair=pair, max_step_m=max_step_m,
            closed_lid=reason == "reposition" and not self.attempts.manipulated,
        )
        self.attempts.record(
            flap,
            side,
            "retrack",
            "updated" if observation["updated"] else "held",
            reason=reason,
            **observation
        )
        return observation

    def reposition_plan(self, start, end, panels, contact_z, standoff, roll, pitch=.20, station=0.,
                        *, mid_cycle=False, skewed=False, transit=None):
        """Build a paired approach, planar cradle stroke, and outboard retreat."""
        visual = self.carton.visual
        length, width, height = self.carton.dimensions
        checkpoints, obstacle_sets = [], []
        pad = .002
        panel_radii = (
            np.linalg.norm(panel["hinge"][:2]) + np.hypot(panel["half_width"], panel["depth"])
            for panel in panels
        )
        radius = max(np.hypot(length, width) / 2, max(panel_radii, default=0.))
        if (skewed or mid_cycle or visual.table_z + height - contact_z < .075
                or (self.tall_carton and abs(start[2]) > np.deg2rad(8.5))):
            # The far forearm passes obliquely over the front corner. Cover
            # the full observed arc with short intervals so the empty space
            # beyond the hinge is not filled by a single swept rectangle.
            panels = [box for panel in panels
                      for box in split_panel_interval(panel, max_step_deg=2.)]

        def obstacles(pose, padding):
            center = np.r_[pose[:2], 0.]
            rotation = Rotation.from_euler("z", pose[2])
            result = [
                dict(panel, hinge=center + rotation.apply(panel["hinge"]),
                     yaw=pose[2], padding=padding)
                for panel in panels
            ]
            axes = rotation.as_matrix()
            for side, sign, wall in (("l", -1, "LeftWall"), ("r", 1, "RightWall")):
                local = [sign * (length - BOARD_THICKNESS) / 2, 0., visual.table_z + height / 2]
                allowed = [f"{side.upper()}_{blade}_Claw_Link" for blade in "UD"]
                result.append(dict(name=wall, allowed_links=allowed, padding=padding,
                                   box=(center + rotation.apply(local), axes,
                                        np.array([BOARD_THICKNESS / 2, width / 2, height / 2]))))
            for sign, wall in ((-1, "FrontWall"), (1, "BackWall")):
                local = [0., sign * (width - BOARD_THICKNESS) / 2, visual.table_z + height / 2]
                result.append(dict(name=wall, padding=padding,
                                   box=(center + rotation.apply(local), axes,
                                        np.array([length / 2, BOARD_THICKNESS / 2, height / 2]))))
            return result

        # The crossing, lowering and seating steps share one stationary
        # carton. Build each set of bounds just once per candidate, and
        # only when the planner reaches that part of the trajectory.
        bounds = {}

        def obstacles_at(index):
            pose, padding = obstacle_sets[index]
            key = (*pose, padding)
            if key not in bounds:
                bounds[key] = obstacles(pose, padding)
            return bounds[key]

        prior = start
        near = "l" if start[2] > 0. else "r"

        def cradle_goal(side, sign, pose, phase, spacing):
            # A skewed carton puts one wrist against its roll limit and
            # sends the other elbow over the lid. Approach the near wall
            # obliquely and turn the far wrist high outside the carton.
            if side == near:
                along, tilt, cant, gap = .045, .05, 76., .0505
            elif side == "r":
                along, tilt, cant, gap = .04, .22, 86., .040
            else:
                along, tilt, cant, gap = 0., .19, 90., .040
            if phase in ("approach", "lift") and side != near:
                wrist = wrist_frame(np.array([-sign, 0., .17]), FORWARD, sign*94.)
                x, y = REPOSITION_CENTER_M
                return blade_goal(side, "U", [x+sign*.347, y-.10, visual.table_z+.475], wrist)
            if phase in ("approach", "lower", "release", "lift"):
                spacing = gap
            # Raise the cradle contact so link 5 clears the front lid on
            # both sides during the turn, including the final pinch.
            local = [sign*(length/2+spacing), along*width, contact_z + .040]
            point = np.r_[pose[:2], 0.] + Rotation.from_euler("z", pose[2]).apply(local)
            if phase == "lift":
                # Reacquire the approach orientation outside the sidewall
                # before returning to ready. A direct roll dips below the table.
                tip, _, jaw = checkpoints[-1][2][side]
                return tip + [sign*.10, .04, .105], checkpoints[0][2][side][1], jaw
            if phase == "approach":
                point += [sign*.08, 0., .13]
            wrist = wrist_frame(np.array([-sign, 0., tilt]), FORWARD, sign*cant)
            heading = pose[2] * (.72 if side == near else 1.)
            return blade_goal(side, "U", point, Rotation.from_euler("z", heading) * wrist)

        def waypoint(phase, pose, spacing, lift, ticks, goals=None):
            nonlocal prior
            rotation = Rotation.from_euler("z", pose[2])
            origin = np.r_[pose[:2], 0.]
            if goals is None:
                goals = {}
                for side, sign in (("l", -1), ("r", 1)):
                    if skewed:
                        goals[side] = cradle_goal(side, sign, pose, phase, spacing)
                        continue
                    wrist = wrist_frame(np.array([-sign, 0., pitch]), FORWARD, sign * roll)
                    point = [sign * (length / 2 + spacing), station * width, contact_z + lift]
                    goals[side] = blade_goal(side, "U", origin + rotation.apply(point), rotation * wrist)
            travel = np.linalg.norm(pose[:2] - prior[:2]) + radius * abs(pose[2] - prior[2])
            # Enclose the expected carton and flap sweep about the midpoint
            # of this planar segment, including the furthest flap corner.
            obstacle_sets.append(((prior + pose) / 2, pad + travel / 2))
            checkpoints.append(("reposition." + phase, "lr", goals, ticks))
            prior = pose

        rise = max(.085, visual.table_z + height + .075 - contact_z)
        if transit is None:
            waypoint("approach", start, standoff, rise, 240)
        waypoint("lower", start, standoff, 0., 144)
        waypoint("seat", start, .004, 0., 88)
        waypoint("pinch", start, -.005, 0., 96)
        travel = (np.linalg.norm(end[:2] - start[:2])
                  + length / 2 * abs(end[2] - start[2]))
        stations = max(2, int(np.ceil(travel / .004)))
        for fraction in np.linspace(0., 1., stations + 1)[1:]:
            waypoint("slide", start + fraction * (end - start), -.005, 0., 24)
        waypoint("release", end, standoff, 0., 112)
        if transit is None:
            waypoint("lift", end, standoff, rise, 144)
        current = {side: (*self.world_robot.pose(side), 0.) for side in "lr"}
        # After opening the outer leaves, the measured withdrawal pose is
        # a useful return goal. The normal park can then use the new frame.
        return_to_start = not mid_cycle or transit is not None
        ready = (current if return_to_start
                 else {side: (*self.reposition_ready[side], 0.) for side in "lr"})
        waypoint("park", end, standoff, rise, 240, goals=ready)

        if transit is not None:
            def crossing(phase, parked, lowered, fractions):
                # Spread the flange roll over the crossing while the hands
                # are high. The forward bow keeps the elbows from folding
                # back toward the torso on the way to the sidewalls.
                steps = []
                for fraction in fractions:
                    goals = {}
                    for side in "lr":
                        p, wrist, jaw = parked[side]
                        end_p, end_wrist, end_jaw = lowered[side]
                        out, forward, up = transit
                        bow = np.array([out if side == "r" else -out, forward, up])
                        point = p + fraction * (end_p - p) + np.sin(np.pi * fraction) * bow
                        rotation = (wrist.inv() * end_wrist).as_rotvec()
                        goals[side] = (point, wrist * Rotation.from_rotvec(fraction * rotation),
                                       jaw + fraction * (end_jaw - jaw))
                    steps.append(("reposition." + phase, "lr", goals, 84))
                return steps

            fractions = np.linspace(0., 1., 7)[1:-1]
            approach = crossing("approach", current, checkpoints[0][2], fractions)
            lift = crossing("lift", ready, checkpoints[-2][2], fractions[::-1])
            checkpoints = approach + checkpoints[:-1] + lift + checkpoints[-1:]
            obstacle_sets = (
                [obstacle_sets[0]] * len(approach) + obstacle_sets[:-1]
                + [obstacle_sets[-1]] * (len(lift) + 1)
            )
        def checked():
            return self.world_robot.preflight_sequence(
                checkpoints, obstacles_at, table_z=visual.table_z + .002,
                return_to_start=return_to_start,
            )

        try:
            return checked()
        except ReachabilityError as exc:
            if transit is not None or skewed or (exc.details or {}).get("phase") not in (
                    "reposition.approach", "reposition.park"):
                raise
        # Retain the checked outboard crossing for the upright posture.
        for index in (0, -2):
            phase, arms, goals, ticks = checkpoints[index]
            outside = {s: (p + [.10 if s == "r" else -.10, -.10, .10], r, jaw)
                       for s, (p, r, jaw) in goals.items()}
            checkpoints[index] = phase, arms, outside, ticks
        return checked()

    def reposition_carton(self, *, mid_cycle=False):
        if mid_cycle and self.reposition_stuck:
            return
        visual = self.carton.visual
        target = np.array([*REPOSITION_CENTER_M, REPOSITION_YAW_RAD])
        flap = FLAPS[2 if mid_cycle else 0]
        stage = "mid_cycle" if mid_cycle else "before_open"

        def pose():
            return np.array([*visual.center, visual.yaw])

        def error(frame):
            return dict(center_xy_m=frame[:2].tolist(), yaw_deg=float(np.degrees(frame[2])),
                        xy_error_mm=float(1000 * np.linalg.norm(frame[:2] - target[:2])),
                        yaw_error_deg=float(np.degrees(abs(frame[2] - target[2]))))

        def record(result, before, after, **fields):
            self.attempts.record(flap, "lr", "reposition", result, stage=stage,
                                 before=error(before), after=error(after), **fields)

        before = pose()
        trigger_xy, trigger_yaw = .020, 8.5
        if mid_cycle:
            # The compact opening sequence can tolerate the turn produced
            # by its outer leaves on cartons that start in the work area.
            trigger_xy = .032
            trigger_yaw = 9. if not self.short_panel else 12.
            if self.carton.dimensions[0] - 2 * self.carton.inner_depth < .020:
                trigger_yaw = 8.5
            elif not self.tall_carton and not self.short_panel:
                # The shallow pickup tracks the exposed seam in the local
                # frame. Budget the turn at the ends of that seam, so a
                # small rear-release twist need not move an open carton.
                span, _ = self.carton.panel_dimensions(flap)
                trigger_yaw = min(12., np.degrees(trigger_xy / span))
            if self.repositioned:
                # Correct motion from the outer sweeps before a shallow
                # inner probe depends on the location of the free edge.
                trigger_xy, trigger_yaw = .015, 5.
        if (np.linalg.norm(before[:2] - target[:2]) <= trigger_xy
                and abs(before[2] - target[2]) <= np.deg2rad(trigger_yaw)):
            if not mid_cycle:
                record("skipped", before, before)
            return
        if self.braces or self.attempts.support:
            record("busy", before, before)
            return

        height = self.carton.dimensions[2]
        contact = visual.table_z + max(.088, min(.42 * height, height - .055))
        for pass_index in range(1, (1 if mid_cycle else 3) + 1):
            before = pose()
            dist = np.linalg.norm(target[:2] - before[:2])
            if dist <= .008 and abs(before[2] - target[2]) <= np.deg2rad(2.2):
                break
            shift = target[:2] - before[:2]
            shift *= .065 / max(.065, dist)
            turn = target[2] - before[2]
            # Compensate for the measured residual turn only after a
            # verified slide. Small corrections lose travel to pad compliance.
            if pass_index > 1:
                turn += np.clip(.5 * turn, -np.deg2rad(1.5), np.deg2rad(1.5))
            turn = np.clip(turn, -np.deg2rad(20.), np.deg2rad(20.))
            correction = np.r_[shift, turn]
            # On a small initial error, test for a stuck carton with a
            # short stroke before commanding a larger displacement.
            scale = .4 if not mid_cycle and pass_index == 1 and dist < .037 else 1.
            rejection = None
            panels = self.panels()
            skewed = self.tall_carton and abs(before[2]) > np.deg2rad(8.5)
            cradle_variants = (
                (scale, .024, .047, 94., .17, 0., (0., .045, .035)),
                (scale, .036, .047, 76., .08, 0., (.035, .035, .020)),
                (scale, .032, .047, 85., .12, 0., (.065, .065, .045)),
                (scale, .040, .055, 90., 0., 0., (-.035, .065, .040)),
                (scale, 0., .047, 94., .08, 0., (0., .135, -.020)),
            )
            if height - (contact - visual.table_z) < .075:
                # Preserve space between the blades and the compact lid.
                cradle_variants = (
                    (scale, 0., .047, 94., .08, 0., (0., .045, .035)),
                    (scale, -.006, .047, 94., .05, 0., (0., .045, .035)),
                    (scale, 0., .047, 94., .08, 0., (0., .135, -.020)),
                    (scale, -.010, .047, 94., 0., 0., (0., .135, -.020)),
                    (scale, .007, .047, 85., .08, 0., (.035, .065, .035)),
                    (scale * .5, .003, .047, 76., .08, 0., (.035, .065, .035)),
                    *cradle_variants,
                )
            if skewed:
                # On the tall lid keep the forearms forward of the
                # raised hinges and lift the housing at the sidewalls.
                cradle_variants += ((scale, .046, .047, 75., 0., -.12, (0., .135, -.020)),)
            variants = (
                *cradle_variants,
                (scale, 0., .047, 94., .17, 0., None),
                (scale, .012, .037, 94., .17, 0., None),
                (scale, .006, .038, 96., .14, .075, None),
                (scale, .002, .036, 90., .14, .075, None),
                (scale, -.002, .035, 94., .13, -.075, None),
                (scale * .5, .024, .047, 94., .17, 0., (0., .045, .035)),
            )
            if skewed:
                variants += ((scale, 0., .047, 94., .17, 0., None),)
            for index, (length_scale, z_offset, standoff, roll, pitch, station, transit) in enumerate(variants):
                end = before + length_scale * correction
                try:
                    plan, quality = self.reposition_plan(
                        before, end, panels, contact + z_offset, standoff, roll, pitch, station,
                        mid_cycle=mid_cycle, skewed=skewed and index == len(variants)-1, transit=transit,
                    )
                except ReachabilityError as exc:
                    rejection = exc.details or {"message": str(exc)}
                    continue
                break
            else:
                record("unreachable", before, before, pass_index=pass_index, rejected_goal=rejection,
                       panel_angles_deg={panel["name"]: panel["angle"] for panel in panels})
                return

            pinch_end = next(i + 1 for i, step in enumerate(plan) if step[0] == "reposition.pinch")
            release = next(i for i, step in enumerate(plan) if step[0] == "reposition.release")
            self.robot.execute_planned(plan[:pinch_end])
            self.attempts.record(flap, "lr", "reposition_contact", "seated", stage=stage,
                                 pass_index=pass_index)
            self.robot.execute_planned(plan[pinch_end:release])
            self.attempts.record(flap, "lr", "reposition_contact", "end_of_slide", stage=stage,
                                 pass_index=pass_index)
            self.robot.execute_planned(plan[release:])
            self.robot.wait(72, "reposition.settle")
            observation = self.retrack(flap, "lr", "reposition", max_step_m=.12)
            if mid_cycle:
                # With both lids open, one depth frame can lose a wall
                # behind the returning wrist. Hold still and require the
                # same full pose fit before either hand can brace again.
                for _ in range(3):
                    if observation["updated"]:
                        break
                    self.robot.wait(24, "reposition.observe")
                    observation = self.retrack(flap, "lr", "reposition", max_step_m=.12)
            after = pose()
            fields = dict(pass_index=pass_index, target=error(end),
                          min_preflight_clearance_mm=1000 * quality[3])
            if not observation["updated"]:
                record("unverified", before, after, **fields)
                # The previous frame is unsafe for a brace after a slide.
                return False
            if (np.linalg.norm(after[:2] - before[:2]) < .003
                    and abs(after[2] - before[2]) < np.deg2rad(1.)):
                self.reposition_stuck = pass_index == 1 and not mid_cycle
                record("unchanged", before, after, **fields)
                return
            self.initial_frame = self.carton.origin, visual.yaw
            if mid_cycle:
                inv = self.carton.rotation.inv()
                self.ready = {side: (inv.apply(p - self.carton.origin), inv * wrist)
                              for side, (p, wrist) in self.reposition_ready.items()}
            else:
                self.ready = {side: self.robot.pose(side) for side in "lr"}
            self.repositioned = True
            record("moved", before, after, **fields)

    def probe_follows(self, flap, side, before):
        if super().probe_follows(flap, side, before):
            return True
        # Keep the brace and probe geometry in place while the wrist and
        # rendered depth settle. A replay sample at this tick can be stale.
        self.robot.wait(24, flap + ".probe.observe")
        if super().probe_follows(flap, side, before):
            return True
        return self.attempts.follows(flap, side, before, observe=self.carton.visual.probe_angle)

    def retreat_probe(self, flap, side, bands):
        """Park the opening arm before allowing the opposite brace to move."""
        outer = flap in FLAPS[:2]
        low, resting_limit = (-4., 28.) if outer else (-6., 5.)
        observed = self.carton.visual.probe_angle(flap)
        high = max(bands[flap][1] + 10., (observed or resting_limit) + 6.)
        parked = self.park(side, start_leaf=flap, leaf_range=(low, high))
        self.probe_retreat_blocked = not parked
        self.attempts.record(flap, side, "probe_retreat", "parked" if parked else "blocked")
        if not parked:
            return False
        self.robot.wait(780 if outer else 120, flap + ".return")
        self.retrack(flap, side, "probe_retreat")
        resting = self.carton.angle(flap) if outer else self.carton.shallow_inner_angle(flap)
        return resting is not None and low <= resting <= resting_limit

    def recover_outer_probe(self, flap, side, band):
        return self.retreat_probe(flap, side, band)

    def sidewall_routes(self, flap, side):
        """Brace below the rim with the leading blade of the outboard wrist."""
        length, width, height = self.carton.dimensions
        sign = 1. if side == "r" else -1.
        rim = self.carton.visual.table_z + height
        front = flap == FLAPS[0]
        # A rear stop opposes the sweep's turn about the carton center.
        stations = (-.44, -.30, -.20) if front else (.65, .44, .20, -.65, -.44, -.20)
        for station in stations:
            x, y = sign * length/2, station*width/2
            for depth in (.019, .026, .013):
                for roll in (78., 65., 90.):
                    pitch = .14 if front else 0.
                    wrist = wrist_frame(np.array([-sign, 0., pitch]), FORWARD, sign*roll)
                    lead = .030 * pitch
                    route = [
                        (flap+".brace."+phase,
                         blade_goal(side, "U", [x+sign*(dx+lead), y, rim-depth+dz], wrist, .012), ticks)
                        for phase, dx, dz, ticks in (
                            ("approach", .023, .093, 220), ("lower", .023, 0., 130),
                            ("seat", .007, 0., 84), ("load", -.001, 0., 92))
                    ]
                    yield (x, y, "sidewall", roll, depth), route, None

    def brace_routes(self, flap, side):
        i = FLAPS.index(flap)
        length, width, height = self.carton.dimensions
        # With a skewed rim the top stop can trap the opposite inner
        # leaf against the housing as the carton turns during opening.
        # A repeated rear pickup can rotate an initially square carton.
        # Keep the housing outside if either observed rim is skewed.
        rim_skew = max(abs(np.sin(yaw)) for yaw in (self.initial_frame[1], self.carton.visual.yaw))*width/2
        # A sidewall stop only resists outward motion. On wide boxes
        # a shallow left pickup pulls the box away from that stop. Try
        # the checked downward rim load first to maintain table friction.
        wide_inner = i == 2 and not self.tall_carton and not self.short_panel
        if self.tall_carton and i == 1 and self.repositioned:
            yield from self.sidewall_routes(flap, side)
        if not self.tall_carton and side == "r" and (
                i == 1 or (i == 2 and not wide_inner and rim_skew > BOARD_THICKNESS)
                or (i == 0 and (self.repositioned or self.reposition_stuck) and width < .28)
                or (i == 2 and width < .28 and (
                    self.reposition_stuck or self.repositioned and self.short_panel))):
            yield from self.sidewall_routes(flap, side)
        sign = 1 if side == "l" else -1
        rim = self.carton.visual.table_z + height
        surface = rim + (0.0135, 0.006, 0.006, 0.0)[i]
        # The last anchor uses the upper pad. With both neighboring leaves
        # open the housing must face away from the rim. The first two
        # orientations target the left rim, the others target the front.
        if i == 3:
            left, front = -(length / 2 - 0.003), -(width / 2 - 0.003)
            anchors = (
                (left, 0.0, (-0.68779, 2.01772, 1.17196)),
                (left, 0.0, (0.85413, 1.89146, 0.64642)),
                (-0.275 * length, front, (0.03948, 2.37185, 0.67866)),
                (-0.150 * length, front, (0.12140, 2.18834, -0.00866)),
            )
            if rim > 1.0 and not self.repositioned:
                # Seat farther forward on the same rim when the higher
                # work surface brings the two wrist housings close together.
                wrist = anchors[0][2]
                anchors = ((left, -.15 * width, wrist), (left, -.10 * width, wrist), *anchors)
            for x, y, vector in anchors:
                wrist = Rotation.from_rotvec(vector)
                route = [
                    (
                        flap + ".brace." + name,
                        blade_goal(
                            side, "U", [x, y, rim + h], wrist, 0.04, offset=(0.0001, -0.0045, 0.0295)
                        ),
                        ticks,
                    )
                    for name, h, ticks in (
                        ("approach", 0.145, 220),
                        ("lower", 0.04, 124),
                        ("seat", 0.007, 90),
                        ("load", -0.004, 64),
                    )
                ]
                yield (x, y, vector), route, None
            return
        # Lower pad on the back lid, front-left corner, then right rim.
        stations = ((0.105, 0.083, 0.123), (-0.065, -0.045, -0.080), (0.020, -0.010, 0.055))[i]
        load = (-0.003, -.002 if self.moving_rim else -.0006, -0.0012)[i]
        # Separate the brace pads at the rear. This keeps the housing
        # clear of the inner hinge as the moving box loads the lower pad.
        jaw = .024 if self.moving_rim and i == 1 else 0.
        if not self.tall_carton:
            # Raise the housing above the depressed hinge while retaining
            # the calibrated D-pad contact at the same rim point.
            jaw = (.012, .014, .0265 if wide_inner else .020)[i]
            load = (-.008, -.006, -.009)[i]
            if i == 0 and abs(self.carton.visual.yaw) > np.deg2rad(4.):
                # Leave more height below the housing when the short
                # carton turns under the stop. Keep the D pad on the rim.
                jaw = .024 if self.reposition_stuck else .020
            if i == 1:
                stations = (-.076, -.090, -.101)
            if i == 2:
                stations = (.020, -.010, .055)
        rolls = (-65., -72., -56., -78.) if side == "r" else (-75., -65., -56.)
        if wide_inner and self.repositioned and width >= .28:
            # Keep the housing up as the loaded panel springs back.
            rolls = (-56., -65., -72., -78.)
        for station in stations:
            y = station * (width / 0.300)
            for roll in rolls:
                wrist = wrist_frame(np.array([sign, 0.0, 0.0]), FORWARD, sign * roll)
                inset = .007 if not self.tall_carton and i == 2 else .0015
                if wide_inner and self.repositioned:
                    # Load the outer edge of the rim so the housing clears
                    # the opposing inner flap as the stop retracts.
                    inset = .002
                elif wide_inner and rim_skew > BOARD_THICKNESS:
                    # The shallow pickup pulls away from the stop. Stay
                    # on the inner half of the rim while giving the base
                    # room for the hinge to rotate under the loaded pad.
                    inset = .75 * BOARD_THICKNESS
                point = np.array([-sign * (length / 2 - inset), y, surface])

                def pad(h):
                    return blade_goal(
                        side, "D", point + h * UP, wrist, jaw, offset=(0.0, sign * 0.002, 0.0298)
                    )

                route = [
                    (flap + ".brace." + name, pad(h), ticks)
                    for name, h, ticks in (
                        ("approach", 0.090, 200),
                        ("lower", 0.025, 100),
                        ("seat", 0.006, 64),
                        ("load", load, 72),
                    )
                ]
                yield (y, roll), route, None
        if wide_inner and side == "r" and rim_skew > BOARD_THICKNESS:
            yield from self.sidewall_routes(flap, side)

    def stabilize_for(self, flap, brace_side):
        side = brace_side
        if side in self.attempts.support:
            self.free_support(side)
        self.retrack(flap, side, "before_brace")
        if self.tall_carton and flap == FLAPS[1] and ("r", flap) not in self.tried_outer_routes:
            # Front release gives a first measurement of box motion. On a
            # stationary rim retain the shallow approach and closed brace.
            center, yaw = self.initial_frame
            self.moving_rim = (np.linalg.norm(self.carton.origin-center) > .001
                               or abs(self.carton.visual.yaw-yaw) > np.deg2rad(.2))
        if side in self.attempts.support:
            self.attempts.record(flap, side, "brace", "supporting", leaf=self.attempts.support[side])
            return True
        panels = self.panels()
        routes = self.brace_routes(flap, side)
        if flap == FLAPS[3] and not self.tall_carton:
            # The two gripper housings can share the same space above
            # a short cavity. Check the descent before loading the stop.
            routes = list(routes)
            _, arc, _ = self.articulated_inner_route("r", flap, RIGHT_CAVITY_SWEEPS[1], 0.)
            brace = [(p, side, g, t) for p, g, t in routes[0][1]]
            entry = [(p, "r", (pt-.032*FORWARD, wr, j), t) for p, (pt, wr, j), t in arc[:3]]
            try:
                self.robot.preflight_sequence(brace + entry, panels)
            except ReachabilityError as exc:
                info = exc.details or {}
                if info.get("side") == "r" and info.get("obstacle", "").startswith(("L_", "AR10_10_08L")):
                    self.attempts.record(flap, side, "brace", "clear_corridor", rejected_goal=info)
                    return self.park(side)
        plan, label = self.select(flap, side, routes, panels)
        if plan is None:
            self.attempts.record(flap, side, "brace", "unreachable")
            return False
        self.robot.execute_planned(plan)
        self.robot.wait(30, flap + ".brace.settle")
        self.braces[side] = flap
        self.brace_frames[side] = (self.carton.origin, self.carton.visual.yaw)
        if len(label) > 2 and label[2] == "sidewall":
            self.sidewall_braces.add(side)
        if self.short_panel and flap in FLAPS[:2]:
            self.anchor = label[:2]
            self.anchor_world = self.carton.origin + self.carton.rotation.apply([*self.anchor, 0.])
        self.attempts.record(flap, side, "brace", "loaded", anchor=label)
        return True

    def unbrace(self, side):
        if side not in self.braces:
            return True
        flap = self.braces[side]
        tip, wrist = self.robot.pose(side)
        jaw = self.current_jaw(side)

        def routes():
            for rise in (0.115, 0.085, 0.055):
                if side in self.sidewall_braces:
                    out = np.array([.026 if side == "r" else -.026, 0., 0.])
                    yield ("sidewall", rise), [
                        (flap+".unbrace.clear", (tip+out, wrist, jaw), 84),
                        (flap+".unbrace", (tip+out+rise*UP, wrist, jaw), 114),
                    ], None
                    continue
                yield rise, [
                    (flap + ".unbrace", (tip + h * UP, wrist, jaw), t)
                    for h, t in ((0.018, 72), (rise, 112))
                ], None

        panels = self.panels()
        plan, _ = self.select(flap, side, routes(), panels)
        if plan is None:
            # Cover every angle in each observed interval. A single swept
            # rectangle overestimates travel at the hinge under the housing.
            boxes = []
            for panel in panels:
                if (self.short_panel and flap == FLAPS[0]
                        and panel["name"] == FLAPS[1] and panel["angle"] is not None):
                    low, high = panel["angle"]
                    panel = dict(panel, angle=(min(low, -5.), max(high, 16.)))
                # Near a loaded hinge the housing can have less than a
                # millimetre to spare beyond the collision buffer. Bound
                # the same measured interval more finely at the brace.
                fine = not self.tall_carton and (
                    (flap == FLAPS[1] and panel["name"] == FLAPS[2])
                    or (flap == FLAPS[0] and panel["name"] == FLAPS[3])
                    or (flap == FLAPS[1] and side == "r" and panel["name"] == FLAPS[3]))
                boxes.extend(split_panel_interval(panel, max_step_deg=.2 if fine else 1.))
            plan, _ = self.select(flap, side, routes(), boxes)
        if plan is None and not self.tall_carton and flap in FLAPS[1:3]:
            # On the low rim a depressed leaf can spring back as we lift.
            # Enclose the entire angle range with adjacent swept OBBs. A
            # single long diagonal box projects well beyond the hinge.
            leaf = FLAPS[2 if side == "l" else 3]
            panel = next(p for p in panels if p["name"] == leaf)
            if panel["angle"] is not None:
                low, high = panel["angle"]
                self.attempts.record(flap, side, "unbrace", "checking_return",
                                     leaf=leaf, low_deg=low, high_deg=high)
                if low < -8.:
                    boxes = split_panel_interval(dict(panel, angle=(min(low, -30.), max(high, 8.))),
                                                 max_step_deg=.2)
                    plan, _ = self.select(flap, side, routes(),
                                          [p for p in panels if p is not panel]+boxes)
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        self.robot.wait(36, flap + ".unbrace.settle")
        del self.braces[side]
        self.sidewall_braces.discard(side)
        self.brace_frames.pop(side, None)
        if flap == FLAPS[2] or (flap == FLAPS[1] and self.moving_rim and flap in self.attempts.stable_angles):
            self.park(side)
        self.retrack(flap, side, "unbrace")
        return True

    def open_outer(self, side, flap):
        tried = self.tried_outer_routes.setdefault((side, flap), set())

        def choices(before):
            if (tried and side == "l" and flap == FLAPS[1] and self.repositioned
                    and self.carton.dimensions[1] >= .28):
                # A rebounding wide leaf needs more pad overlap on the
                # next attempt. Use the checked rolled pickup at its edge.
                for config in COMPACT_REAR_LEFT_SWEEPS:
                    if config not in tried:
                        yield self.deep_outer_route(side, flap, before-3., config)
            if self.moving_rim and flap == FLAPS[1]:
                # Enter with the shallow blade, then increase overlap as
                # the rear edge moves away from the right wrist.
                for bite in (.013, .011, .009, .008, .007):
                    config = (-.24, .08, -68., bite)
                    if config not in tried:
                        yield self.outer_route(side, flap, before-3., config)
            if tried or (flap == FLAPS[1] and (self.moving_rim or not self.tall_carton)):
                # The shallow path can lose the rear blade below the hold
                # threshold. Retry with a deeper, fully checked side bite.
                for config in OUTER_SWEEPS[side].get("wide", ()):
                    if self.moving_rim and flap == FLAPS[1]:
                        # A held visual frame can lag the edge by several
                        # millimetres after a loaded sweep. Increase overlap
                        # at the crest while limiting the entry bite.
                        for extra in (.003, .0015, 0.):
                            deeper = (*config[:6], min(.004, config[6]), config[7]+extra, *config[8:])
                            if deeper not in tried:
                                yield self.deep_outer_route(side, flap, before-3., deeper)
                    if config not in tried:
                        yield self.deep_outer_route(side, flap, before-3., config)
                    if flap == FLAPS[1] and len(tried) >= 5:
                        for extra in (.008, .004):
                            deeper = (*config[:7], config[7]+extra, *config[8:])
                            if deeper not in tried:
                                yield self.deep_outer_route(side, flap, before-3., deeper)
            for candidate in self.outer_routes(side, flap, before-3.):
                if candidate[0] not in tried:
                    yield candidate

        def plan_entry(before):
            panels = self.panels()
            if self.tall_carton and self.moving_rim and flap == FLAPS[1]:
                # Bound the entire observed inner-lid interval in small
                # sectors where the rolled housing passes its upper edge.
                split_leaves = (FLAPS[0], FLAPS[3]) if self.repositioned else (FLAPS[3],)
                panels = [box for p in panels for box in (
                    split_panel_interval(p, max_step_deg=1.) if p["name"] in split_leaves else [p])]
            plan, config = self.select(flap, side, choices(before), panels)
            if plan is None and tried:
                # The wrist may still be outside and below the rear edge
                # after a recatch. Return through the checked park route.
                if self.park(side) or (self.withdraw(side, flap, distance=.060) and self.park(side)):
                    plan, config = self.select(flap, side, choices(before), self.panels(), split_panel=flap)
            return plan, config

        if not self.tall_carton:
            if side == "l" and flap == FLAPS[0]:
                ok = super().open_outer(side, flap)
                if not ok and not self.probe_retreat_blocked and not self.short_panel:
                    # The rim can shift under the pad during its first
                    # loading. Reacquire both the stop and the free edge
                    # after a shallow miss, with both hands clear.
                    observed = self.carton.angle(flap)
                    if observed is not None and 0. <= observed <= 28.:
                        self.retry = (self.park(side) and self.unbrace("r")
                                      and self.stabilize_for(flap, "r"))
                return ok
            before = self.carton.angle(flap)
            if before is None or not 0. <= before <= 28.:
                return False
            plan, config = plan_entry(before)
            if plan is None:
                return False
            tried.add(config)
            split = next(i for i, step in enumerate(plan) if step[0].endswith(".sweep"))
            self.robot.execute_planned(plan[:split])
            if not self.probe_follows(flap, side, before):
                _, _, bands = self.outer_route(side, flap, before-3., config)
                self.retry = self.retreat_probe(flap, side, bands[split-1])
                return False
            if side == "l":
                _, sweep, bounds = self.outer_route(side, flap, before-3., config)
                wide_repositioned = self.repositioned and self.carton.dimensions[1] >= .28
                # Keep the base loaded on the table while the opposite
                # stop withdraws. Stop the sweep once the leaf clears the crest.
                angle = self.follow_sweep(
                    side, flap, plan[split:], bounds[split:],
                    release_angle=160. if wide_repositioned else None,
                )
                if angle is not None and angle >= 145.:
                    if self.release(side, flap, sweep, bounds):
                        return True
                    if self.retry and not wide_repositioned:
                        tried.discard(config)
                    return False
                if angle is not None and self.withdraw(side, flap):
                    self.robot.wait(880, flap+".return")
                    self.retry = self.park(side)
                return False
            # The rear blade can carry the leaf ahead of the commanded arc.
            # Check the last part before pushing into the physical end stop.
            self.robot.execute_planned(plan[split:-6])
            end = len(plan)-6
            start_center = self.carton.origin
            self.retrack(flap, side, "before_crest")
            offset = self.carton.origin-start_center
            if 0.002 < np.linalg.norm(offset) < .015:
                _, route, bands = self.outer_route(side, flap, before-3., config)
                # Fade into the updated hinge frame while retaining the edge.
                tail = [(name, (p - (1-w)*self.carton.rotation.inv().apply(offset), wr, jaw), ticks)
                        for w, (name, (p, wr, jaw), ticks) in
                        zip(np.linspace(.35,1.,len(route)-end),route[end:])]
                alternate, _ = self.select(flap, side, [(config,tail,bands[end:])], self.panels())
                if alternate is not None:
                    plan = plan[:end]+alternate
            angle = self.carton.angle(flap)
            while end < len(plan) and (angle is None or angle < 154.):
                self.robot.execute_planned(plan[end:end+1])
                end += 1
                angle = self.carton.angle(flap)
            self.attempts.record(flap, side, "opening", "visible" if angle is not None else "unknown",
                                 angle_deg=angle)
            _, sweep, bounds = self.outer_route(side, flap, before-3., config)
            if angle is None or (angle <= 140. and not (
                    (angle > 123. and self.finish_rear(flap, angle))
                    or self.finish_braced_sweep(side, flap, sweep, bounds))):
                self.retry_outer(side, flap)
                return False
            return self.release(side, flap, sweep, bounds)
        before = self.carton.angle(flap)
        if before is None or not 0.0 <= before <= 28.0:
            return False
        plan, config = plan_entry(before)
        if plan is None:
            return False
        tried.add(config)
        split = next(i for i, p in enumerate(plan) if p[0].endswith(".sweep"))
        self.robot.execute_planned(plan[:split])
        if not self.probe_follows(flap, side, before):
            _, _, bands = self.outer_route(side, flap, before-3., config)
            self.retry = self.retreat_probe(flap, side, bands[split-1])
            return False
        if self.moving_rim and flap == FLAPS[1]:
            # Avoid loading the hard stop and displacing the braced box.
            _, route, bounds = self.outer_route(side, flap, before-3., config)
            depth = self.carton.panel_dimensions(flap)[1]
            oblique = depth*abs(np.sin(self.carton.visual.yaw)) > BOARD_THICKNESS
            for end in range(split+1, len(plan)+1):
                waypoint, band = plan[end-1], bounds[end-1]
                self.robot.execute_planned([waypoint])
                if (oblique and end < len(plan)
                        and band[flap][1] >= 103. > bounds[end-2][flap][1]):
                    center, yaw = self.carton.origin, self.carton.visual.yaw
                    self.retrack(flap, side, "before_crest", max_step_m=.018)
                    _, route, bounds = self.outer_route(side, flap, before-3., config)
                    revised, _ = self.select(flap, side, [(config, route[end:], bounds[end:])],
                                             self.panels(), split_panel=flap)
                    if revised is not None:
                        plan = plan[:end] + revised
                    elif (np.linalg.norm(self.carton.origin-center) > .003
                          or abs(self.carton.visual.yaw-yaw) > np.deg2rad(1.)):
                        self.retry_outer(side, flap)
                        return False
                if band[flap][1] < 103.:
                    continue
                angle = self.carton.angle(flap)
                if angle is not None and angle >= (152. if len(config) == 4 else 148.):
                    break
                if angle is not None and angle < band[flap][0] + 3.:
                    if oblique and angle >= 78. and self.finish_braced_sweep(side, flap, route, bounds):
                        return self.release(side, flap, route, bounds)
                    self.retry_outer(side, flap)
                    return False
        elif side == "r" and flap == FLAPS[1] and self.tall_carton:
            # The rolled housing descends toward the inner lid at the end
            # of the arc. Stop once vision confirms the crest is clear.
            self.robot.execute_planned(plan[split:-3])
            for step in plan[-3:]:
                angle = self.carton.angle(flap)
                if angle is not None and angle >= 153.:
                    break
                self.robot.execute_planned([step])
        else:
            self.robot.execute_planned(plan[split:])
        angle = self.carton.angle(flap)
        self.attempts.record(
            flap, side, "opening", "visible" if angle is not None else "unknown", angle_deg=angle
        )
        _, route, bounds = self.outer_route(side, flap, before-3., config)
        if (self.moving_rim and flap == FLAPS[1] and len(config) == 13
                and angle is not None and angle >= 145.):
            self.test_rear_edge(side, flap, route[:end], angle)
            angle = self.carton.angle(flap)
        if angle is None or (angle < 140. and not self.finish_braced_sweep(side, flap, route, bounds)):
            self.retry_outer(side, flap)
            return False
        return self.release(side, flap, route, bounds)

    def test_rear_edge(self, side, flap, route, loaded):
        """Unload along the actual approach arc before sliding out sideways."""
        # Keep the original world path through the short backoff and return.
        # Once the pad is clear the full release will retrack the box.
        for _ in range(4):
            def paths():
                # Keep overlap at the blade while clearing the housing.
                for dx in (0., .002, .004, .006):
                    for count in (3, 4):
                        tail = route[-count-1:-1][::-1]
                        steps = [(flap+".backoff", (p+[dx, 0., 0.], wr, jaw), 32)
                                 for _, (p, wr, jaw), _ in tail]
                        yield (count, dx), steps, [{flap: (loaded-30., loaded+6.)}]*count
            plan, choice = self.select(flap, side, paths(), self.panels(), split_panel=flap)
            if plan is None:
                return
            self.robot.execute_planned(plan)
            self.robot.wait(100, flap+".backoff.settle")
            angle = self.carton.angle(flap)
            self.attempts.record(flap, side, "backoff", "observed", angle_deg=angle)
            if angle is None or angle >= 143. or angle < 100.:
                return
            count, dx = choice
            lift = [(flap+".reopen", (p+[dx if i < count else 0., 0., 0.], wr, jaw), 32)
                    for i, (_, (p, wr, jaw), _) in enumerate(route[-count:], 1)]
            bands = [{flap: (angle-12., loaded+7.)}]*count
            plan, _ = self.select(flap, side, [(count, lift, bands)], self.panels(), split_panel=flap)
            if plan is None:
                return
            self.robot.execute_planned(plan)
            loaded = self.carton.angle(flap)
            self.attempts.record(flap, side, "recatch", "observed", angle_deg=loaded)
            if loaded is None or loaded < 141.:
                return

    def deep_outer_route(self, side, flap, start_angle, config):
        label, route, bands = super().deep_outer_route(side, flap, start_angle, config)
        if self.moving_rim and flap == FLAPS[1]:
            for i, (name, (p, wr, stroke), ticks) in enumerate(route):
                high = bands[i][flap][1]
                rise = np.interp(high, (22., 43.), (.003, 0.))
                # Seat the blade under the edge before the jaw starts
                # opening. Fade the extra overlap before the crest.
                seat = np.interp(high, (35., 51., 65., 86.), (0., .002, .002, 0.))
                p = p - np.array([seat, 0., 0.])
                if name.endswith(".sweep") and high < 148.:
                    ticks = 72
                route[i] = name, (p+rise*UP, wr, stroke), ticks
        return label, route, bands

    def retry_outer(self, side, flap):
        angle = self.carton.angle(flap)
        if angle is not None and 28. < angle < 145.:
            if self.attempts.hands_clear(flap, angle, hands=(side,)) or self.withdraw(side, flap):
                self.robot.wait(780, flap + ".return")
        self.retrack(flap, side, "miss")
        resting = self.carton.angle(flap)
        self.retry = resting is not None and 0. <= resting <= 28.
        if self.retry and self.moving_rim and flap == FLAPS[1]:
            self.retry = self.park(side)

    def retain_brace(self, flap, side):
        if self.braces.get(side) != flap or side not in self.brace_frames:
            return False
        self.retrack(flap, side, "before_brace_retry")
        center, yaw = self.brace_frames[side]
        retained = (np.linalg.norm(self.carton.origin-center) < .012
                    and abs(self.carton.visual.yaw-yaw) < np.deg2rad(4.))
        if retained:
            self.attempts.record(flap, side, "brace", "retained")
        return retained

    def recatch_right_crest(self, observed):
        """Re-enter above the free edge with the housing over the cavity."""
        flap = FLAPS[3]
        p, wrist = self.robot.pose("r")
        jaw = self.current_jaw("r")

        def routes(angle, *, approach):
            # Further normal preload on the missed arc can drive the base
            # into the leaf. Change the wrist and rejoin a finer, inset arc.
            for inset in (.005, .003):
                _, arc, bands = self.articulated_inner_route(
                    "r", flap, RIGHT_CAVITY_SWEEPS[0], 0., sweep_inset=inset)
                for lead in ((24., 32., 16.) if approach else (18., 10., 25.)):
                    index = min((i for i, step in enumerate(arc) if step[0].endswith(".sweep")),
                                key=lambda i: abs(bands[i][flap][1] - 10. - angle + lead))
                    path = [(flap + ".recatch.sweep", goal, ticks)
                            for _, goal, ticks in arc[index:]]
                    low, high = bands[index][flap]
                    band = {flap: (max(0., min(low, angle-35.)), max(high, angle+8.))}
                    ranges = [band, *bands[index+1:]]
                    if approach:
                        point, rot, stroke = path[0][1]
                        clear = p + [.026, 0., .050], wrist, jaw
                        align = point + [-.026, 0., .032], rot, stroke
                        path[:0] = [(flap+".recatch.clear", clear, 52),
                                    (flap+".recatch.align", align, 80)]
                        ranges[:0] = [band, band]
                    yield (inset, lead), path, ranges

        for approach in (True, False):
            plan, _ = self.select(flap, "r", routes(observed, approach=approach),
                                  self.panels(), split_panel=flap)
            if plan is None:
                return False
            self.robot.execute_planned(plan[:2] if approach else plan)
            angle = self.carton.angle(flap)
            self.attempts.record(flap, "r", "recatch", "aligned" if approach else "swept",
                                 before_deg=observed, after_deg=angle)
            if angle is None or angle < 70.:
                return False
            if angle >= 145.:
                return True
            observed = angle
        return False

    def finish_braced_sweep(self, side, flap, sweep, intervals):
        self.retrack(flap, side, "before_recatch")
        observed = self.carton.angle(flap)
        if observed is None or not 78. <= observed <= 145.:
            return observed is not None and observed > 145.
        center = self.carton.origin
        yaw = self.carton.visual.yaw
        if flap == FLAPS[3] and self.repositioned and self.tall_carton:
            if not self.recatch_right_crest(observed):
                return False
        elif not self.finish_sweep(side, flap, sweep, intervals):
            return False
        self.retrack(flap, side, "after_recatch")
        if np.linalg.norm(self.carton.origin-center) >= .012 or abs(self.carton.visual.yaw-yaw) >= np.deg2rad(4.):
            self.attempts.record(flap, side, "brace", "shifted_during_recatch")
            return False
        return True

    def outer_routes(self, side, flap, start_angle):
        if not self.tall_carton:
            if side == "l":
                if flap == FLAPS[1]:
                    # On a short rear panel the rolling pad pushes the
                    # carton away. Enter nearer the free edge instead.
                    if not self.short_panel:
                        for radius in (.72, .80):
                            cfg = (-.29, -.10, -63., .004, radius, -72.)
                            _, route, bands = self.outer_route(side, flap, start_angle, cfg)
                            yield cfg, route, bands
                            if self.repositioned:
                                # A returning rear leaf can turn the carton
                                # far enough to saturate joint 6 at approach
                                # height. Finish rolling on descent, before
                                # insertion, and keep the same loaded arc.
                                phase, (point, wrist, jaw), ticks = route[0]
                                tilted = Rotation.from_euler("x", 10., degrees=True) * wrist
                                align = phase, (point, tilted, jaw), ticks
                                yield cfg, [align, *route[1:]], bands
                    # Keep the wrist outside the rear leaf near vertical.
                    # A shallow bite at entry extends along the edge only
                    # after the carton has started to open.
                    for bite in (.005, .009, .013):
                        config = (-.089, -.031, -56.4, .0048, .862, .168, .0121, bite, .010, 0.)
                        yield self.outer_route(side, flap, start_angle, config)
                    for config in COMPACT_REAR_LEFT_SWEEPS:
                        yield self.deep_outer_route(side, flap, start_angle, config)
                variants = [(-.29, -.10, -63., bite, .72, roll)
                            for roll in (-94., -83., -104.) for bite in (.004, .003)]
                if flap == FLAPS[0] and self.repositioned:
                    variants.sort(key=lambda config: config[3], reverse=True)
                for config in variants:
                    yield self.outer_route(side, flap, start_angle, config)
            else:
                for bite in (.007, .006, .0085):
                    yield self.outer_route(side, flap, start_angle, (-.24, .08, -68., bite))
            yield from super().outer_routes(side, flap, start_angle)
            return
        for pitch, yaw, roll in (
            (-0.29, -0.10, -63.0),
            (-0.24, 0.08, -68.0),
            (-0.32, 0.06, -55.0),
            (-0.21, -0.05, -60.0),
            (-0.18, -0.12, -55.0),
        ):
            for depth in (0.004, 0.006, 0.009) if side == "l" else (0.007, 0.0085, 0.009):
                yield self.outer_route(side, flap, start_angle, (pitch, yaw, roll, depth))
        yield from super().outer_routes(side, flap, start_angle)

    def outer_route(self, side, flap, start_angle, config):
        if len(config) not in (4, 6):
            return super().outer_route(side, flap, start_angle, config)
        pitch, yaw, roll, bite = config[:4]
        radius = config[4] if len(config) == 6 else .82
        sign = 1 if side == "l" else -1
        wrist = wrist_frame(np.array([sign, yaw, pitch]), FORWARD, sign * roll)
        hinge = self.carton.hinge_position(flap)
        inward = FORWARD if flap == FLAPS[0] else -FORWARD
        along = np.array([sign, 0.0, 0.0])
        width, depth = self.carton.panel_dimensions(flap)
        gap = self.carton.dimensions[0] - 2*self.carton.inner_depth
        short_front = (len(config) == 6 and flap == FLAPS[0]
                       and gap >= .020 and not self.tall_carton)
        narrow = np.interp(depth, (.120, .132), (1., 0.)) if short_front else 0.

        def goal(angle, offset=0.0):
            a = np.deg2rad(angle)
            r = depth * radius
            load = np.interp(angle, [8, 24, 80, 158], [-0.002, 0.002, 0.004, 0.003])
            overlap = np.interp(angle, [19, 53], [0.0035, bite])
            if self.moving_rim and side == "r" and bite > .0085:
                overlap = np.interp(angle, [19., 53., 86.], [.0035, .007, bite])
            attitude = wrist
            if side == "r":
                # Keep the distal corner engaged as the rear panel passes vertical.
                cant = np.interp(angle, [30.0, 75.0, 125.0, 144.0], [0.0, 0.17, 0.17, 0.085])
                attitude = Rotation.from_euler("y", cant) * wrist
            corner = -.028
            if not self.tall_carton and side == "r":
                load += .008*np.interp(angle, [106., 144.], [0., 1.])
            if len(config) == 6:
                blend = np.interp(angle, [78., 145.], [0., 1.])
                if (flap == FLAPS[0] and not self.short_panel
                        and not self.tall_carton):
                    # Compensate a change in heading under the right stop
                    # before the wrist rolls past the front corner.
                    turn = self.brace_frames.get("r", self.initial_frame)[1] - self.carton.visual.yaw
                    overlap += np.clip(turn*depth, 0., .0025)*np.interp(
                        angle, (36., 73., 99., 128.), (0., 1., 1., 0.))
                    if self.repositioned and "r" in self.sidewall_braces:
                        # The stop allows a little lateral travel. Seat
                        # the pad before the wrist turns through vertical.
                        overlap += .002 * np.interp(angle, (25., 45., 80., 110.), (0., 1., 1., 0.))
                attitude = wrist_frame(np.array([1., yaw, pitch+.22*blend]), FORWARD,
                                       roll+(config[5]-roll)*blend)
                corner += .020*blend
                overlap += .006*blend
                load += .003*blend
            point = (
                hinge
                + r * (np.cos(a) * inward + np.sin(a) * UP)
                + load * (-np.sin(a) * inward + np.cos(a) * UP)
                + (overlap - width + offset) * along
            )
            if narrow:
                # A short panel needs support farther into the roll while
                # the blade moves from lifting to turning the leaf over.
                seat = np.interp(angle, (34., 58., 84., 112.), (0., 1., 1., 0.))
                crest = np.interp(angle, (106., 130., 145.), (0., 1., .45))
                point += narrow*(seat*np.array([.006, .011, .008]) + crest*np.array([.004, .014, .010]))
            if side == "l" and flap == FLAPS[0] and gap >= .020:
                # Turn around the contact edge as the panel rises, keeping
                # the elbow outboard of the head with the rolled mount.
                turn = np.interp(angle, (38., 91.), (0., -24. if self.tall_carton else -18.))
                attitude = Rotation.from_euler("z", turn, degrees=True) * attitude
            if side == "l" and flap == FLAPS[1] and gap >= .020 and not self.tall_carton:
                # Roll around the contact point through vertical to keep
                # joint six inside its command range on the wide rear leaf.
                roll_angle = np.interp(angle, (38., 91.), (0., 22.))
                attitude = Rotation.from_euler("x", roll_angle, degrees=True) * attitude
                # Keep the distal edge seated when the rolled pad starts
                # descending behind the hinge on the wide rear panel.
                point += np.interp(angle, (90., 126., 163.), (0., .008, .010)) * along
            return blade_goal(side, "U", point, attitude, offset=(0.0004, -sign * 0.004, corner))

        entry = max(5.0, start_angle - 1.6)
        outside = goal(entry, -0.045)
        route = [
            (flap + ".align", (outside[0] + 0.12 * UP, wrist, 0.0), 200),
            (flap + ".lower", outside, 144),
            (flap + ".insert", goal(entry), 124),
        ]
        intervals = [{flap: (start_angle - 4.0, start_angle + 5.0)}] * 3
        prev = start_angle
        # The wide rear leaf trails the rolling pad after vertical.
        # Continue the checked arc at the same angular spacing.
        rear = side == "l" and flap == FLAPS[1] and gap >= .020
        terminal = 163.0 if rear else 144.0 + 17.*narrow
        points = 26 if rear else 23 + int(np.ceil(3.*narrow))
        for a in np.linspace(14.0, terminal, points):
            # Reduce lateral force as the flap normal approaches horizontal.
            ticks = 92 if not self.tall_carton and 52 <= a <= 124 else 36
            route.append((flap + (".probe" if a < 46 else ".sweep"), goal(a), ticks))
            intervals.append({flap: (max(0.0, prev - 13.0), min(180.0, a + 18.0))})
            prev = a
        # A rolling wrist on a shallow side-braced front leaf carries
        # the edge ahead of the commanded angle. Leave one step of travel
        # before the hard stop and use the measured release test.
        if (short_front and self.repositioned and "r" in self.sidewall_braces
                and not self.short_panel):
            route.pop()
            intervals.pop()
        if side == "r" and roll >= -60.0:
            route.pop()
            intervals.pop()
        if side == "r" and flap == FLAPS[1] and self.tall_carton and self.moving_rim:
            # Lift clear of the loaded rim before turning the housing.
            tip, attitude = self.robot.pose(side)
            stage = (tip + [.040, 0., .075], attitude, self.current_jaw(side))
            route.insert(0, (flap + ".stage", stage, 110))
            intervals.insert(0, {})
        return config, route, intervals

    def recatch_front(self, side, flap, observed):
        """Enter from outside the edge, ahead of the moving leaf, with the brace still loaded."""

        def routes():
            for bite in (0.006, 0.008):
                config = (-0.29, -0.10, -63.0, bite)
                candidates = (config,) if self.tall_carton else ((*config, .72, -94.), (*config, .72, -83.))
                for candidate in candidates:
                    _, arc, bands = self.outer_route(side, flap, 7.0, candidate)
                    arc_angles = np.array([band[flap][1]-18. for band in bands[3:]])
                    for lead in (30.0, 36.0, 25.0):
                        start = 3 + int(np.argmin(abs(arc_angles - (observed - lead))))
                        p, wrist, jaw = arc[start][1]
                        outside = p - np.array([0.052, 0.0, 0.0])
                        route = [
                            (flap + ".recatch.align", (outside, wrist, jaw), 100),
                            (flap + ".recatch.insert", (p, wrist, jaw), 68),
                        ]
                        bounds = [{flap: (observed - lead - 10.0, observed + 6.0)}] * 2
                        for (_, goal, ticks), band in zip(arc[start + 1 :], bands[start + 1 :]):
                            route.append((flap + ".recatch", goal, ticks))
                            bounds.append(band)
                        yield (lead, bite), route, bounds

        plan, _ = self.select(flap, side, routes(), self.panels())
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        self.retrack(flap, side, "recatch")
        return True

    def finish_outer(self, side, flap, config, start):
        if self.tall_carton:
            return super().finish_outer(side, flap, config, start)
        if len(config) in (4, 6):
            self.retrack(flap, side, "before_recatch")
            return self.recatch_front(side, flap, start) if side == "l" else False
        self.retrack(flap, side, "before_recatch")
        ok = super().finish_outer(side, flap, config, start)
        self.retrack(flap, side, "recatch")
        return ok

    @property
    def use_oblique_entry(self):
        # A missed shallow probe can drag a side-braced carton away.
        # Change the approach instead of repeating that lateral load.
        if self.repositioned and not self.tall_carton:
            return True
        return self.short_panel or ("r" in self.sidewall_braces and bool(self.tried_inner_routes))

    def left_inner_route(self, flap, before, vec, y, bite=0., *, dip=0., edge=0., seat=False):
        side = "l"
        # Preserve the calibrated arc beyond vertical. For entry use
        # the upper blade corner, then pivot into the moving edge.
        config = INNER_SWEEPS[(side, flap)][0]
        jaw = 0.0398
        _, route, bounds = self.articulated_inner_route(side, flap, config, before)
        span, depth = self.carton.panel_dimensions(flap)
        lip = self.carton.hinge_position(flap)[0] + depth
        change = (
            Rotation.from_rotvec(vec) * Rotation.from_rotvec(config[0]).inv()
        ).as_rotvec()
        offset = blade_offset(side, "U", config[7]) + [0.0, 0.0, config[6]]
        for j, (name, (p, r, _), ticks) in enumerate(route):
            a = max(j - 3, 0)
            t = np.interp(a, [0, 2, 6], [1.0, 1.0, 0.0])
            wr = Rotation.from_rotvec(t * change) * r
            bias = np.interp(a, [0, 2, 4, 7], [0.0, 0.04, 0.18, 0.0]) / 0.18
            wr = Rotation.from_euler("z", 0.28 * bias) * wr
            point = p + r.apply(offset)
            point[1] += t * (y - config[4][0]) * span
            point[2] -= 0.006 * max(0.0, 1.0 - a / 7)
            if j < 3:
                point[0] = lip + .006
            elif j == 3:
                point[0] = lip
            elif j <= 12:
                ang = np.deg2rad([4, 10, 19, 30, 43, 58, 75, 94, 113][j - 4])
                point -= np.interp(
                    j, [4, 7, 10, 12], [-0.002, 0.000, 0.004, 0.0]
                ) * np.array([np.cos(ang), 0.0, np.sin(ang)])
                if not self.tall_carton and self.use_oblique_entry:
                    # A light carton slips away from the pad as the wrist rolls.
                    # Keep the pad under the leaf and reduce lateral loading.
                    tuck = np.interp(j, [6, 7, 8, 10, 12], [0., .003, .009, .009, 0.])
                    if span >= .14:
                        # Give the housing room above a longer leaf while
                        # retaining the bite through the vertical part.
                        tuck -= np.interp(j, [6, 7, 8, 10], [0., .001, .001, 0.])
                    point -= tuck * np.array([np.cos(ang), 0., np.sin(ang)])
                    ticks = max(ticks, 105)
                elif self.moving_rim:
                    tuck = np.interp(j, [7, 9, 11, 12], [0., .007, .007, .004])
                    point -= tuck * np.array([np.cos(ang), 0., np.sin(ang)])
            if j > 10 and self.use_oblique_entry and not self.short_panel:
                # After a failed side-braced insert the carton can slip
                # during loading. Retain the pad through the far arc.
                angle = np.deg2rad(bounds[j][flap][1] - 10.)
                tuck = np.interp(j, [10, 12, 13, 15], [0., .012, .012, .006])
                point -= tuck * np.array([np.cos(angle), 0., np.sin(angle)])
                ticks = max(ticks, 105)
            point[0] -= bite * np.interp(j, [0, 2, 4, 7, 10], [0., 0., 1., 1., 0.])
            if dip or edge:
                point[0] += edge * np.interp(j, (7, 12), (1., 0.))
                point[2] -= dip * np.interp(j, (2, 4, 8), (1., 1., 0.))
            if seat and 3 <= j <= 6:
                # Cross the lip below the rim, then slow the first 19 degrees
                # of roll so the corner stays under the edge as the wrist turns.
                point[0] -= np.interp(j, (3, 4, 5), (.001, 0., .001))
                ticks = max(ticks, 88)
            if not self.tall_carton and 2 <= j <= 5:
                # Seat below the exposed edge and pivot around it until
                # the panel has risen enough to follow the normal arc.
                a = np.deg2rad((0., 0., 4., 10.)[j-2])
                point[0] = lip + depth*(np.cos(a)-1.) + (.007, -.003, -.005, -.007)[j-2]
                point[1] = y*span
                point[2] = self.carton.hinge_position(flap)[2] + depth*np.sin(a) - (.008, .007, .004, .003)[j-2]
            if self.repositioned and not self.tall_carton and span < .14:
                # The rim stop can slide the carton away during descent.
                # Pitch about the blade corner to keep the housing clear
                # while seating deeper, then lift with the moving edge.
                tilt = np.interp(j, (1, 3, 5, 7), (0., 4., 4., 0.))
                wr = Rotation.from_euler("y", tilt, degrees=True) * wr
                if 3 <= j <= 5:
                    point[0] -= BOARD_THICKNESS / 2
                point += np.interp(j, (5, 6, 8, 11), (0., 1., 1., 0.)) * np.array([-.0015, 0., .003])
            route[j] = (
                name,
                blade_goal(side, "U", point, wr, jaw, offset=(0.0, 0.0, 0.027)),
                ticks,
            )
        return route, bounds

    def left_edge_offset(self):
        """Measure the exposed left lip against the current hinge frame."""
        flap = FLAPS[2]
        hinge = self.carton.hinge_position(flap)
        span, depth = self.carton.panel_dimensions(flap)
        cloud = self.carton.visual.clouds()["head"]
        local = self.carton.rotation.inv().apply(cloud-self.carton.origin)-hinge
        x, y, z = local.T
        top = (abs(z-.006) < .004) & (abs(x-depth) < .028)
        ends, starts = [], []
        for station in np.linspace(-.68, .68, 13):
            strip = x[top & (abs(y-station*span) < .05*span)]
            if len(strip) >= 10:
                ends.append(float(np.percentile(strip, 98)-depth))
            base = x[(abs(z-.006) < .004) & (abs(x) < .028) & (abs(y-station*span) < .05*span)]
            if len(base) >= 10:
                starts.append(float(np.percentile(base, 2)))
        delta = float(np.median(ends)) if ends else 0.
        scatter = np.median(abs(np.array(ends)-delta)) if ends else np.inf
        reliable = len(ends) >= 6 and scatter < BOARD_THICKNESS and abs(delta) < .018
        # Glare can truncate the inner surface well before its true edge.
        # If the hinge is well resolved, weight a partial lip by its
        # coverage. Never use a sparse lip alone to move the frame.
        hinge_offset = np.median(starts) if starts else 0.
        anchored = (self.repositioned and len(starts) >= 9 and abs(hinge_offset) < BOARD_THICKNESS
                    and np.median(abs(np.array(starts)-hinge_offset)) < .002
                    and delta < 0. and ((len(ends) >= 9 and scatter < BOARD_THICKNESS)
                                        or (len(ends) >= 3 and scatter < .002)))
        self.attempts.record(flap, "l", "edge", "measured" if reliable else "uncertain",
                             offset_m=delta, strips_m=ends, hinge_m=starts)
        if (reliable or anchored) and len(starts) >= 6:
            # Combine the two ends of the same surface to suppress silhouette
            # erosion. Move the panel bounds and both wrists' frame together.
            weight = .5 if reliable else min(.5, len(ends) / len(starts))
            # A foreshortened or occluded lip can end several pixels
            # short. Limit its influence on the well observed hinge.
            dx = hinge_offset + np.clip(weight * (delta - hinge_offset),
                                        -BOARD_THICKNESS, BOARD_THICKNESS)
            if abs(dx) < .015:
                visual = self.carton.visual
                visual.center = (self.carton.origin + self.carton.rotation.apply([dx, 0., 0.]))[:2].tolist()
                visual._place_hinges()
                self.attempts.record(flap, "l", "seam_frame", "updated", dx_m=dx)
                return 0.
        return delta if reliable else 0.

    def open_shallow_left(self, flap):
        """Try the low approach and leave other wrist paths available."""
        side = "l"
        before = self.carton.shallow_inner_angle(flap)
        if before is None or abs(before) > 5.:
            return False
        config = LOW_LEFT_INNER_SWEEPS[1]
        correction = self.left_edge_offset()
        span, _ = self.carton.panel_dimensions(flap)

        def entries(stations):
            for rotation, dip, slide in (
                # Keep the U corner seated but pitch the housing away
                # from the low lid as the blade starts lifting.
                ((.033, -.074, .021), .0094, .0066),
                ((.045, -.126, .025), .0122, .0076),
                ((.033, -.114, .021), .0094, .0066),
                ((.066, -.066, .086), .0099, .0052),
                ((.077, -.022, .104), .0064, .0028),
                ((.089, -.016, .109), .0052, .0032),
                ((.054, -.008, .085), .0039, .0015),
                ((.172, .057, .162), .0042, .0012),
                ((.130, .040, .170), .0036, .0031),
            ):
                for shift in stations:
                    _, path, bands = self.articulated_inner_route(
                        side, flap, config, before, crest=(.006, .004, -9.))
                    offset = blade_offset(side, "U", config[7]) + [0., 0., config[6]]
                    for j, (phase, (p, wr, jaw), ticks) in enumerate(path):
                        weight = np.interp(j, [4, 6, 8], [1., .55, 0.])
                        tilted = Rotation.from_rotvec(weight*np.array(rotation))*wr
                        tip = p + wr.apply(offset) - tilted.apply(offset)
                        tip[1] += weight*shift
                        if j <= 2:
                            tip[0] += .006
                        tip[0] += correction*np.interp(j, [7, 12], [1., 0.])
                        if j >= 2:
                            tip -= weight*dip*UP
                            tip[0] += slide*np.interp(j, [2, 3, 4, 5, 6], [0., 1., .75, .25, 0.])
                        path[j] = phase, (tip, tilted, jaw), max(ticks, 90)
                    yield (rotation, dip, slide, shift), path, bands
        panels = [box for p in self.panels() for box in (
            split_panel_interval(p, max_step_deg=1.) if p["name"] in FLAPS[:2] else [p])]
        # A shallow cavity can be bounded by both open outer lids.
        # Search between the nominal stations using the measured span.
        stations = ((.014, .064, -.030), span * np.array([.32, .39, .23, .16, .43, -.12]))
        candidates = {k: (route, bands) for group in stations for k, route, bands in entries(group)
                      if (flap, k) not in self.tried_inner_routes}
        plan, key = self.select(flap, side, ((k, *v) for k, v in candidates.items()),
                                panels, split_panel=flap, prefer_clearance=0. if "r" in self.sidewall_braces else .001)
        if plan is None:
            return None
        route, bands = candidates[key]
        split = next(i for i, p in enumerate(plan) if p[0].endswith(".sweep"))
        self.attempts.manipulated.add(flap)
        self.robot.execute_planned(plan[:split])
        if not self.probe_follows(flap, side, before):
            self.retrack(flap, side, "probe", max_step_m=.018)
            observed = self.carton.shallow_inner_angle(flap)
            if observed is None:
                observed = self.carton.inner_edge_angle(flap)
            self.attempts.record(flap, side, "probe", "recheck", angle_deg=observed)
            if observed is None or observed < 25.:
                self.tried_inner_routes.add((flap, key))
                self.retry = self.retreat_probe(flap, side, bands[split-1])
                return False
        self.follow_sweep(side, flap, plan[split:], bands[split:])
        return self.finish_inner_sweep(side, flap, route, bands)

    def open_inner(self, side, flap):
        if not self.tall_carton and side == "l":
            if self.use_oblique_entry:
                self.left_edge_offset()
            else:
                result = self.open_shallow_left(flap)
                if result is not None:
                    return result
        if not self.tall_carton and side == "r":
            before = self.carton.shallow_inner_angle(flap)
            if before is None:
                before = self.carton.angle(flap)
            if before is None or abs(before) > 5.:
                edge = self.carton.inner_edge_angle(flap)
                self.attempts.record(flap, side, "entry_angle", "edge" if edge is not None else "occluded",
                                     surface_deg=before, edge_deg=edge)
                before = edge
            if before is None or abs(before) > 5.:
                return False
            configs = RIGHT_CAVITY_SWEEPS[1:] + RIGHT_CAVITY_SWEEPS[:1]
            def low_routes():
                for config in (RIGHT_CAVITY_SWEEPS[:2] if not self.short_panel else RIGHT_CAVITY_SWEEPS[1::-1]):
                    lift = .005 if self.short_panel else 0.
                    for inset in (.006, .005, .007):
                        _, arc, bands = self.articulated_inner_route(
                            side, flap, config, before, sweep_inset=inset, sweep_lift=.004,
                            entry_offset=lift, probe_bite=.008)
                        if lift:
                            # Keep the upper corner under the lip until the
                            # moving panel can bear on the face of the pad.
                            offset = blade_offset(side, "U", config[7]) + [0., 0., config[6]]
                            for i, (name, (p, wr, jaw), ticks) in enumerate(arc):
                                weight = np.interp(bands[i][flap][1], (64., 94.), (1., 0.))
                                tilted = Rotation.from_euler("y", -.20*weight)*wr
                                arc[i] = name, (p+wr.apply(offset)-tilted.apply(offset), tilted, jaw), ticks
                        for dy in (-.032, 0., -.046) if self.short_panel else (0., -.032, -.046):
                            shifted = [(name, (p+dy*FORWARD, wr, jaw), max(ticks, 84))
                                       for name, (p, wr, jaw), ticks in arc]
                            yield (config, inset, dy, "inset"), shifted, bands
                            if not self.short_panel:
                                # At full extension, rotate the housing away
                                # from the lid about the seated U-pad corner.
                                # End at the 151-degree waypoint, as below.
                                offset = blade_offset(side, "U", config[7]) + [0., 0., config[6]]
                                turned = []
                                for (name, (p, wr, jaw), ticks), band in zip(shifted[:-1], bands):
                                    angle = band[flap][1]-10.
                                    pitch = np.interp(angle, (104., 132., 151.), (0., -5., -10.))
                                    tilt = Rotation.from_euler("y", pitch, degrees=True)*wr
                                    tip = p+wr.apply(offset)-tilt.apply(offset)
                                    turned.append((name, (tip, tilt, jaw), ticks))
                                yield (config, inset, dy, "inset", 151), turned, bands[:-1]
                for config in configs:
                    _, route, bounds = self.articulated_inner_route(side, flap, config, before)
                    route = [(name, goal, 128 if ticks == 50 else ticks) for name, goal, ticks in route]
                    for tuck in (0., .018, .032):
                        for dy in (-.032, -.062, -.048, -.016, 0.):
                            shifted = []
                            for (name, (p, wr, jaw), ticks), band in zip(route, bounds):
                                weight = np.interp(band[flap][1]-10., [115., 158.], [0., 1.])
                                shifted.append((name, (p+[-weight*tuck*.35, dy-weight*tuck, weight*tuck*.18],
                                                      Rotation.from_euler("z", -weight*tuck*4)*wr, jaw), ticks))
                            # At the reach limit a lagging wrist can
                            # skid off the free edge just past vertical.
                            # Keep the pad inside the edge to the end.
                            if dy <= -.048:
                                seated = []
                                for (phase, (tip, wr, jaw), ticks), band in zip(shifted, bounds):
                                    angle = band[flap][1]-10.
                                    a = np.deg2rad(angle)
                                    radial = np.array([-np.cos(a), 0., np.sin(a)])
                                    inset = np.interp(angle, (75., 113., 151.), (0., .006, .009))
                                    seated.append((phase, (tip-inset*radial, wr, jaw), ticks))
                                yield (config, dy, tuck, "inset"), seated, bounds
                                yield (config, dy, tuck, "inset", 151), seated[:-1], bounds[:-1]
                            yield (config, dy, tuck), shifted, bounds
                            if dy <= -.048:
                                yield (config, dy, tuck, 151), shifted[:-1], bounds[:-1]
            for config, route, bounds in low_routes():
                if (flap, config) in self.tried_inner_routes:
                    continue
                panels = self.panels()
                if not self.short_panel:
                    panels = [box for p in panels for box in (
                        split_panel_interval(p, max_step_deg=1.) if p["name"] in FLAPS[:2] else [p])]
                candidate = [(config, route, bounds)]
                plan, _ = self.select(flap, side, candidate, panels)
                if plan is None and "inset" in config:
                    plan, _ = self.select(flap, side, candidate, panels, split_panel=flap)
                if plan is None:
                    continue
                self.attempts.manipulated.add(flap)
                split = next(i for i, p in enumerate(plan) if p[0].endswith(".sweep"))
                self.robot.execute_planned(plan[:split])
                if not self.probe_follows(flap, side, before):
                    self.tried_inner_routes.add((flap, config))
                    self.retry = self.retreat_probe(flap, side, bounds[split-1])
                    return False
                self.robot.execute_planned(plan[split:])
                return self.finish_inner_sweep(side, flap, route, bounds)
            return False
        before = self.carton.shallow_inner_angle(flap)
        if before is None or abs(before) > 5:
            return False
        # A successful slide demonstrates mobility even when opening the
        # front leaf caused too little motion to set moving_rim.
        mobile = self.moving_rim or self.repositioned
        target_split = flap if mobile or not self.tall_carton or self.reposition_stuck else None
        # The front opening can also displace an initially centred box.
        # Seat under the lip before rolling in either mobile case.
        seat_left = side == "l" and self.tall_carton and mobile
        retry_left = seat_left and any(leaf == flap for leaf, _ in self.tried_inner_routes)
        edge = self.left_edge_offset() if retry_left else 0.
        panels = self.panels()
        if not self.tall_carton or seat_left:
            # Retain the entire measured angular uncertainty but avoid
            # filling the space between the open front flap and link 5.
            panels = [box for panel in panels for box in (
                split_panel_interval(panel, max_step_deg=1.) if panel["name"] in FLAPS[:2] else [panel])]

        def outboard_right_routes():
            # With the carton already in the work area, the wrist starts
            # higher than after a two-handed reposition. Turn outboard first
            # and enter slightly nearer the front of the measured cavity.
            entry_panels = [box for panel in panels for box in (
                split_panel_interval(panel, max_step_deg=1.) if panel["name"] in FLAPS[:2] else [panel])]
            tip, measured = self.robot.pose(side)
            for shift, offset in ((-.014, (.040, .075, .010)),
                                  (-.014, (.065, .075, -.025)),
                                  (-.014, (.085, .065, -.015)),
                                  (0., (.040, .075, .010)),
                                  (-.018, (.040, .075, .010)),
                                  (-.022, (.040, .075, .010)),
                                  (-.028, (.040, .075, .010)),
                                  (.015, (.040, .075, .010))):
                label = ("outboard_entry", shift, offset)
                _, route, bands = self.articulated_inner_route(
                    side, flap, RIGHT_CAVITY_SWEEPS[0], before, sweep_inset=.005, probe_bite=.005)
                route = [(name, (p + shift * FORWARD, wrist, jaw), ticks)
                         for name, (p, wrist, jaw), ticks in route]
                phase, (point, wrist, jaw), ticks = route[0]
                turn = Rotation.from_rotvec(-.25 * (wrist * measured.inv()).as_rotvec()) * measured
                drop = np.clip(point[2] - route[1][1][0][2] - .012, 0., .045)
                route[0] = phase, (point - drop * UP, wrist, jaw), ticks
                route.insert(0, (flap + ".align.outboard", (tip + offset, turn, self.current_jaw(side)), 192))
                yield label, route, [bands[0], *bands], entry_panels

        def routes():
            if side == "l":
                if seat_left:
                    vec = LEFT_INNER_ENTRY_WRISTS[1]
                    for y in (.57, .54, .51, .60):
                        for bite, dip in ((.002, 0.), (.003, .001), (.004, 0.)):
                            route, bounds = self.left_inner_route(
                                flap, before, vec, y, bite, dip=dip, seat=True)
                            yield ("seat", y, bite, dip), route, bounds
                if retry_left:
                    for dip, bite in ((.005, .008), (.009, .006), (.003, .012)):
                        for vec in LEFT_INNER_ENTRY_WRISTS[:2]:
                            for y in (.51, .57, .40, .63, .28):
                                route, bounds = self.left_inner_route(
                                    flap, before, vec, y, bite, dip=dip, edge=edge,
                                )
                                yield (vec, y, bite, dip), route, bounds
                if not self.tall_carton:
                    short = self.use_oblique_entry
                    attitudes = ((-.30, -.235, 14.), (-.30, -.235, 16.), (-.34, -.20, 16.))
                    for pitch, yaw, roll in (reversed(attitudes) if short else attitudes):
                        vec = tuple(wrist_frame(np.array([-1., yaw, pitch]), FORWARD, roll).as_rotvec())
                        stations = (.30, .36, .40, .48, .54) if short else (.54, .48, .62, .40, .30)
                        if self.repositioned and self.carton.dimensions[1] < .28:
                            stations = (.48, .40, .54, .36, .30)
                        for y in stations:
                            route, bounds = self.left_inner_route(flap, before, vec, y, .005)
                            yield (vec, y, .005), route, bounds
                wrists = LEFT_INNER_ENTRY_WRISTS
                deep_entry = self.moving_rim or not self.tall_carton or self.repositioned
                if deep_entry:
                    wrists = (wrists[1], wrists[0], *wrists[2:])
                for vec in wrists:
                    # Stations are fractions of the measured span along the
                    # hinge. Vary them independently of the blade's bite.
                    for y in ((.51, .40, .28, .57, .63) if deep_entry else (.40, .51, .28, .57)):
                        for bite in ((.003, .005, 0.) if deep_entry else (0.,)):
                            route, bounds = self.left_inner_route(flap, before, vec, y, bite)
                            yield (vec, y, bite), route, bounds
            else:
                if mobile or self.reposition_stuck:
                    # Keep the right blade near the rim plane on the first
                    # entry. A deep drop can leave it stalled below the edge.
                    insets = (.005, .008, .012) if self.repositioned else (.008, .012, .005)
                    for config in RIGHT_CAVITY_SWEEPS[:2]:
                        for inset in insets:
                            _, path, bands = self.articulated_inner_route(
                                side, flap, config, before, sweep_inset=inset, probe_bite=inset)
                            for shift in (0., -.022, -.045):
                                arc = [(name, (p+shift*FORWARD, wr, jaw), ticks)
                                       for name, (p, wr, jaw), ticks in path]
                                yield (config, inset, shift), arc, bands
                                yield (config, inset, shift, 151), arc[:-1], bands[:-1]
                for config, dy in ((config, dy) for config in reversed(RIGHT_CAVITY_SWEEPS[:2])
                                   for dy in (0.0, 0.012, 0.023, -0.012, -0.028, 0.034)):
                    route, bounds = self.right_inner_route(
                        flap, before, config, dy, bite=.008 if mobile else 0.)
                    if self.tall_carton and not mobile:
                        # Keep the pad inside the free edge as the wrist rolls
                        # over vertical. Preserve the measured entry and exit.
                        for inset in (.012, .008):
                            tucked = []
                            for (name, (p, wr, jaw), ticks), band in zip(route, bounds):
                                angle = band[flap][1] - 10.
                                a = np.deg2rad(angle)
                                radial = np.array([-np.cos(a), 0., np.sin(a)])
                                depth = inset * np.interp(angle, (43., 75., 113., 151.), (0., 1., 1., 0.))
                                tucked.append((name, (p - depth*radial, wr, jaw), ticks))
                            yield (config, dy, inset, 151), tucked[:-1], bounds[:-1]
                    # The 151 degree checkpoint is already beyond the retention
                    # threshold. Allow it as a checked endpoint at the reach limit.
                    yield (config, dy), route, bounds
                    yield (config, dy, 151), route[:-1], bounds[:-1]
                    if mobile or self.reposition_stuck:
                        # A positive box turn moves the distal wrist past
                        # reach. Slide along the hinge as the leaf rises.
                        for shift in (.025, .045, .065, .085):
                            tail = []
                            for (name, (p, wr, jaw), ticks), band in zip(route, bounds):
                                blend = np.interp(band[flap][1], (48., 130.), (0., 1.))
                                tail.append((name, (p-shift*blend*FORWARD, wr, jaw), ticks))
                            yield (config, dy, shift), tail, bounds
                            yield (config, dy, shift, 151), tail[:-1], bounds[:-1]

        candidates = ((label, route, bounds, panels) for label, route, bounds in routes())
        if side == "r" and self.tall_carton and not self.repositioned:
            candidates = chain(outboard_right_routes(), candidates)
        for label, route, bounds, route_panels in candidates:
            if (flap, label) in self.tried_inner_routes:
                continue
            rejections = []
            split_panel = flap if label[0] == "outboard_entry" else target_split
            plan, _ = self.select(flap, side, [(label, route, bounds)], route_panels,
                                  split_panel=split_panel, rejections=rejections)
            if (plan is None and side == "r" and route[0][0].endswith(".align")
                    and any(d.get("phase") == route[0][0] and d.get("obstacle") in ("Head_link", "body_link_5")
                            for d in rejections)):
                # Start the wrist turn outboard in the opposite direction to
                # the direct solution. This brings the elbow around the head
                # before the arm crosses into the cavity.
                tip, measured = self.robot.pose(side)
                phase, (point, wrist, jaw), ticks = route[0]
                counterturn = Rotation.from_rotvec(-.25 * (wrist * measured.inv()).as_rotvec()) * measured
                available_drop = max(0., point[2] - route[1][1][0][2] - .012)
                entry_panels = [box for panel in panels for box in (
                    split_panel_interval(panel, max_step_deg=1.) if panel["name"] in FLAPS[:2] else [panel])]
                for offset, descent in (((.035, .110, -.040), .040), ((.040, .075, .010), .040),
                                        ((.035, .110, -.040), 0.), ((.025, .160, -.065), .090)):
                    stage = (flap + ".align.outboard", (tip + offset, counterturn, self.current_jaw(side)), 192)
                    drop = min(descent, available_drop)
                    align = (phase, (point - drop * UP, wrist, jaw), ticks)
                    staged, bands = [stage, align, *route[1:]], [bounds[0], *bounds]
                    plan, _ = self.select(flap, side, [((label, offset, drop), staged, bands)], entry_panels,
                                          split_panel=target_split)
                    if plan is not None:
                        route, bounds = staged, bands
                        break
            if plan is None:
                continue
            self.attempts.manipulated.add(flap)
            split = next(i for i, p in enumerate(plan) if p[0].endswith(".sweep"))
            self.robot.execute_planned(plan[:split])
            following = self.probe_follows(flap, side, before)
            if not following and side == "l" and not self.tall_carton:
                # The wrist can hide the whole raised face on a short leaf.
                # Only extend a checked probe if no resting face is visible.
                for _ in range(2):
                    if self.carton.shallow_inner_angle(flap) is not None:
                        break
                    self.robot.execute_planned(plan[split:split+1])
                    split += 1
                    following = self.probe_follows(flap, side, before)
                    if following:
                        break
            if not following:
                self.tried_inner_routes.add((flap, label))
                if label[-1] != 151:
                    self.tried_inner_routes.add((flap, (*label, 151)))
                self.retry = self.retreat_probe(flap, side, bounds[split-1])
                return False
            if mobile and side == "r":
                self.follow_sweep(side, flap, plan[split:], bounds[split:])
            else:
                self.robot.execute_planned(plan[split:])
            opened = self.finish_inner_sweep(side, flap, route, bounds)
            if mobile and not opened and self.retry and side == "r":
                # A blade that slipped during the lift needs another
                # approach, even if the initial probe did follow.
                self.tried_inner_routes.add((flap, label))
                if label[-1] != 151:
                    self.tried_inner_routes.add((flap, (*label, 151)))
            return opened
        return False

    def finish_inner_sweep(self, side, flap, route, bounds):
        angle = self.carton.angle(flap)
        if self.moving_rim or (self.repositioned and self.tall_carton and side == "r"):
            # The wrist can obscure the far edge at the last waypoint.
            # Reobserve from settled frames before planning a recatch.
            samples = [angle]
            for _ in range(2):
                self.robot.wait(18, flap+".sweep.observe")
                samples.append(self.carton.angle(flap))
            visible = [a for a in samples if a is not None]
            angle = float(np.median(visible)) if visible else None
            self.attempts.record(flap, side, "opening", "visible" if visible else "unknown",
                                 angle_deg=angle, observed_deg=samples)
        if angle is not None and angle < 140. and not self.finish_braced_sweep(side, flap, route, bounds):
            if self.tall_carton:
                resting = self.carton.shallow_inner_angle(flap)
                if resting is not None and abs(resting) < 5.:
                    self.retry = self.park(side, start_leaf=flap, leaf_range=(-6., 10.))
            return False
        return self.release(side, flap, route, bounds)

    def right_inner_route(self, flap, before, config, dy, bite=0.):
        # Shift the right entry along the hinge and then blend back over the lift.
        _, route, bounds = self.articulated_inner_route("r", flap, config, before)
        for j, (name, (p, r, jaw), ticks) in enumerate(route):
            a = max(j - 3, 0)
            offset = blade_offset("r", "U", jaw) + [0.0, 0.0, config[6]]
            wr = Rotation.from_euler("y", -0.045 * max(0.0, 1.0 - a / 3)) * r
            point = p + r.apply(offset)
            point[1] += dy * max(0.0, 1.0 - a / 8)
            if j >= 3:
                point -= 0.016 * max(0.0, 1.0 - a / 3) * UP
                point[0] += np.interp(a, [0, 1, 3, 6], [-0.0055, -0.0045, -0.0035, 0.0])
                point[0] += bite * np.interp(a, [0, 2, 5, 8, 10], [0., .7, 1., 1., 0.])
            route[j] = name, (point - wr.apply(offset), wr, jaw), ticks
        return route, bounds

    def recatch_low_inner(self, side, flap, sweep, intervals, observed):
        def routes():
            poses = [(goal, band[flap]) for (name, goal, _), band in zip(sweep, intervals)
                     if name.endswith(".sweep")]
            for lead in (18., 24., 12.):
                index = min(range(len(poses)), key=lambda i: abs(np.mean(poses[i][1])-observed+lead))
                p, wrist, jaw = poses[index][0]
                for inset in (.022, .038):
                    entry = p + [inset, 0., .030]
                    band = {flap: (observed-lead-12., observed+7.)}
                    route = [(flap + ".recatch.align", (entry, wrist, jaw), 52)]
                    bounds = [band]
                    for i, (goal, interval) in enumerate(poses[index:]):
                        route.append((flap + ".recatch", goal, 36))
                        low, high = interval
                        bounds.append({flap: (min(low, band[flap][0]), max(high, observed+7.))}
                                      if i == 0 else {flap: interval})
                    yield (lead, inset), route, bounds

        plan, _ = self.select(flap, side, routes(), self.panels())
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        self.retrack(flap, side, "recatch")
        angle = self.carton.angle(flap)
        return angle is not None and angle > 140.

    def finish_rear(self, flap, angle):
        """Follow a lagging rear edge down at the measured wrist pose."""
        p, wrist = self.robot.pose("r")
        jaw = self.current_jaw("r")
        def routes():
            for dy in (.014, .008, .022):
                for dx in (-.009, -.005, -.002, .003):
                    step = np.array([dx, dy, -.017])
                    goal = (p + step, wrist, jaw)
                    yield (dx, dy), [(flap+".finish", goal, 128)], [{flap:(angle-8., 168.)}]
        plan, _ = self.select(flap, "r", routes(), self.panels())
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        self.robot.wait(32, flap+".finish.settle")
        self.retrack(flap, "r", "finish")
        angle = self.carton.angle(flap)
        return angle is not None and angle > 140.

    def catch_return(self, side, flap, sweep, intervals):
        """Back the pad off the loaded leaf while staying under the edge."""
        frame = self.carton
        start, attitude = self.robot.pose(side)
        target = frame.origin + frame.rotation.apply(start)
        rotation = frame.rotation * attitude
        for trial in range(6):
            angle = self.carton.angle(flap)
            # Pull sideways off the rear edge once it is beyond the
            # open equilibrium. Reversing the arc can pull it closed.
            if side == "r" and angle is not None and angle >= 150.:
                return True
            if side == "r" and angle is not None and 123. < angle <= 140.:
                if not self.finish_rear(flap, angle):
                    return False
                angle = self.carton.angle(flap)
            if angle is None or angle <= 140.:
                return False
            p, wrist = self.robot.pose(side)
            jaw = self.current_jaw(side)
            def backs():
                if side == "l":
                    for rise in (.041, .035, .045):
                        goal = (p + [.001, .024, rise], wrist, jaw)
                        yield 1, [(flap+".backoff", goal, 88)], [{flap:(108.,angle+6.)}]
                    return
                for count in (4, 3, 5):
                    trail = sweep[-count-1:-1][::-1]
                    entry = [(flap+".backoff", goal, 28) for _,goal,_ in trail]
                    bounds = [{flap:(min(124., angle-12.-i*6.), angle+5.)}
                              for i in range(count)]
                    yield count, entry, bounds
            plan, count = self.select(flap, side, backs(), self.panels())
            if plan is None:
                return True
            self.robot.execute_planned(plan)
            self.robot.wait(170, flap+".backoff.settle")
            self.retrack(flap, side, "backoff")
            held = self.carton.angle(flap)
            self.attempts.record(flap, side, "backoff", "clear" if held and held > 140. else "returning",
                                 angle_deg=held)
            if held is None or held < 100.:
                return False
            if held > 140.:
                self.robot.wait(96, flap+".backoff.observe")
                confirmed = self.carton.angle(flap)
                stable_floor = 147. if side == "r" else 140.
                if confirmed is not None and confirmed > stable_floor and abs(held-confirmed) <= 3.:
                    return True
                if confirmed is not None:
                    held = confirmed
            arc = [(flap+".recatch", goal, 72) for _,goal,_ in sweep[-count:]]
            bands = intervals[-count:]
            if side == "l":
                tip = frame.rotation.inv().apply(target - frame.origin)
                goal = (tip+[.003, -.006, -.009], frame.rotation.inv()*rotation, sweep[-1][1][2])
                arc = [(flap+".recatch", goal, 188)]
                bands = [{flap:(held-6., angle+7.)}]
            def recatches():
                yield count, arc, bands
                if side == "r":
                    # If the moving rear edge has reached the workspace limit,
                    # keep the last pad position nearer the hinge along the leaf.
                    for inset in (.006, .012, .018, .024):
                        adjusted = []
                        for i, (name, (p, wr, stroke), ticks) in enumerate(arc):
                            angle_rad = np.deg2rad(bands[i][flap][1] - 18.)
                            radial = np.array([0., -np.cos(angle_rad), np.sin(angle_rad)])
                            goal = (p - inset*(i+1)/count * radial, wr, stroke)
                            adjusted.append((name, goal, ticks))
                        yield (count, inset), adjusted, bands
                    # Close a little earlier to pick up a returning edge
                    # before it passes underneath the first nominal goal.
                    for dy in (-.010, -.015, -.020):
                        arc2 = [(name, (p+[0., dy*(1-i/count), .013*(1-i/count)], wr, jaw), ticks)
                                for i, (name,(p,wr,jaw),ticks) in enumerate(arc)]
                        yield (count, dy), arc2, bands
            plan, _ = self.select(flap, side, recatches(), self.panels())
            if plan is None:
                return False
            self.robot.execute_planned(plan)
            self.robot.wait(24, flap+".recatch.settle")
            self.retrack(flap, side, "recatch")
        return False

    def recatch_short_rear(self, flap, observed):
        """Slide under a returning edge from the side, then repeat the measured crest."""
        _, rear, bands = self.deep_outer_route("l", flap, 10., COMPACT_REAR_LEFT_SWEEPS[0])
        def paths():
            for lead in (42., 50., 35.):
                start = next(i for i in range(3, len(rear)) if bands[i][flap][1]-11. >= observed-lead)
                _, (point, wrist, jaw), _ = rear[start]
                path = [(flap+".recatch.align", (point+[-.052, 0., 0.], wrist, jaw), 80),
                        (flap+".recatch.seat", (point, wrist, jaw), 64)]
                ranges = [{flap: (observed-20., observed+6.)}]*2
                for (_, goal, _), band in zip(rear[start+1:], bands[start+1:], strict=True):
                    path.append((flap+".recatch.sweep", goal, 36))
                    lo, hi = band[flap]
                    ranges.append({flap: (lo, max(hi, observed+6.))})
                yield lead, path, ranges
        plan, _ = self.select(flap, "l", paths(), self.panels(), split_panel=flap)
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        angle = self.carton.angle(flap)
        lifted = angle is not None and angle >= 145.
        self.attempts.record(flap, "l", "recatch", "lifted" if lifted else "unconfirmed",
                             before_deg=observed, angle_deg=angle)
        return lifted

    def release(self, side, flap, sweep, intervals, catches=0):
        self.retrack(flap, side, "sweep")
        if flap == FLAPS[1] and side == "l":
            # Clear the opposite housing while the rear panel is still
            # supported above it. A returning panel can trap the brace.
            if not self.unbrace("r"):
                return False
            if not self.withdraw(side, flap):
                return False
            length, width, _ = self.carton.dimensions
            catch_rebound = length - 2*self.carton.inner_depth < .020 or (
                self.repositioned and width >= .28)
            samples = []
            for _ in range(6):
                self.robot.wait(60, flap+".observe")
                samples.append(self.carton.angle(flap))
                if (catch_rebound and samples[-1] is not None and 105. < samples[-1] < 138.
                        and catches < 3):
                    # The blade is clear of the side edge. Start the next
                    # pickup before the returning panel falls below vertical.
                    if self.recatch_short_rear(flap, samples[-1]):
                        return StabilizedOpening.release(self, side, flap, sweep, intervals, catches + 1)
                    break
                if len(samples) >= 3 and samples[-1] is not None:
                    if samples[-1] < 139. or (
                            all(a is not None for a in samples[-3:]) and np.ptp(samples[-3:]) <= 3.):
                        break
            stable = (all(a is not None and a > 140. for a in samples[-3:])
                      and np.ptp(samples[-3:]) <= 3. and self.attempts.hands_clear(flap, samples[-1]))
            self.attempts.record(flap, side, "release", "stable" if stable else "returning",
                                 observed_deg=samples)
            if stable:
                self.attempts.stable_angles[flap] = float(np.median(samples[-3:]))
                return True
            # The retreat has already cleared the falling edge. Reset at
            # the shallow entry angle rather than chasing it across the rim.
            self.robot.wait(880, flap+".return")
            self.retrack(flap, side, "return")
            resting = self.carton.angle(flap)
            if resting is not None and resting > 120. and self.park(side):
                # The retreating wrist can hide a wall after a large slide.
                # Refit with both arms clear before deciding whether the
                # rear leaf really returned. Require a fresh release test.
                observation = self.retrack(flap, side, "clear_view")
                if observation["updated"]:
                    clear_angles = []
                    for _ in range(3):
                        self.robot.wait(60, flap + ".observe")
                        angle = self.carton.angle(flap)
                        if angle is None or angle <= 140. or not self.attempts.hands_clear(flap, angle):
                            break
                        clear_angles.append(angle)
                    if len(clear_angles) == 3 and np.ptp(clear_angles) <= 3.:
                        self.attempts.record(flap, side, "release", "stable",
                                             observed_deg=clear_angles, hands_clear=True)
                        self.attempts.stable_angles[flap] = float(np.median(clear_angles))
                        return True
            self.retry = resting is not None and 0. <= resting <= 28. and self.park(side)
            return False
        if flap == FLAPS[3] or (flap == FLAPS[2] and not self.tall_carton):
            # A recatch can lift the leaf without making it self-supporting.
            # Retest before removing the low carton's opposite brace.
            for _ in range(1 if self.tall_carton else 4):
                ok = super().release(side, flap, sweep, intervals, early_recatch=True)
                supported = side in self.attempts.support
                self.retrack(flap, side, "recatch" if supported else "release")
                if not ok and not supported and flap == FLAPS[2]:
                    # A missed recatch leaves the wrist outside the lip.
                    # Clear the returning leaf before reloading the brace.
                    if self.park(side, start_leaf=flap, leaf_range=(-5., 165.)):
                        self.robot.wait(1100, flap + ".return")
                        resting = self.carton.shallow_inner_angle(flap)
                        self.retry = resting is not None and abs(resting) <= 5.
                if not ok or not supported:
                    break
            return ok
        if flap in FLAPS[:2]:
            if (not self.tall_carton and sweep is not None
                    and not self.catch_return(side, flap, sweep, intervals)):
                return False
            if flap == FLAPS[0] and "r" in self.sidewall_braces and not self.unbrace("r"):
                return False
            if not self.withdraw(side, flap):
                return False

            def observe_release():
                self.robot.wait(100, flap + ".settle")
                samples = []
                for _ in range(3):
                    self.robot.wait(60, flap + ".observe")
                    samples.append(self.carton.angle(flap))
                stable = all(a is not None and a > 140. for a in samples) and np.ptp(samples) <= 3.
                return samples, stable

            samples, stable = observe_release()
            if self.repositioned and stable:
                # A sidewall stop can remain close to a latched leaf.
                # Withdraw the free hands before confirming the release.
                cleared = False
                for hand in "lr":
                    if self.attempts.hands_clear(flap, samples[-1], hands=(hand,)):
                        continue
                    if hand in self.sidewall_braces and not self.unbrace(hand):
                        break
                    if hand in self.braces or hand in self.attempts.support:
                        break
                    if not self.attempts.hands_clear(flap, samples[-1], hands=(hand,)) and not self.park(hand):
                        break
                    cleared = True
                if cleared:
                    samples, stable = observe_release()
            ok = stable and self.attempts.hands_clear(flap, samples[-1])
            self.attempts.record(
                flap, side, "release", "stable" if ok else "returning", observed_deg=samples
            )
            if ok:
                self.attempts.stable_angles[flap] = float(np.median(samples))
            else:
                self.retrack(flap, side, "rebound")
                if (
                    flap == FLAPS[0]
                    and catches < 4
                    and samples[-1] is not None
                    and 100.0 < samples[-1] < 134.0
                    and self.recatch_front(side, flap, samples[-1])
                ):
                    return self.release(side, flap, sweep, intervals, catches + 1)
                if flap == FLAPS[1] and self.tall_carton:
                    # The upper wrist cannot cross a falling rear edge safely
                    # at this height. Stay outside until it returns to rest.
                    self.retry_outer(side, flap)
                    if self.retry:
                        # The route reached the latch. Reuse it in the new
                        # measured frame instead of changing the blade bite.
                        self.tried_outer_routes[(side, flap)].clear()
                    return False
                if (flap == FLAPS[1] and catches < 3
                        and self.finish_braced_sweep(side, flap, sweep, intervals)):
                    return self.release(side, flap, sweep, intervals, catches + 1)
                if flap == FLAPS[1]:
                    self.withdraw(side, flap, distance=.055)
                self.robot.wait(720, flap + ".return")
                self.retry = True
        else:
            angle = self.carton.angle(flap)
            if angle is None or angle < 140:
                return False
            p, r = self.robot.pose(side)
            jaw = self.current_jaw(side)
            toward = np.array([1.0 if side == "l" else -1.0, 0.0, 0.0])

            def paths():
                for x, z in (
                    (0.0, 0.105),
                    (0.025, 0.110),
                    (0.045, 0.105),
                    (0.055, 0.080),
                    (0.080, 0.060),
                    (0.105, 0.040),
                    (0.03, 0.085),
                    (0.0, 0.08),
                    (0.055, 0.045),
                ):
                    yield (x, z), [(flap + ".release", (p + x * toward + z * UP, r, jaw), 108)], [
                        {flap: (angle - 16, angle + 6)}
                    ]

            plan, _ = self.select(flap, side, paths(), self.panels())
            if plan is None:
                return False
            self.robot.execute_planned(plan)
            early_return = False
            if not self.tall_carton:
                # A returning low leaf can drop past the recatch approach
                # during the full settle interval. Detect its motion first.
                self.robot.wait(54, flap + ".settle")
                first = self.carton.angle(flap)
                self.robot.wait(56, flap + ".observe")
                angle = self.carton.angle(flap)
                early_return = (first is not None and angle is not None
                                and angle <= min(148., first-4.5))
                if not early_return:
                    self.robot.wait(130, flap + ".settle")
                    angle = self.carton.angle(flap)
            else:
                self.robot.wait(240, flap + ".settle")
                angle = self.carton.angle(flap)
            if not early_return and angle is not None and not self.attempts.hands_clear(flap, angle):
                tip, wr = self.robot.pose(side)
                paths2 = (
                    (h, [(flap + ".clear", (tip + h * UP, wr, jaw), 64)], None)
                    for h in (0.06, 0.04, 0.025)
                )
                plan, _ = self.select(flap, side, paths2, self.panels())
                if plan is not None:
                    self.robot.execute_planned(plan)
                    angle = self.carton.angle(flap)
            ok = not early_return and angle is not None and angle > 140 and self.attempts.hands_clear(flap, angle)
            if not ok and angle is not None and (early_return or angle <= 140):
                if early_return:
                    self.attempts.record(flap, side, "release", "returning", angle_deg=angle)
                self.retrack(flap, side, "rebound")
                if (not self.tall_carton and catches < 3 and 100. < angle <= 148.
                        and self.recatch_low_inner(side, flap, sweep, intervals, angle)):
                    return self.release(side, flap, sweep, intervals, catches+1)
                self.robot.wait(800, flap + ".return")
                self.retry = True
            if ok:
                self.attempts.stable_angles[flap] = angle
            self.attempts.record(flap, side, "release", "stable" if ok else "returning", angle_deg=angle)
        self.retrack(flap, side, "release")
        return ok


class CompactStabilizedOpening(StabilizedOpening):
    """Brace the short carton and use the press-and-lift seam sequence."""

    def __init__(self, robot, visual, attempts, *, free_carton=False):
        super().__init__(robot, visual, attempts)
        self.free_carton = free_carton

    def brace_routes(self, flap, side):
        if flap == FLAPS[3]:
            yield from self.front_edge_brace_routes(flap, side)
            return
        length, width, height = self.carton.dimensions
        # The rear sweep pivots a short box around a sidewall stop.
        # Load the opposite front rim from above to resist that turn.
        if self.free_carton and flap == FLAPS[0]:
            yield from self.sidewall_routes(flap, side)
        rear = flap == FLAPS[0]
        surface = self.carton.visual.table_z + height + (.0135 if rear else .006)
        anchors = ((.995, .74), (.98, .82), (.98, .68), (.96, .91)) if rear else (
            (.98, -.78), (.98, -.69), (.98, -.55))
        if self.free_carton and flap == FLAPS[1]:
            # Seat nearer the front corner, away from the rear leaf.
            anchors = ((.98, -.88), *anchors)
        for across, station in anchors:
            x, y = across * length / 2, station * width / 2
            orientations = (
                ((-86., -.065, .020), (-86., -.065, .014), (-78., -.20, .014), (-65., 0., .014))
                if rear else ((-80., -.065, 0.), (-72., -.065, 0.), (-56., -.12, .005), (-60., -.15, 0.), (-65., -.065, .003),
                              (-52., -.05, .008), (-63., 0., .010))
            )
            for roll, pitch, jaw in orientations:
                wrist = wrist_frame(np.array([-1., 0., pitch]), FORWARD, -roll)
                load = -.007 if rear else -.004
                if self.free_carton and not rear:
                    # Allow for additional yaw as the rear leaf
                    # rebounds against the anchored front corner.
                    load -= .002
                    load += np.interp(-self.carton.visual.yaw, np.deg2rad([0., 1., 4., 6.]),
                                      (0., .0015, .0015, 0.))
                route = [
                    (flap + ".brace." + phase,
                     blade_goal(side, "D", [x, y, surface+z], wrist, jaw,
                                offset=(0., -.002, .0298)),
                     ticks)
                    for phase, z, ticks in (
                        ("approach", .09, 200), ("lower", .025, 100),
                        ("seat", .006, 64), ("load", load, 108),
                    )
                ]
                yield (x, y, roll, pitch, jaw), route, None

    def front_edge_brace_routes(self, flap, side):
        """Hold the open left leaf on a moving box or the front edge on a fixed box."""
        leaf = FLAPS[0]
        hinge = self.carton.hinge_position(leaf)
        half, depth = self.carton.panel_dimensions(leaf)
        angle = np.deg2rad(self.attempts.stable_angles[leaf])
        radial = np.cos(angle)*FORWARD + np.sin(angle)*UP
        if self.free_carton:
            # Load the already open left panel against its hinge stop.
            # This keeps both wrists on their own side of the narrow cavity.
            left = FLAPS[2]
            angle = self.carton.angle(left)
            if angle is None:
                angle = self.attempts.stable_angles.get(left)
            if angle is None or angle < 140.:
                return
            hinge = self.carton.hinge_position(left)
            half, depth = self.carton.panel_dimensions(left)
            wrist = Rotation.from_rotvec([-.84977, 1.35079, 1.47187])
            for station in (-.75, -.65):
                point = hinge + [-.79*depth, station*half, 0.]
                path = [
                    (flap+".brace."+phase,
                     blade_goal(side, "U", point+[dx, 0., z], wrist, .04,
                                (.000466, -.0045, -.027)), ticks)
                    for phase, dx, z, ticks in (
                        ("approach", 0., .120, 220), ("lower", 0., .065, 110),
                        ("seat", 0., .044, 70), ("load", -.007, .017, 125))
                ]
                yield ("left_panel", station), path, None
            return
        for fraction in (.94, .86):
            point = hinge + fraction*depth*radial + [half, .0015, -.0026]
            for tilt in (.6, .45, .8, .3, .15):
                for roll in (48., 56., 40., 65.):
                    wrist = wrist_frame(FORWARD+tilt*UP, np.array([1., 0., 0.]), roll)
                    jaw = .039
                    offset = (-.003, -.004, -.0298)
                    route = [
                        (flap+".brace."+phase,
                         blade_goal(side, "U", point+[x, y, z], wrist, jaw, offset), ticks)
                        for phase, x, y, z, ticks in (
                            ("approach", .025, -.065, .072, 220),
                            ("lower", .025, -.045, .005, 120),
                            ("seat", .013, 0., 0., 96),
                            ("load", -.001, 0., 0., 84))
                    ]
                    label = ("front_edge", fraction, tilt, roll, jaw, "U")
                    yield label, route, None
                    # Clear the front leaf before the cross-body reach.
                    for offset in ((-.18, 0., .08), (-.105, -.02, .07), (-.16, .04, .12)):
                        p, rotation, stroke = route[0][1]
                        via = (flap+".brace.stage", (p+offset, rotation, stroke), 190)
                        yield (*label, offset), [via, *route], None

    def cavity_obstacles(self):
        # Keep the padded housings above the observed table in the entire
        # bracing corridor. The flat keep-out panel has its top at table_z.
        table = dict(name="TableSurface", hinge=[0., -.34, self.carton.visual.table_z-.006],
                     angle=0., inward_sign=1, flap_axis="y", half_width=.43, depth=.68)
        return [*self.panels(), table]

    def unbrace(self, side):
        flap = self.braces.get(side)
        if flap != FLAPS[3]:
            return super().unbrace(side)
        tip, wrist = self.robot.pose(side)
        jaw = self.current_jaw(side)
        _, rest = self.ready[side]

        def routes():
            if self.free_carton:
                for rise in (.12, .09, .06):
                    yield ("panel_exit", rise), [
                        (flap+".unbrace", (tip+rise*UP, wrist, jaw), 160),
                    ], None
                return
            for blend in (.35, .55, .20, 0.):
                tilt = Rotation.from_rotvec(blend*(rest*wrist.inv()).as_rotvec())*wrist
                for dy, dz in ((-.065, .060), (-.075, .035), (-.080, 0.), (-.085, -.025)):
                    for dx in (-.06, -.035, -.015, .005):
                        path = [
                            (flap+".unbrace.clear", (tip+[.025, -.010, 0.], wrist, jaw), 90),
                            (flap+".unbrace", (tip+[.025, dy, dz], wrist, jaw), 120),
                            (flap+".unbrace.away", (tip+[dx, dy, dz], wrist, jaw), 160),
                        ]
                        if blend:
                            path.append((flap+".unbrace.park", (tip+[-.160, dy, dz], tilt, jaw), 160))
                        yield ("withdraw", dx, dy, dz, blend), path, None
        panels = self.cavity_obstacles()
        if self.free_carton:
            panels = [box for panel in panels for box in (
                split_panel_interval(panel, max_step_deg=1.) if panel["name"] in FLAPS else [panel])]
        plan, _ = self.select(flap, side, routes(), panels)
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        self.robot.wait(36, flap+".unbrace.settle")
        del self.braces[side]
        self.retrack(flap, side, "unbrace")
        return True

    def outer_route(self, side, flap, start_angle, config):
        extra = config[6] if len(config) == 7 else 0.
        nominal = config[:6] if extra else config
        _, route, intervals = super().outer_route(side, flap, start_angle, nominal)
        if len(nominal) == 6:
            if flap == FLAPS[1]:
                # Blend from the shallow entry into the compact finish
                # after vertical. Keep the pad on the moving free edge.
                _, rear, bands = self.deep_outer_route(
                    side, flap, start_angle, COMPACT_REAR_LEFT_SWEEPS[0])
                rear_angles = np.array([b[flap][1]-11. for b in bands[3:]])
            # Keep the short claw beneath the edge until the tilt starts.
            for i in range(2, len(route)):
                phase, (point, wrist, jaw), ticks = route[i]
                angle = intervals[i][flap][1]-18.
                bias = np.interp(angle, [15., 40., 82.], [.002, .003, 0.])
                point = point + [bias, 0., 0.]
                if self.free_carton and flap == FLAPS[1]:
                    # A short leaf's top-face ray overstates its hinge angle.
                    # Lower the entry under the lip, blending out on lift.
                    point -= .0025 * np.interp(angle, (14., 36.), (1., 0.)) * UP
                    # Raise the contact radius through vertical. A short lever
                    # pushes the carton sideways before the hinge turns.
                    lift = np.interp(angle, (45., 72., 96., 120.), (0., 1., 1., 0.))
                    point += lift * np.array([.003, -.003, .011])
                    # When the front sweep turns the far left corner
                    # towards the blade, roll higher and ease off the
                    # side load rather than pivoting about the brace.
                    skew = self.carton.dimensions[1] * np.sin(self.carton.visual.yaw) / 2
                    relief = np.clip(skew - BOARD_THICKNESS, 0., BOARD_THICKNESS / 2)
                    point += lift * relief * np.array([-1., 0., 1.])
                if extra:
                    weight = 1. if i == 2 else np.interp(angle, (14., 65.), (1., 0.))
                    adjustment = [extra, .004, -.65*extra] if extra > 0. else [0., .002, extra]
                    point = point + weight * np.array(adjustment)
                if self.free_carton and flap == FLAPS[0]:
                    # Keep the finite pad under the edge through the change
                    # from lifting to rolling the short leaf over its crest.
                    seat = np.interp(angle, (34., 58., 84., 112.), (0., 1., 1., 0.))
                    crest = np.interp(angle, (106., 130., 145.), (0., 1., .45))
                    point += seat*np.array([.006, .011, .008]) + crest*np.array([.004, .014, .010])
                if flap == FLAPS[0] and nominal[4] == .72 and angle > 90.:
                    weight = np.interp(angle, (90., 144.), (0., 1.))
                    point = point + weight * np.array([-.008, .005, .002])
                if flap == FLAPS[1] and angle > 95.:
                    target = float(np.interp(angle, [95., 144.], [95., 158.]))
                    key = np.interp(target, rear_angles, np.arange(3, len(rear)))
                    j = min(int(key), len(rear)-2)
                    pa, wa, _ = rear[j][1]
                    pb, wb, _ = rear[j+1][1]
                    f = key-j
                    p = (1-f)*pa + f*pb - [.005, 0., 0.]
                    wr = Rotation.from_rotvec(f*(wb*wa.inv()).as_rotvec())*wa
                    w = np.interp(angle, [95., 144.], [0., 1.])
                    point = (1-w)*point + w*p
                    if self.free_carton:
                        point[0] += np.interp(angle, (95., 113., 130., 144.), (0., .003, .003, 0.))
                    wrist = Rotation.from_rotvec(w*(wr*wrist.inv()).as_rotvec())*wrist
                    low, high = intervals[i][flap]
                    intervals[i] = {flap: (low, max(high, target+11.))}
                route[i] = phase, (point, wrist, jaw), ticks
        return config, route, intervals

    def outer_routes(self, side, flap, start_angle):
        if side == "l" and flap == FLAPS[1]:
            for config in (
                (-.24, -.10, -68., .006, .79, -94.),
                (-.24, -.10, -68., .006, .82, -94.),
                (-.29, .10, -63., .004, .80, -94.),
                (-.24, .10, -68., .006, .79, -94.),
            ):
                yield self.outer_route(side, flap, start_angle, config)
            yield self.deep_outer_route(side, flap, start_angle, COMPACT_REAR_LEFT_SWEEPS[2])
        if side == "l" and flap == FLAPS[0]:
            if self.free_carton:
                for finish in (-76., -80., -94.):
                    yield self.outer_route(side, flap, start_angle,
                                           (-.29, -.10, -63., .004, .80, finish, -.006))
            yield self.outer_route(side, flap, start_angle, (-.29, -.10, -63., .004, .80, -94.))
            for extra in (-.006, -.004, .005, .008):
                yield self.outer_route(side, flap, start_angle,
                                       (-.29, -.10, -63., .004, .80, -94., extra))
            for pitch, yaw, roll, bite, rad, finish in (
                (-.24, -.10, -68., .006, .79, -94.),
                (-.29, -.10, -63., .004, .72, -94.),
            ):
                yield self.outer_route(side, flap, start_angle, (pitch, yaw, roll, bite, rad, finish))
            # Approach nearer the free edge on the short lid so the blade
            # doesn't press sideways against the outer face of the wall.
            for index in (5, 0, 3, 6):
                nominal = OUTER_SWEEPS["l"]["compact"][index]
                yield self.deep_outer_route(side, flap, start_angle, nominal)
                for pitch, bite in ((-.045, .013), (-.065, .012)):
                    config = (nominal[0], nominal[1]+pitch, *nominal[2:7],
                              bite, *nominal[8:])
                    yield self.deep_outer_route(side, flap, start_angle, config)
        if flap == FLAPS[1]:
            for config in COMPACT_REAR_LEFT_SWEEPS[:2]:
                yield self.deep_outer_route(side, flap, start_angle, config)

    def deep_outer_route(self, side, flap, start_angle, config):
        label, route, intervals = super().deep_outer_route(side, flap, start_angle, config)
        # Let the corner pass above the rigid side wall at insertion, and
        # reduce the rate of lateral loading once the leaf starts moving.
        adjusted = []
        for (phase, (p, wrist, jaw), ticks), bounds in zip(route, intervals):
            upper = bounds[flap][1]
            lift = (.004 if flap == FLAPS[0] else -.005) * np.interp(upper, (20., 48.), (1., 0.))
            if phase.endswith(".probe"):
                ticks = 52
            advance = np.zeros(3)
            if flap == FLAPS[0] and phase.endswith(".sweep"):
                weight = np.interp(upper-11., (47., 61., 83., 109.), (0., 1., 1., 0.))
                advance = weight * np.array([0., .012, .008])
                if upper <= 101.:
                    ticks = 60
            adjusted.append((phase, (p+lift*UP+advance, wrist, jaw), ticks))
        return label, adjusted, intervals

    def open_outer(self, side, flap):
        rear_retry = self.free_carton and flap == FLAPS[1]
        tried = self.tried_outer_routes.setdefault((side, flap), set()) if rear_retry else set()
        for _ in range(4):
            before = self.carton.angle(flap)
            if before is None or not 0. <= before <= 28.:
                return False
            routes = (item for item in self.outer_routes(side, flap, before-3.) if item[0] not in tried)
            plan, config = self.select(flap, side, routes, self.panels())
            if plan is None:
                return False
            tried.add(config)
            _, route, bands = self.outer_route(side, flap, before-3., config)
            probe = next(i for i, p in enumerate(plan) if p[0].endswith(".sweep"))
            if flap == FLAPS[1]:
                self.robot.execute_planned(plan[:2])
                self.retrack(flap, side, "before_insert", max_step_m=.012 if self.free_carton else None)
                insertion, _ = self.select(
                    flap, side, [(config, route[2:probe], bands[2:probe])], self.panels())
                if insertion is None:
                    return False
                self.robot.execute_planned(insertion)
            else:
                first_probe = next(i for i, p in enumerate(plan) if p[0].endswith(".probe"))
                self.robot.execute_planned(plan[:first_probe])
                # Under a loaded sidewall stop, a single insertion cannot
                # account for a wall fit displaced by several centimetres.
                self.retrack(flap, side, "after_insert", max_step_m=.012 if self.free_carton else None)
                if not self.brace_in_range():
                    return False
                follow, _ = self.select(
                    flap, side, [(config, route[first_probe:probe], bands[first_probe:probe])],
                    self.panels())
                if follow is None:
                    return False
                self.robot.execute_planned(follow)
            following = self.attempts.follows(flap, side, before)
            if not following and self.carton.angle(flap) is None:
                self.robot.execute_planned(plan[probe:probe+1])
                probe += 1
                following = self.attempts.follows(flap, side, before)
            if self.free_carton and not following:
                following = self.probe_follows(flap, side, before)
                if not following:
                    self.retry = self.retreat_probe(flap, side, bands[probe-1])
                    return False
            self.retrack(flap, side, "after_probe" if following else "miss")
            if not self.brace_in_range():
                return False
            if not following:
                # Do not sweep from a stale brace after the carton has
                # moved into the clearance available at shallow insertion.
                if flap == FLAPS[0]:
                    tip, wrist = self.robot.pose(side)
                    jaw = self.current_jaw(side)
                    backed_out = [(flap+".probe.retreat", (tip+[-.036, 0., .026], wrist, jaw), 104)]
                    safe, _ = self.select(flap, side, [("probe_retreat", backed_out, None)], self.panels())
                    if safe is None:
                        return False
                    self.robot.execute_planned(safe)
                    self.retrack(flap, side, "after_probe_retreat")
                continue
            if self.free_carton and flap == FLAPS[0]:
                cuts = tuple(i for i in range(probe+1, len(route)+1)
                             if i == len(route) or bands[i-1][flap][1] >= 122. or (i-probe) % 2 == 0)
            elif rear_retry:
                # The short rear leaf can slip off the corner during the
                # roll. Re-estimate its hinge before committing to the crest.
                cuts = tuple(i for i in range(probe+1, len(route)+1)
                             if i == len(route) or (i-probe) in (3, 6) or bands[i-1][flap][1] >= 111.)
            else:
                cuts = (min(probe+3, len(route)), min(probe+6, len(route)), len(route))
            crest_angle = None
            for end in dict.fromkeys(cuts):
                if probe == end:
                    continue
                segment = route[probe:end]
                if self.free_carton and flap == FLAPS[1] and end == len(route):
                    # A forward turn about the loaded right corner carries
                    # the rear edge away from the rising left blade.
                    relief = np.interp(-self.carton.visual.yaw, np.deg2rad([6., 10.]), [0., .004])
                    segment = [(name, (p-[relief*min((k+1)/3., 1.), 0., 0.], wr, jaw), ticks)
                               for k, (name, (p, wr, jaw), ticks) in enumerate(segment)]
                tail, _ = self.select(flap, side, [(config, segment, bands[probe:end])],
                                      self.panels())
                if tail is None:
                    return False
                self.robot.execute_planned(tail)
                probe = end
                if end != len(route):
                    self.retrack(flap, side, "mid_sweep")
                    observed = self.carton.angle(flap)
                    brace_side = "r" if side == "l" else "l"
                    if brace_side in self.braces and not self.brace_in_range():
                        return False
                    if (self.free_carton and flap == FLAPS[0]
                            and observed is not None and observed >= 104.):
                        if not self.unbrace(brace_side):
                            return False
                        crest_angle = self.finish_short_crest(side, flap)
                        break
                    if rear_retry and observed is not None and observed >= 96.:
                        crest_angle = self.finish_short_crest(side, flap)
                        break
                    if observed is not None and observed < 28.:
                        break
            angle = crest_angle if crest_angle is not None else self.carton.angle(flap)
            self.attempts.record(flap, side, "opening", "visible" if angle is not None else "unknown",
                                 angle_deg=angle)
            if angle is None:
                return False
            if rear_retry and 100. < angle < 140.:
                # The opener has slipped below the short rear leaf. Clear the
                # opposite housing while the observed leaf is still up, before
                # a recatch can drive the returning leaf across the brace.
                self.retrack(flap, side, "before_return")
                if self.unbrace("r") and self.withdraw(side, flap):
                    self.robot.wait(880, flap + ".return")
                    self.retrack(flap, side, "return")
                    resting = self.carton.angle(flap)
                    self.retry = resting is not None and 0. <= resting <= 28. and self.park(side)
                return False
            finish = config[:6] if len(config) == 7 else config
            if angle >= 140. or (angle >= 78. and (
                    self.finish_outer(side, flap, finish, angle)
                    or self.finish_braced_sweep(side, flap, route, bands))):
                released = self.release(side, flap, route, bands)
                if rear_retry and self.retry:
                    tried.discard(config)
                return released
            if rear_retry:
                # A failed crest can turn the box while the stop is still
                # loaded. Park the opener and reacquire the brace on retry.
                self.retry_outer(side, flap)
                self.retry = self.retry and self.park(side, start_leaf=flap, leaf_range=(0., 28.))
                self.probe_retreat_blocked = not self.retry
                return False
        return False

    def finish_short_crest(self, side, flap):
        """Advance from the measured blade pose while the short leaf follows."""
        angle = self.carton.angle(flap)
        stalled = 0
        terminal = 146. if flap == FLAPS[1] else 152.
        for _ in range(12):
            if angle is None or angle < 95. or angle >= terminal:
                break
            tip, wrist = self.robot.pose(side)
            jaw = self.current_jaw(side)
            hinge = self.carton.hinge_position(flap)
            corner = blade_offset(side, "U", jaw)
            if flap == FLAPS[1]:
                corner = corner + [.0004, -.004, -.024]
            radius = tip + wrist.apply(corner) - hinge
            # Rotate the present contact around the observed hinge, rather
            # than sending the pad to the free edge of a nominal full arc.
            paths = []
            for advance in (7., 4.):
                turn = advance if flap == FLAPS[0] else -advance
                arc = Rotation.from_euler("x", turn, degrees=True).apply(radius) - radius
                bite = .0025 * stalled * np.array([1. if side == "l" else -1., 0., 0.])
                if flap == FLAPS[1]:
                    # Correct lateral drift from the measured pad, before it
                    # slips off the short rear edge during the crest.
                    half_span, _ = self.carton.panel_dimensions(flap)
                    overlap = radius[0] + half_span
                    # As the flap slopes away the pad bears on its face.
                    # Ease the lateral feed to avoid turning the carton.
                    feed = np.interp(angle, (115., 130.), (.006, .0035))
                    bite[0] = np.clip(.014 - overlap, 0., feed)
                goal = (tip + arc + bite, wrist, jaw)
                paths.append((advance, [(flap+".crest", goal, 58)],
                              [{flap: (angle-8., angle+advance+7.)}]))
            plan, _ = self.select(flap, side, paths, self.panels(), split_panel=flap)
            if plan is None:
                break
            self.robot.execute_planned(plan)
            self.retrack(flap, side, "crest", max_step_m=.015)
            observed = self.carton.angle(flap)
            if observed is None and self.repositioned:
                # The short panel can be visible as a narrow strip beside
                # the wrist during the crest. Check its finite face close
                # to the last measured angle before advancing again.
                observed = self.carton.visual.probe_angle(
                    flap, angle_range=(angle - 5., min(angle + 18., 165.)),
                )
            stalled = stalled + 1 if observed is None or observed < angle+1. else 0
            self.attempts.record(flap, side, "sweep_feedback", "stalled" if stalled else "visible",
                                 before_deg=angle, angle_deg=observed)
            angle = observed
            if stalled >= 3:
                break
        return angle

    def settle_rear_crest(self, side, flap):
        """Follow a returning short leaf on the same measured hinge arc."""
        for _ in range(5):
            angle = self.carton.angle(flap)
            if angle is None or angle <= 140.:
                return False
            p, wrist = self.robot.pose(side)
            jaw = self.current_jaw(side)
            corner = blade_offset(side, "U", jaw) + [.0004, -.004, -.024]
            radius = p + wrist.apply(corner) - self.carton.hinge_position(flap)
            paths = []
            for turn in (19., 22.):
                delta = Rotation.from_euler("x", turn, degrees=True).apply(radius) - radius
                # Re-seat laterally while unloaded. A second rebound can
                # otherwise move the side edge past the corner of the pad.
                span, _ = self.carton.panel_dimensions(flap)
                seat = np.clip(.013 - (radius[0] + span), 0., .007)
                goal = (p + delta + [seat, 0., .003], wrist, jaw)
                paths.append((turn, [(flap+".backoff", goal, 88)], [{flap: (108., angle+6.)}]))
            plan, _ = self.select(flap, side, paths, self.panels())
            if plan is None:
                return False
            self.robot.execute_planned(plan)
            self.robot.wait(170, flap+".backoff.settle")
            self.retrack(flap, side, "backoff")
            held = self.carton.angle(flap)
            if held is None or held < 108.:
                return False
            if held > 140.:
                self.robot.wait(96, flap+".backoff.observe")
                confirmed = self.carton.angle(flap)
                if confirmed is not None and confirmed > 140. and abs(held-confirmed) <= 3.:
                    return True
            lifted = self.finish_short_crest(side, flap)
            if lifted is None or lifted <= 140.:
                return False
        return False

    def brace_in_range(self):
        x, y = self.anchor[:2]
        contact = self.carton.origin + self.carton.rotation.apply([x, y, 0.])
        return np.linalg.norm(contact-self.anchor_world) < .012

    def release(self, side, flap, sweep, intervals):
        if self.free_carton and flap == FLAPS[1]:
            # Check for rebound while the rim is still braced and the
            # opening pad can follow the same edge without crossing it.
            if not self.settle_rear_crest(side, flap):
                return False
            return super().release(side, flap, sweep, intervals)
        self.retrack(flap, side, "sweep")
        if flap in FLAPS[:2]:
            for trial in range(5):
                if not self.withdraw(side, flap):
                    return False
                samples = []
                for _ in range(5):
                    self.robot.wait(60, flap + ".observe")
                    samples.append(self.carton.angle(flap))
                    if len(samples) >= 3 and samples[-1] is not None and (
                            samples[-1] <= 145. or
                            (all(a is not None for a in samples[-3:]) and np.ptp(samples[-3:]) <= 3.)):
                        break
                stable = (all(a is not None and a > 140. for a in samples[-3:])
                          and np.ptp(samples[-3:]) <= 3.)
                if (self.free_carton and flap == FLAPS[0] and stable
                        and not self.attempts.hands_clear(flap, samples[-1])):
                    brace_side = "r" if side == "l" else "l"
                    if not self.unbrace(brace_side):
                        return False
                    if not self.attempts.hands_clear(flap, samples[-1], hands=(brace_side,)):
                        if not self.park(brace_side):
                            return False
                    if not self.attempts.hands_clear(flap, samples[-1], hands=(side,)):
                        if not self.park(side):
                            return False
                    samples = []
                    for _ in range(3):
                        self.robot.wait(60, flap+".observe")
                        samples.append(self.carton.angle(flap))
                    stable = (all(a is not None and a > 140. for a in samples)
                              and np.ptp(samples) <= 3.)
                stable = stable and self.attempts.hands_clear(flap, samples[-1])
                self.attempts.record(flap, side, "release", "stable" if stable else "returning",
                                     observed_deg=samples)
                self.retrack(flap, side, "release")
                if stable:
                    self.attempts.stable_angles[flap] = float(np.median(samples[-3:]))
                    return True
                held = self.carton.angle(flap)
                if (held is None or held < 78. or held > 145. or trial == 4
                        or not self.brace_in_range()
                        or not (self.recatch_front(side, flap, held)
                                or self.finish_braced_sweep(side, flap, sweep, intervals))):
                    return False
            return False
        ok = Opening.release(self, side, flap, sweep, intervals)
        self.retrack(flap, side, "recatch" if side in self.attempts.support else "release")
        return ok

    def open_pressed_left(self, depression):
        flap, pressed = FLAPS[2:]
        before = self.carton.shallow_inner_angle(flap)
        if before is None or abs(before) >= 5.:
            return False
        correction = np.clip(self.left_edge_offset(), -.0025, .0025) if self.free_carton else 0.
        panels = [dict(p, angle=(depression-4., depression+5.)) if p["name"] == pressed
                  else p for p in self.panels()]

        def entry_panels(obstacles):
            # Link 6 passes the opened front leaf while the blade slides
            # along the seam. Cover its full interval in short sectors.
            if not self.free_carton:
                return obstacles
            return [box for panel in obstacles for box in (
                split_panel_interval(panel, max_step_deg=1.) if panel["name"] == FLAPS[0]
                else (panel,))]

        panels = entry_panels(panels)

        def routes():
            for config in COMPACT_LEFT_INNER_SWEEPS:
                for seating, slide, bite in (
                    # Slide away from the pressing pad before lifting. A
                    # straight insertion drags the compact free carton.
                    *(((.014, (.009, -.020), .007), (.014, (.009, -.017), .007),
                       (.014, (.009, -.014), .007)) if self.free_carton else ()),
                    (.018, (.009, 0.), .007), (.018, (.009, 0.), .004),
                    (.014, (.009, -.020), .007), (.014, (.009, 0.), .007),
                    (.020, (.019, 0.), .007), (.016, (.018, -.008), .007),
                    (.010, (.023, .020), .004), (.008, (.019, .025), .004),
                    (.007, (.023, 0.), 0.), (.006, (.011, .018), 0.),
                    (.004, (.011, 0.), 0.), (0., (0., 0.), 0.),
                ):
                    if seating + config[5] + .003 > self.carton.inner_depth*np.sin(np.deg2rad(-depression)):
                        continue
                    _, route, intervals = self.articulated_inner_route(
                        "l", flap, config, before, compact_entry=True,
                        seating=seating, approach_slide=slide)
                    if self.free_carton:
                        corner = blade_offset("l", "U", config[7])+[0., 0., config[6]]
                        turned = []
                        for i, (phase, (p, wrist, jaw), ticks) in enumerate(route):
                            w = np.interp(i, (6, 8, 10), (1., .45, 0.))
                            tilt = Rotation.from_rotvec(w*np.array([.056, -.018, .046]))*wrist
                            p = p+wrist.apply(corner)-tilt.apply(corner)
                            p[0] -= np.interp(i, (3, 4, 5, 7, 9, 12), (.001, .004, .003, .003, .002, 0.))
                            turned.append((phase, (p, tilt, jaw), ticks))
                        route = turned
                    # Once beneath the edge, feed the blade toward the hinge.
                    # The shallow lift otherwise loses its bite as the light
                    # box moves a few millimeters toward the pressing hand.
                    for i, (phase, (point, wrist, jaw), ticks) in enumerate(route):
                        if self.free_carton:
                            point = point + [correction*np.interp(i, [9, 14], [1., 0.]), 0., 0.]
                            route[i] = phase, (point, wrist, jaw), ticks
                        if phase.endswith((".probe", ".sweep")):
                            upper = intervals[i][flap][1]
                            amount = bite * np.interp(upper, (6., 28., 68., 85.), (0.5, 1., 1., 0.))
                            if self.free_carton:
                                amount += np.interp(upper, (6., 9., 15., 40., 68., 85.),
                                                    (0., .001, .007, .010, .006, 0.))
                            route[i] = phase, (point - [amount, 0., 0.], wrist, jaw), ticks
                    yield (config, seating, slide, bite), route, intervals

        for config, route, intervals in routes():
            probe = next(i for i, p in enumerate(route) if p[0].endswith(".sweep"))
            prefixes = (((config, cut), route[:cut], intervals[:cut])
                        for cut in (probe + 5, probe + 4, probe + 3, probe + 2))
            plan, label = self.select(flap, "l", prefixes, panels)
            if plan is None:
                continue
            _, split = label
            self.attempts.manipulated.add(flap)
            seat = next(i for i, p in enumerate(plan) if p[0].endswith(".probe"))
            self.robot.execute_planned(plan[:seat])
            self.retrack(flap, "l", "seam_seated")
            anchored = [dict(p, angle=(depression-4., depression+5.)) if p["name"] == pressed
                        else p for p in self.panels()]
            lift, _ = self.select(
                flap, "l", [(config, route[seat:split], intervals[seat:split])], entry_panels(anchored))
            if lift is None:
                return False
            self.robot.execute_planned(lift[:probe-seat])
            following = self.attempts.follows(flap, "l", before)
            if not following and self.carton.angle(flap) is not None:
                if self.free_carton:
                    following = self.probe_follows(flap, "l", before)
                    if not following:
                        self.retreat_probe(flap, "l", intervals[probe-1])
                        return False
                else:
                    self.retrack(flap, "l", "miss")
                    return False
            self.robot.execute_planned(lift[probe-seat:])
            if self.free_carton:
                self.retrack(flap, "l", "before_press_park", max_step_m=.018)
            release_band = (min(-28., depression-4.), 8.)
            if not self.park("r", start_leaf=pressed, leaf_range=release_band,
                             releasing_press=self.free_carton):
                if not self.free_carton:
                    return False
                self.robot.wait(36, pressed + ".press.observe")
                self.retrack(flap, "l", "press_recovery", max_step_m=.018)
                if not self.park("r", start_leaf=pressed, leaf_range=release_band, releasing_press=True):
                    return False
            self.retrack(flap, "l", "after_press_park")
            # With a rejected wrist calibration the head can lose sight of
            # the near-vertical leaf. Keep the checked sweep in short steps
            # until the same visual follow test can see it past the wrist.
            while not following and not self.attempts.follows(flap, "l", before):
                if self.carton.angle(flap) is not None or split >= len(route):
                    if self.free_carton:
                        self.retreat_probe(flap, "l", intervals[min(split, len(intervals))-1])
                    return False
                step, _ = self.select(flap, "l", [(config, route[split:split+1],
                                                   intervals[split:split+1])], self.panels())
                if step is None:
                    return False
                self.robot.execute_planned(step)
                split += 1
            if split < len(route):
                tail, _ = self.select(
                    flap, "l", [(config, route[split:], intervals[split:])], self.panels())
                if tail is None:
                    return False
                self.robot.execute_planned(tail)
            self.retrack(flap, "l", "after_inner_sweep")
            angle = self.carton.angle(flap)
            self.attempts.record(flap, "l", "opening", "visible" if angle is not None else "unknown",
                                 angle_deg=angle)
            if angle is None or (angle < 140. and not self.finish_braced_sweep("l", flap, route, intervals)):
                return False
            return self.release("l", flap, route, intervals)
        return False

    def open_carton(self):
        front, back = FLAPS[:2]
        for flap in (front, back):
            if flap == back and not self.park("l"):
                return False
            if not self.stabilize_for(flap, "r"):
                return False
            limit = 6 if self.free_carton and flap == back else 3
            for trial in range(limit):
                self.retry = False
                self.retrack(flap, "l", "before_open")
                ok = self.open_outer("l", flap)
                if ok and "l" in self.attempts.support:
                    ok = self.free_support("l")
                if ok or "l" in self.attempts.support:
                    break
                if not self.brace_in_range():
                    # The rebounding rear panel can turn the box beyond
                    # the original anchor. Only restart after a measured
                    # return to rest and a successful left-hand park.
                    if not (self.free_carton and flap == back and self.retry
                            and trial + 1 < limit):
                        break
                    if not self.unbrace("r") or not self.stabilize_for(flap, "r"):
                        return False
                    if not self.brace_in_range():
                        break
                    continue
                angle = self.carton.angle(flap)
                if angle is None or angle >= 140. or trial == limit-1:
                    break
                if not self.retry:
                    if angle > 28. and not self.withdraw("l", flap):
                        break
                    self.robot.wait(800, flap + ".return")
                if not self.park("l") or not self.unbrace("r") or not self.stabilize_for(flap, "r"):
                    break
            if self.probe_retreat_blocked or not self.unbrace("r") or not ok:
                return False

        if self.free_carton and self.reposition_carton(mid_cycle=True) is False:
            return False
        return self.open_inner_pair()

    def open_inner_pair(self):
        right = FLAPS[3]
        if not self.park("l"):
            return False
        self.retrack(right, "r", "before_press")
        # A compact lid can meet the minimum gap while still leaving too
        # little depth for the checked lateral seating path.
        depression = self.press(
            "r", right, press_inset=.003 if self.free_carton else 0.,
            preferred_edge_drop=.019 if self.free_carton else MIN_PRESSED_EDGE_DROP,
        )
        if depression is None:
            return False
        self.robot.wait(360 if self.free_carton else 24, right + ".press.settle")
        self.retrack(right, "r", "after_press")
        depression = self.carton.shallow_inner_angle(right)
        if not self.has_press_clearance(depression) or not self.open_pressed_left(depression):
            return False
        if "l" in self.attempts.support and not self.free_support("l"):
            return False
        if not self.park("l"):
            return False

        self.robot.wait(72, right + ".press.return")
        self.retrack(right, "r", "after_press_return")
        return self.open_braced_right()

    def open_braced_right(self):
        flap = FLAPS[3]
        self.retrack(flap, "l", "before_brace")
        before = self.carton.shallow_inner_angle(flap)
        if before is None or abs(before) >= 5.:
            return False
        if self.free_carton:
            self.right_entries = self.CAVITY_ENTRIES
            for self.entry in self.right_entries:
                paired = self.plan_right_brace(flap, before)
                if paired is not None:
                    break
        else:
            paired = self.plan_right_brace(flap, before)
        if paired is None:
            self.attempts.record(flap, "l", "brace", "unreachable")
            return False
        plan, anchor, right_staged = paired
        self.robot.execute_planned(plan)
        self.robot.wait(30, flap + ".brace.settle")
        self.braces["l"] = flap
        self.attempts.record(flap, "l", "brace", "loaded", anchor=anchor)
        self.retrack(flap, "r", "before_open")
        ok = self.lift_braced_right(flap, right_staged=right_staged)
        if self.probe_retreat_blocked:
            return False
        return ("l" not in self.braces or self.unbrace("l")) and ok and self.verify_open()

    CAVITY_ENTRIES = (
        ((-1.92392, .59637, 1.38612), -.01040),
        ((-1.88404, .62238, 1.35715), .00147),
        ((-2.24397, .32475, 1.36119), -.04851),
        ((-2.20037, .41811, 1.33099), -.04753),
    )

    def compact_right_route(self, before):
        # Slow the lip transfer to reduce the force from hinge damping.
        config, route, bounds = super().compact_right_route(before)
        if self.free_carton:
            # Slide straight under the edge. A lateral scrape at the bottom
            # of the cavity drags the foam and carton along with the pad.
            vec, y = self.entry
            initial = Rotation.from_rotvec(vec)
            rim = self.carton.hinge_position(FLAPS[3])[2]
            tip, attitude = self.robot.pose("r")
            if tip[0] > self.carton.dimensions[0] / 2 + .11 and tip[2] < rim + .24:
                # The low outboard park already clears the crossing path.
                # Lift there without extending farther toward the joint limits.
                phase, (_, _, jaw), ticks = route[0]
                route[0] = phase, (tip + [0., -.025, .040], attitude, jaw), ticks
            # Keep the right forearm outboard until the left pad is seated.
            for index in (1, 2):
                phase, (p, wrist, jaw), ticks = route[index]
                route[index] = phase, (p+[.125, .045, .023], wrist, jaw), ticks
            for i, (phase, (p, wrist, jaw), ticks) in enumerate(route):
                if i < 3 or i > 63:
                    continue
                edge = blade_offset("r", "U", jaw)+[-.000422, -.004500, -.029126]
                pt = p+wrist.apply(edge)
                # Lift vertically before rolling onto the wide pad. Sliding
                # along the seam under load pivots the box about the brace.
                w = np.interp(i, (45, 57), (1., 0.))
                wr = Rotation.from_rotvec(w*(initial*wrist.inv()).as_rotvec())*wrist
                pt[1] += w*(y-pt[1])
                if phase.endswith(".insert"):
                    pt[2] = rim-.0055
                    ticks = 24
                elif phase.endswith(".probe") and i <= 44:
                    ticks = 10
                # Ease the feed until the heel has cleared the contents.
                pt[0] += np.interp(i, (6, 12, 16, 21, 28, 33, 36, 39, 44, 49, 57),
                                   (-.002, -.0015, -.0015, -.0006, .003, .0075, .009, .011, .010, .006, 0.))
                pt[2] += np.interp(i, (10, 12, 13, 16, 22, 32, 36, 37, 39, 44, 49, 57),
                                   (0., .0003, .003, .0053, .0085, .009, .0107, .009, .010, .008, .006, 0.))
                if 43 <= i <= 53:
                    # Build overlap gradually while still lifting. The jaw
                    # stroke changes at the transfer to the articulated arc.
                    feed = np.interp(i, (43, 48, 50, 53), (0., .006, .010, 0.))
                    pt += feed*np.array([1., 0., -.65])
                    wr = Rotation.from_euler("y", np.interp(i, (43, 48, 50, 53), (0., 7.8, 13., 0.)), degrees=True)*wr
                if i >= 50:
                    # Allow the actuators to settle through the turn. A
                    # fast reversal can dip the housing over the free edge.
                    if i > 50:
                        ticks = 64 if i <= 54 else 40
                    # Keep the blade inside the free edge through vertical.
                    # The panel is shorter than the swept radius of the pad.
                    # Pitch around the contact corner to lift the housing
                    # clear of the flap without sacrificing pad overlap.
                    pitch = np.interp(i, (50, 51, 53, 56, 59, 63), (0., 14., 35., 35., 23., 0.))
                    wr = Rotation.from_euler("y", pitch, degrees=True)*wr
                    pt[2] -= np.interp(i, (50, 51, 53, 56, 59, 63), (0., .004, .012, .019, .018, 0.))
                    pt[0] += np.interp(i, (50, 51, 54, 59, 63), (0., .008, .018, .018, 0.))
                route[i] = phase, (pt-wr.apply(edge), wr, jaw), ticks
            config = (config, self.entry)
        return config, [(phase, goal, 2*ticks if phase.endswith(".probe") else ticks)
                        for phase, goal, ticks in route], bounds

    def lift_braced_right(self, flap, *, right_staged=False):
        before = self.carton.shallow_inner_angle(flap)
        if before is None or abs(before) >= 5.:
            return False
        config, route, bounds = self.compact_right_route(before)
        split = next(i for i, p in enumerate(route) if p[0].endswith(".sweep"))
        start = int(right_staged)
        panels = [box for p in self.cavity_obstacles() for box in (
            split_panel_interval(p, max_step_deg=1.)
            if self.free_carton and p["name"] in FLAPS[:3] else [p])]
        probe, _ = self.select(flap, "r", [(config, route[start:split], bounds[start:split])], panels,
                               split_panel=flap if self.free_carton else None)
        if self.free_carton and probe is None:
            for self.entry in self.right_entries:
                config, route, bounds = self.compact_right_route(before)
                probe, _ = self.select(flap, "r", [(config, route[start:split], bounds[start:split])],
                                       panels, split_panel=flap)
                if probe is not None:
                    break
        if probe is None:
            return False
        self.attempts.manipulated.add(flap)
        early_release = False
        if self.free_carton:
            for i, step in enumerate(probe, start=start):
                self.robot.execute_planned([step])
                if i in (9, 11, 12, 16, 20, 24, 28, 32, 36, 40, 44):
                    self.attempts.record(flap, "r", "sweep_feedback", "lip", index=i,
                                         angle_deg=self.carton.shallow_inner_angle(flap))
                if right_staged and i in (40, 44) and self.attempts.follows(
                        flap, "r", before, observe=self.carton.shallow_inner_angle):
                    # Transfer the load once the camera sees the leaf on the
                    # opening blade. The later roll can move the front leaf
                    # into the opposite wrist's retreat corridor.
                    self.retrack(flap, "r", "early_brace_release")
                    if self.unbrace("l"):
                        early_release, split = True, i + 1
                        break
        else:
            self.robot.execute_planned(probe)
        if self.free_carton:
            # The braced wrist hides the central strip through the crest.
            self.carton.edge_view = flap
        following = early_release or self.attempts.follows(flap, "r", before)
        limit = split + (4 if self.free_carton else 1)
        while not following and self.carton.angle(flap) is None and split < limit:
            extra, _ = self.select(flap, "r", [(config, route[split:split+1], bounds[split:split+1])],
                                   self.cavity_obstacles())
            if extra is not None:
                self.robot.execute_planned(extra)
                split += 1
                following = self.attempts.follows(flap, "r", before)
            else:
                break
        if not following:
            if self.free_carton:
                following = self.probe_follows(flap, "r", before)
                if not following:
                    self.retreat_probe(flap, "r", bounds[split-1])
                    return False
            else:
                self.retrack(flap, "r", "probe_miss")
                return False

        # The left panel brace leaves the front corridor open. Keep it
        # loaded until the right blade has carried the leaf over vertical.
        self.retrack(flap, "r", "after_probe")
        if not self.free_carton and not self.unbrace("l"):
            return False
        _, route, bounds = self.compact_right_route(before)

        def options():
            for height in (0., .003, .006, .009, .012):
                yield (config, height), [
                    (phase, (p+height*UP, wrist, jaw), ticks)
                    for phase, (p, wrist, jaw), ticks in route[split:]
                ], bounds[split:]
        if not self.free_carton:
            tail, _ = self.select(flap, "r", options(), self.cavity_obstacles())
        else:
            panels = [box for panel in self.cavity_obstacles() for box in (
                split_panel_interval(panel, max_step_deg=1.) if panel["name"] in FLAPS[:3] else [panel])]
            tail, _ = self.select(flap, "r", options(), panels, split_panel=flap)
        if tail is None:
            return False
        self.robot.execute_planned(tail)
        if self.free_carton and not self.unbrace("l"):
            return False
        self.retrack(flap, "r", "after_inner_sweep")
        angle = self.carton.angle(flap)
        self.attempts.record(flap, "r", "opening", "visible" if angle is not None else "unknown",
                             angle_deg=angle)
        return angle is not None and self.finish_inner_sweep("r", flap, route, bounds)

    def plan_right_brace(self, flap, before):
        """Check the loaded brace and cavity probe together before executing either."""
        panels = self.cavity_obstacles()
        if self.free_carton:
            for panel in panels:
                if panel["name"] == FLAPS[2]:
                    panel["angle"] = (min(140., panel["angle"][0]), 165.)
        config, route, bounds = self.compact_right_route(before)
        split = next(i for i, p in enumerate(route) if p[0].endswith(".sweep"))
        rejected = set()
        # Move the opening hand clear of the crossing before the left hand
        # approaches the wall. The unchanged probe then starts from this pose.
        corridors = (None, (.020, .055, .025)) if self.free_carton else (None,)
        tip, wrist = self.robot.pose("r")
        for offset in corridors:
            prep = [] if offset is None else [
                (flap + ".brace.clear_corridor", "r", (tip + offset, wrist, self.current_jaw("r")), 140)]
            first = len(prep)
            right = [(p, "r", g, t) for p, g, t in route[first:split]]
            for anchor, brace, _ in self.brace_routes(flap, "l"):
                left = prep + [(p, "l", g, t) for p, g, t in brace]

                def obstacles(i):
                    band = {} if i < len(left) else bounds[first+i-len(left)]
                    return [box for p in panels for box in (
                        split_panel_interval(dict(p, angle=band.get(p["name"], p["angle"])), max_step_deg=1.)
                        if self.free_carton and p["name"] in FLAPS
                        else [dict(p, angle=band.get(p["name"], p["angle"]))])]

                try:
                    plan, quality = self.robot.preflight_sequence(left + right, obstacles)
                except ReachabilityError as error:
                    info = error.details or {}
                    key = tuple(info.get(k) for k in ("phase", "reason", "link", "obstacle"))
                    if key not in rejected:
                        rejected.add(key)
                        self.attempts.record(flap, "l", "preflight", "rejected",
                                             route=(anchor, config, offset), rejected_goal=info)
                    if self.free_carton and info.get("side") == "r" and (
                            info.get("reason") != "swept_collision"
                            or info.get("obstacle", "").startswith(FLAPS)):
                        break
                    continue
                self.attempts.record(flap, "l", "preflight", "selected", route=(anchor, config, offset),
                                     clearance_above_buffer_mm=round(1000*quality[-1], 2),
                                     commanded_joint_margin_deg=round(quality[2], 2))
                return plan[:len(left)], anchor, bool(prep)
        return None


def main(robot, carton, params, *, attempts=None):
    if attempts is None:
        raise ValueError("Stabilization requires onboard RGB-D feedback")
    if carton.dimensions[0] - 2 * carton.inner_depth < .020:
        op = CompactStabilizedOpening(robot, carton, attempts, free_carton=True)
        if op.reposition_carton() is False:
            return False
        return op.open_carton()
    op = StabilizedOpening(robot, carton, attempts)
    if op.reposition_carton() is False:
        return False
    for i, flap in enumerate(FLAPS):
        if i == 2 and op.reposition_carton(mid_cycle=True) is False:
            return False
        side, other = ("l", "r") if i % 2 == 0 else ("r", "l")
        if i == 1:
            if not op.tall_carton:
                side, other = "l", "r"
            if (not op.tall_carton or op.repositioned) and not op.park(side):
                return False
        if i == 2 and not op.tall_carton and not op.park(side):
            return False
        if side in attempts.support and not op.free_support(side):
            return False
        if not op.stabilize_for(flap, other):
            return False
        start = op.carton.origin
        for trial in range(8 if i == 1 else 5):
            # Limit net translation across missed inner entries.
            if trial and i >= 2 and np.linalg.norm(op.carton.origin-start) > .25*op.carton.inner_depth:
                op.attempts.record(flap, side, "retry", "drift_limit")
                op.unbrace(other)
                return False
            if trial and i == 0:
                op.park(side)
            if trial and (i == 1 or (i >= 2 and not op.tall_carton)):
                if op.unbrace(other):
                    if not op.stabilize_for(flap, other):
                        return False
                elif i != 1 or not op.retain_brace(flap, other):
                    return False
            op.retry = False
            observation = op.retrack(flap, side, "before_open")
            if i == 1 and trial and op.repositioned and not op.tall_carton:
                # A rear retry follows a release and a new sidewall load.
                # Give the depth fit another view if the old hinge was held.
                for _ in range(2):
                    if observation["updated"]:
                        break
                    op.robot.wait(24, flap + ".brace.observe")
                    observation = op.retrack(flap, side, "before_open")
            ok = op.open_outer(side, flap) if i < 2 else op.open_inner(side, flap)
            if ok or not op.retry:
                break
        if not ok or not op.unbrace(other):
            return False
    return op.verify_open()
