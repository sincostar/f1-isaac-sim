"""Dual-arm stabilization with a moving, visually measured carton frame.

Keep the proven F1 arc generators in carton coordinates. Convert their goals,
wrist frames and swept panel bounds together at the checked robot interface.
"""
import numpy as np
from scipy.spatial.transform import Rotation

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
    RIGHT_CAVITY_SWEEPS,
    wrist_frame,
    blade_goal,
    blade_offset,
)
from .attempts import Attempts
from .interface import ReachabilityError


LEFT_INNER_ENTRY_WRISTS = (
    (-0.468, 2.386, 1.758),
    (-0.421, 2.366, 1.813),
    (-0.509, 2.371, 1.920),
    (-0.498, 2.400, 1.745),
    (-0.5326, 2.4312, 1.67085),
)


class CartonFrame:
    """Expose local hinges and measured angles to the F1 trajectory generators."""

    def __init__(self, visual):
        self.visual = visual
        self.dimensions = visual.dimensions
        self.inner_depth = visual.inner_depth
        self.panel_dimensions = visual.panel_dimensions
        self.shallow_inner_angle = visual.shallow_inner_angle

    def angle(self, flap):
        angle = self.visual.angle(flap)
        if (
            angle is None
            and flap in FLAPS[2:]
            and all(view["flagged"] for view in self.visual.consistency.values())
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

    def preflight_sequence(self, checkpoints, obstacles):
        rot, origin = self.frame.rotation, self.frame.origin

        def world_panels(index):
            return [
                dict(ob, hinge=origin + rot.apply(ob["hinge"]), yaw=self.frame.visual.yaw)
                for ob in obstacles(index)
            ]

        goals = [
            (phase, side, (origin + rot.apply(p), rot * r, jaw), ticks)
            for phase, side, (p, r, jaw), ticks in checkpoints
        ]
        return self.robot.preflight_sequence(goals, world_panels)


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
        self.braces = {}
        self.retry = False

    @property
    def tall_carton(self):
        return self.carton.dimensions[2] >= 0.25

    def retrack(self, flap, side, reason):
        observation = self.carton.visual.refresh_pose()
        self.attempts.record(
            flap,
            side,
            "retrack",
            "updated" if observation["updated"] else "held",
            reason=reason,
            **observation
        )

    def brace_routes(self, flap, side):
        i = FLAPS.index(flap)
        length, width, height = self.carton.dimensions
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
        load = (-0.003, -0.0006, -0.0012)[i]
        jaw = 0. if self.tall_carton else (.012, .014, .020)[i]
        if not self.tall_carton:
            load = (-.008, -.006, -.006)[i]
            if i == 1:
                stations = (-.076, -.090, -.101)
        for station in stations:
            y = station * (width / 0.300)
            for roll in (-65.0, -72.0, -56.0, -78.0) if side == "r" else (-75.0, -65.0, -56.0):
                wrist = wrist_frame(np.array([sign, 0.0, 0.0]), FORWARD, sign * roll)
                point = np.array([-sign * (length / 2 - 0.0015), y, surface])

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

    def stabilize_for(self, flap, brace_side):
        side = brace_side
        if side in self.attempts.support:
            self.free_support(side)
        self.retrack(flap, side, "before_brace")
        if side in self.attempts.support:
            self.attempts.record(flap, side, "brace", "supporting", leaf=self.attempts.support[side])
            return True
        plan, label = self.select(flap, side, self.brace_routes(flap, side), self.panels())
        if plan is None:
            self.attempts.record(flap, side, "brace", "unreachable")
            return False
        self.robot.execute_planned(plan)
        self.robot.wait(30, flap + ".brace.settle")
        self.braces[side] = flap
        if self.carton.inner_depth < .12 and flap in FLAPS[:2]:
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
                yield rise, [
                    (flap + ".unbrace", (tip + h * UP, wrist, jaw), t)
                    for h, t in ((0.018, 72), (rise, 112))
                ], None

        panels = self.panels()
        plan, _ = self.select(flap, side, routes(), panels)
        if plan is None and self.carton.inner_depth < .12:
            # Cover every angle in each observed interval. A single swept
            # rectangle overestimates travel at the hinge under the housing.
            boxes = []
            for panel in panels:
                if panel["angle"] is None:
                    boxes.append(panel)
                    continue
                low, high = panel["angle"]
                if flap == FLAPS[0] and panel["name"] == FLAPS[1]:
                    low, high = min(low, -5.), max(high, 16.)
                angles = np.linspace(low, high, max(2, int(np.ceil(high-low))+1))
                boxes.extend(dict(panel, name=f"{panel['name']}.lift.{i}", angle=(a,b))
                             for i, (a,b) in enumerate(zip(angles, angles[1:])))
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
                                     low_deg=low, high_deg=high)
                if low < -8.:
                    steps = np.linspace(min(low, -30.), max(high, 8.), 22)
                    boxes = [dict(panel, name=f"{leaf}.return.{i}", angle=(a,b))
                             for i, (a,b) in enumerate(zip(steps, steps[1:]))]
                    plan, _ = self.select(flap, side, routes(),
                                          [p for p in panels if p is not panel]+boxes)
        if plan is None:
            return False
        self.robot.execute_planned(plan)
        self.robot.wait(36, flap + ".unbrace.settle")
        del self.braces[side]
        if flap == FLAPS[2]:
            self.park(side)
        self.retrack(flap, side, "unbrace")
        return True

    def open_outer(self, side, flap):
        if not self.tall_carton:
            if side == "l":
                return super().open_outer(side, flap)
            before = self.carton.angle(flap)
            if before is None or not 0. <= before <= 28.:
                return False
            plan, config = self.select(flap, side, self.outer_routes(side, flap, before-3.), self.panels())
            if plan is None:
                return False
            split = next(i for i, step in enumerate(plan) if step[0].endswith(".sweep"))
            self.robot.execute_planned(plan[:split])
            if not self.attempts.follows(flap, side, before):
                self.retrack(flap, side, "miss")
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
            if angle is not None and 123. < angle <= 140.:
                self.retrack(flap, side, "rear_finish")
                if not self.finish_rear(flap, angle):
                    return False
            elif angle is None or angle <= 140.:
                return False
            _, sweep, bounds = self.outer_route(side, flap, before-3., config)
            return self.release(side, flap, sweep, bounds)
        before = self.carton.angle(flap)
        if before is None or not 0.0 <= before <= 28.0:
            return False
        plan, _ = self.select(flap, side, self.outer_routes(side, flap, before - 3.0), self.panels())
        if plan is None:
            return False
        split = next(i for i, p in enumerate(plan) if p[0].endswith(".sweep"))
        self.robot.execute_planned(plan[:split])
        if not self.attempts.follows(flap, side, before):
            self.retrack(flap, side, "miss")
            self.retry = True
            return False
        self.robot.execute_planned(plan[split:])
        angle = self.carton.angle(flap)
        self.attempts.record(
            flap, side, "opening", "visible" if angle is not None else "unknown", angle_deg=angle
        )
        if angle is None or angle < 140:
            if angle is not None and angle > 60 and self.withdraw(side, flap):
                self.robot.wait(780, flap + ".return")
            self.retrack(flap, side, "miss")
            self.retry = True
            return False
        return self.release(side, flap, None, None)

    def outer_routes(self, side, flap, start_angle):
        if not self.tall_carton:
            if side == "l":
                for roll in (-94., -83., -104.):
                    for bite in (.004, .003):
                        cfg = (-.29, -.10, -63., bite, .72, roll)
                        yield self.outer_route(side, flap, start_angle, cfg)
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

        def goal(angle, offset=0.0):
            a = np.deg2rad(angle)
            r = depth * radius
            load = np.interp(angle, [8, 24, 80, 158], [-0.002, 0.002, 0.004, 0.003])
            overlap = np.interp(angle, [19, 53], [0.0035, bite])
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
        terminal = 144.0
        for a in np.linspace(14.0, terminal, 23):
            # Reduce lateral force as the flap normal approaches horizontal.
            ticks = 92 if not self.tall_carton and 52 <= a <= 124 else 36
            route.append((flap + (".probe" if a < 46 else ".sweep"), goal(a), ticks))
            intervals.append({flap: (max(0.0, prev - 13.0), min(180.0, a + 18.0))})
            prev = a
        if side == "r" and roll >= -60.0:
            route.pop()
            intervals.pop()
        return config, route, intervals

    def recatch_front(self, side, flap, observed):
        """Enter from outside the edge, ahead of the moving leaf, with the brace still loaded."""

        def routes():
            for bite in (0.006, 0.008):
                config = (-0.29, -0.10, -63.0, bite)
                candidates = (config,) if self.tall_carton else ((*config, .72, -94.), (*config, .72, -83.))
                for candidate in candidates:
                    _, arc, bands = self.outer_route(side, flap, 7.0, candidate)
                    terminal = 144.
                    for lead in (30.0, 36.0, 25.0):
                        start = 3 + int(np.argmin(abs(np.linspace(14., terminal, 23) - (observed - lead))))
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

    def left_inner_route(self, flap, before, vec, y, bite=0.):
        side = "l"
        # Preserve the calibrated arc beyond vertical. For entry use
        # the upper blade corner, then pivot into the moving edge.
        config = INNER_SWEEPS[(side, flap)][0]
        jaw = 0.0398
        _, route, bounds = self.articulated_inner_route(side, flap, config, before)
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
            point[1] += t * (y - config[4][0] * 0.15)
            point[2] -= 0.006 * max(0.0, 1.0 - a / 7)
            if j < 3:
                point[0] = -0.044
            elif j == 3:
                point[0] = -0.050
            elif j <= 12:
                ang = np.deg2rad([4, 10, 19, 30, 43, 58, 75, 94, 113][j - 4])
                point -= np.interp(
                    j, [4, 7, 10, 12], [-0.002, 0.000, 0.004, 0.0]
                ) * np.array([np.cos(ang), 0.0, np.sin(ang)])
            point[0] -= bite * np.interp(j, [0, 2, 4, 7, 10], [0., 0., 1., 1., 0.])
            route[j] = (
                name,
                blade_goal(side, "U", point, wr, jaw, offset=(0.0, 0.0, 0.027)),
                ticks,
            )
        return route, bounds

    def open_inner(self, side, flap):
        if not self.tall_carton:
            before = self.carton.shallow_inner_angle(flap)
            if before is None:
                before = self.carton.angle(flap)
            if before is None or abs(before) > 5.:
                return False
            configs = LOW_LEFT_INNER_SWEEPS[1:] if side == "l" else RIGHT_CAVITY_SWEEPS[1:] + RIGHT_CAVITY_SWEEPS[:1]
            def low_routes():
                for config in configs:
                    crest = (.006, .004, -9.) if config == LOW_LEFT_INNER_SWEEPS[1] else (0.,0.,0.)
                    _, route, bounds = self.articulated_inner_route(side, flap, config, before, crest=crest)
                    route = [(name, goal, 128 if ticks == 50 else ticks) for name, goal, ticks in route]
                    if side == "r":
                        for tuck in (0., .018, .032):
                            for dy in (-.032, -.048, -.062, -.016, 0.):
                                shifted = []
                                for (name, (p, wr, jaw), ticks), band in zip(route, bounds):
                                    weight = np.interp(band[flap][1]-10., [115., 158.], [0., 1.])
                                    shifted.append((name, (p+[-weight*tuck*.35, dy-weight*tuck, weight*tuck*.18],
                                                          Rotation.from_euler("z", -weight*tuck*4)*wr, jaw), ticks))
                                yield (config, dy, tuck), shifted, bounds
                                if dy <= -.048:
                                    yield (config, dy, tuck, 151), shifted[:-1], bounds[:-1]
                    else:
                        yield config, route, bounds
            for config, route, bounds in low_routes():
                plan, _ = self.select(flap, side, [(config, route, bounds)], self.panels())
                if plan is None:
                    continue
                self.attempts.manipulated.add(flap)
                split = next(i for i, p in enumerate(plan) if p[0].endswith(".sweep"))
                self.robot.execute_planned(plan[:split])
                if not self.attempts.follows(flap, side, before):
                    self.retrack(flap, side, "miss")
                    if not self.attempts.follows(flap, side, before):
                        return False
                self.robot.execute_planned(plan[split:])
                return self.release(side, flap, route, bounds)
            return False
        before = self.carton.shallow_inner_angle(flap)
        if before is None or abs(before) > 5:
            return False
        panels = self.panels()

        def routes():
            if side == "l":
                for vec in LEFT_INNER_ENTRY_WRISTS:
                    for y in (0.06, 0.077, 0.042):
                        route, bounds = self.left_inner_route(flap, before, vec, y)
                        yield (vec, y), route, bounds
            else:
                for dy in (0.0, 0.012, 0.023, -0.012, -0.028, 0.034):
                    config = RIGHT_CAVITY_SWEEPS[1]
                    route, bounds = self.right_inner_route(flap, before, config, dy)
                    # The 151 degree checkpoint is already beyond the retention
                    # threshold. Allow it as a checked endpoint at the reach limit.
                    yield (config, dy), route, bounds
                    yield (config, dy, 151), route[:-1], bounds[:-1]

        for label, route, bounds in routes():
            plan, _ = self.select(flap, side, [(label, route, bounds)], panels)
            if plan is None:
                continue
            self.attempts.manipulated.add(flap)
            split = next(i for i, p in enumerate(plan) if p[0].endswith(".sweep"))
            self.robot.execute_planned(plan[:split])
            if not self.attempts.follows(flap, side, before):
                self.retrack(flap, side, "miss")
                # Recheck after updating the hinge frame if the gripper hid
                # the center of the leaf in the initial observation.
                if self.attempts.follows(flap, side, before):
                    tail, _ = self.select(
                        flap, side, [(label, route[split:], bounds[split:])], self.panels()
                    )
                    if tail is None:
                        return False
                    self.robot.execute_planned(tail)
                    return self.release(side, flap, route, bounds)
                self.retry = self.park(side, start_leaf=flap, leaf_range=(-6.0, 48.0))
                return False
            self.robot.execute_planned(plan[split:])
            return self.release(side, flap, route, bounds)
        return False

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
                point[0] += bite * np.interp(a, [0, 3, 5, 8, 10], [0., 0., 1., 1., 0.])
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

    def release(self, side, flap, sweep, intervals, catches=0):
        self.retrack(flap, side, "sweep")
        if flap == FLAPS[3]:
            # A recatch can lift the leaf without making it self-supporting.
            # Retest before removing the low carton's opposite brace.
            for _ in range(1 if self.tall_carton else 4):
                ok = super().release(side, flap, sweep, intervals)
                supported = side in self.attempts.support
                self.retrack(flap, side, "recatch" if supported else "release")
                if not ok or not supported:
                    break
            return ok
        if flap in FLAPS[:2]:
            if (not self.tall_carton and sweep is not None
                    and not self.catch_return(side, flap, sweep, intervals)):
                return False
            if not self.withdraw(side, flap):
                return False
            self.robot.wait(100, flap + ".settle")
            samples = []
            for _ in range(3):
                self.robot.wait(60, flap + ".observe")
                samples.append(self.carton.angle(flap))
            ok = (
                all(a is not None and a > 140.0 for a in samples)
                and np.ptp(samples) <= 3.0
                and self.attempts.hands_clear(flap, samples[-1])
            )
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

    def brace_routes(self, flap, side):
        if flap == FLAPS[3]:
            yield from self.front_edge_brace_routes(flap, side)
            return
        length, width, height = self.carton.dimensions
        rear = flap == FLAPS[0]
        surface = self.carton.visual.table_z + height + (.0135 if rear else .006)
        anchors = ((.995, .74), (.98, .82), (.98, .68), (.96, .91)) if rear else (
            (.98, -.78), (.98, -.69), (.98, -.55))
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
        """Catch the +X end of the open front leaf against the left claw.

        Positive carton X and positive yaw both close the gap here. Seat
        laterally from outside so the load does not drive the hinge shut.
        """
        leaf = FLAPS[0]
        hinge = self.carton.hinge_position(leaf)
        half, depth = self.carton.panel_dimensions(leaf)
        angle = np.deg2rad(self.attempts.stable_angles[leaf])
        radial = np.cos(angle)*FORWARD + np.sin(angle)*UP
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
        plan, _ = self.select(flap, side, routes(), self.cavity_obstacles())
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
                if extra:
                    weight = 1. if i == 2 else np.interp(angle, (14., 65.), (1., 0.))
                    adjustment = [extra, .004, -.65*extra] if extra > 0. else [0., .002, extra]
                    point = point + weight * np.array(adjustment)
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
        tried = set()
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
                self.retrack(flap, side, "before_insert")
                insertion, _ = self.select(
                    flap, side, [(config, route[2:probe], bands[2:probe])], self.panels())
                if insertion is None:
                    return False
                self.robot.execute_planned(insertion)
            else:
                first_probe = next(i for i, p in enumerate(plan) if p[0].endswith(".probe"))
                self.robot.execute_planned(plan[:first_probe])
                self.retrack(flap, side, "after_insert")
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
            cuts = (min(probe+3, len(route)), min(probe+6, len(route)), len(route))
            for end in dict.fromkeys(cuts):
                if probe == end:
                    continue
                tail, _ = self.select(flap, side, [(config, route[probe:end], bands[probe:end])],
                                      self.panels())
                if tail is None:
                    return False
                self.robot.execute_planned(tail)
                probe = end
                if end != len(route):
                    self.retrack(flap, side, "mid_sweep")
                    if not self.brace_in_range():
                        return False
                    observed = self.carton.angle(flap)
                    if observed is not None and observed < 28.:
                        break
            angle = self.carton.angle(flap)
            self.attempts.record(flap, side, "opening", "visible" if angle is not None else "unknown",
                                 angle_deg=angle)
            if angle is None:
                return False
            finish = config[:6] if len(config) == 7 else config
            if angle >= 140. or (angle >= 78. and self.finish_outer(side, flap, finish, angle)):
                return self.release(side, flap, route, bands)
        return False

    def brace_in_range(self):
        x, y = self.anchor[:2]
        contact = self.carton.origin + self.carton.rotation.apply([x, y, 0.])
        return np.linalg.norm(contact-self.anchor_world) < .012

    def release(self, side, flap, sweep, intervals):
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
                          and np.ptp(samples[-3:]) <= 3. and self.attempts.hands_clear(flap, samples[-1]))
                self.attempts.record(flap, side, "release", "stable" if stable else "returning",
                                     observed_deg=samples)
                self.retrack(flap, side, "release")
                if stable:
                    self.attempts.stable_angles[flap] = float(np.median(samples[-3:]))
                    return True
                held = self.carton.angle(flap)
                if (held is None or held < 100. or held > 145. or trial == 4
                        or not self.brace_in_range() or not self.recatch_front(side, flap, held)):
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
        panels = [dict(p, angle=(depression-4., depression+5.)) if p["name"] == pressed
                  else p for p in self.panels()]

        def routes():
            for config in COMPACT_LEFT_INNER_SWEEPS:
                for seating, slide, bite in (
                    (.018, (.009, 0.), .007), (.018, (.009, 0.), .004),
                    (.014, (.009, -.020), .007), (.014, (.009, 0.), .007),
                    (.020, (.019, 0.), .007), (.016, (.018, -.008), .007),
                    (.010, (.023, .020), .004), (.008, (.019, .025), .004),
                    (.007, (.023, 0.), 0.), (.006, (.011, .018), 0.),
                    (.004, (.011, 0.), 0.), (0., (0., 0.), 0.),
                ):
                    _, route, intervals = self.articulated_inner_route(
                        "l", flap, config, before, compact_entry=True,
                        seating=seating, approach_slide=slide)
                    # Once beneath the edge, feed the blade toward the hinge.
                    # The shallow lift otherwise loses its bite as the light
                    # box moves a few millimeters toward the pressing hand.
                    for i, (phase, (point, wrist, jaw), ticks) in enumerate(route):
                        if phase.endswith((".probe", ".sweep")):
                            upper = intervals[i][flap][1]
                            amount = bite * np.interp(upper, (6., 28., 68., 85.), (0.5, 1., 1., 0.))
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
                flap, "l", [(config, route[seat:split], intervals[seat:split])], anchored)
            if lift is None:
                return False
            self.robot.execute_planned(lift[:probe-seat])
            following = self.attempts.follows(flap, "l", before)
            if not following and self.carton.angle(flap) is not None:
                self.retrack(flap, "l", "miss")
                return False
            self.robot.execute_planned(lift[probe-seat:])
            if not self.park("r", start_leaf=pressed, leaf_range=(min(-28., depression-4.), 8.)):
                return False
            self.retrack(flap, "l", "after_press_park")
            # With a rejected wrist calibration the head can lose sight of
            # the near-vertical leaf. Keep the checked sweep in short steps
            # until the same visual follow test can see it past the wrist.
            while not following and not self.attempts.follows(flap, "l", before):
                if self.carton.angle(flap) is not None or split >= len(route):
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
            if angle is None or angle < 140.:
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
            for trial in range(3):
                self.retrack(flap, "l", "before_open")
                ok = self.open_outer("l", flap)
                if ok and "l" in self.attempts.support:
                    ok = self.free_support("l")
                if ok or "l" in self.attempts.support or not self.brace_in_range():
                    break
                angle = self.carton.angle(flap)
                if angle is None or angle >= 140. or trial == 2:
                    break
                if angle > 28. and not self.withdraw("l", flap):
                    break
                self.robot.wait(800, flap + ".return")
                if not self.park("l") or not self.unbrace("r") or not self.stabilize_for(flap, "r"):
                    break
            if not self.unbrace("r") or not ok:
                return False

        return self.open_inner_pair()

    def open_inner_pair(self):
        right = FLAPS[3]
        if not self.park("l"):
            return False
        self.retrack(right, "r", "before_press")
        depression = self.press("r", right)
        if depression is None:
            return False
        self.robot.wait(24, right + ".press.settle")
        self.retrack(right, "r", "after_press")
        depression = self.carton.shallow_inner_angle(right)
        if depression is None or depression >= -17. or not self.open_pressed_left(depression):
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
        paired = self.plan_right_brace(flap, before)
        if paired is None:
            self.attempts.record(flap, "l", "brace", "unreachable")
            return False
        plan, anchor = paired
        self.robot.execute_planned(plan)
        self.robot.wait(30, flap + ".brace.settle")
        self.braces["l"] = flap
        self.attempts.record(flap, "l", "brace", "loaded", anchor=anchor)
        self.retrack(flap, "r", "before_open")
        ok = self.lift_braced_right(flap)
        return ("l" not in self.braces or self.unbrace("l")) and ok and self.verify_open()

    def compact_right_route(self, before):
        # Slow the lip transfer to reduce the force from hinge damping.
        config, route, bounds = super().compact_right_route(before)
        return config, [(phase, goal, 2*ticks if phase.endswith(".probe") else ticks)
                        for phase, goal, ticks in route], bounds

    def lift_braced_right(self, flap):
        before = self.carton.shallow_inner_angle(flap)
        if before is None or abs(before) >= 5.:
            return False
        config, route, bounds = self.compact_right_route(before)
        split = next(i for i, p in enumerate(route) if p[0].endswith(".sweep"))
        probe, _ = self.select(flap, "r", [(config, route[:split], bounds[:split])],
                               self.cavity_obstacles())
        if probe is None:
            return False
        self.attempts.manipulated.add(flap)
        self.robot.execute_planned(probe)
        following = self.attempts.follows(flap, "r", before)
        if not following and self.carton.angle(flap) is None:
            extra, _ = self.select(flap, "r", [(config, route[split:split+1], bounds[split:split+1])],
                                   self.cavity_obstacles())
            if extra is not None:
                self.robot.execute_planned(extra)
                split += 1
                following = self.attempts.follows(flap, "r", before)
        if not following:
            self.retrack(flap, "r", "probe_miss")
            return False

        # The right forearm needs the front corridor past the crest.
        # Withdraw the stop while the blade holds the leaf, then use the
        # pose measured at the end of unbrace for the remaining sweep.
        self.retrack(flap, "r", "after_probe")
        if not self.unbrace("l"):
            return False
        _, route, bounds = self.compact_right_route(before)

        def options():
            for height in (0., .003, .006, .009, .012):
                yield (config, height), [
                    (phase, (p+height*UP, wrist, jaw), ticks)
                    for phase, (p, wrist, jaw), ticks in route[split:]
                ], bounds[split:]
        tail, _ = self.select(flap, "r", options(), self.cavity_obstacles())
        if tail is None:
            return False
        self.robot.execute_planned(tail)
        self.retrack(flap, "r", "after_inner_sweep")
        angle = self.carton.angle(flap)
        self.attempts.record(flap, "r", "opening", "visible" if angle is not None else "unknown",
                             angle_deg=angle)
        return angle is not None and angle >= 140. and self.release("r", flap, route, bounds)

    def plan_right_brace(self, flap, before):
        """Check the loaded brace and cavity probe together before executing either."""
        panels = self.cavity_obstacles()
        config, route, bounds = self.compact_right_route(before)
        split = next(i for i, p in enumerate(route) if p[0].endswith(".sweep"))
        right = [(p, "r", g, t) for p, g, t in route[:split]]
        rejected = set()
        for anchor, brace, _ in self.brace_routes(flap, "l"):
            left = [(p, "l", g, t) for p, g, t in brace]

            def obstacles(i):
                band = {} if i < len(brace) else bounds[i-len(brace)]
                return [dict(p, angle=band.get(p["name"], p["angle"])) for p in panels]

            try:
                plan, quality = self.robot.preflight_sequence(left + right, obstacles)
            except ReachabilityError as error:
                info = error.details or {}
                key = tuple(info.get(k) for k in ("phase", "reason", "link", "obstacle"))
                if key not in rejected:
                    rejected.add(key)
                    self.attempts.record(flap, "l", "preflight", "rejected",
                                         route=(anchor, config), rejected_goal=info)
                continue
            self.attempts.record(flap, "l", "preflight", "selected", route=(anchor, config),
                                 clearance_above_buffer_mm=round(1000*quality[-1], 2),
                                 commanded_joint_margin_deg=round(quality[2], 2))
            return plan[:len(brace)], anchor
        return None


def main(robot, carton, params, *, attempts=None):
    if attempts is None:
        raise ValueError("Stabilization requires onboard RGB-D feedback")
    if carton.dimensions[0] - 2 * carton.inner_depth < .020:
        return CompactStabilizedOpening(robot, carton, attempts).open_carton()
    op = StabilizedOpening(robot, carton, attempts)
    for i, flap in enumerate(FLAPS):
        side, other = ("l", "r") if i % 2 == 0 else ("r", "l")
        if side in attempts.support and not op.free_support(side):
            return False
        if not op.stabilize_for(flap, other):
            return False
        for trial in range(5):
            if trial and i == 0:
                op.park(side)
            if trial and (i == 1 or (i >= 2 and not op.tall_carton)):
                if not op.unbrace(other) or not op.stabilize_for(flap, other):
                    return False
            op.retry = False
            op.retrack(flap, side, "before_open")
            ok = op.open_outer(side, flap) if i < 2 else op.open_inner(side, flap)
            if ok or not op.retry:
                break
        if not op.unbrace(other) or not ok:
            return False
    return op.verify_open()
