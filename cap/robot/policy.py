"""Deterministic dual-arm opening trajectories.

The geometry baseline reads CartonFeedback. In attempts mode the caller
supplies RGB-D hinge and angle estimates together with the robot's measured
wrist poses. Both modes use the same fixed-trunk workcell.
"""

from typing import TYPE_CHECKING, overload

import numpy as np
from scipy.spatial.transform import Rotation
from ..environment.feedback import CartonFeedback, VisualCartonFeedback, FLAPS
from .interface import CheckedRobotActions, ReachabilityError, RobotActions
from .clearance import LINK_MARGIN

if TYPE_CHECKING:
    from .attempts import Attempts


def orientation(direction):
    x = np.asarray(direction, dtype=float)
    x /= np.linalg.norm(x)
    y = np.cross([0.0, 0.0, 1.0], x)
    y /= np.linalg.norm(y)
    return Rotation.from_matrix(np.column_stack([x, y, np.cross(x, y)]))


def hook_orientation(sign, left, tilt):
    d = np.array([-sign*np.sin(tilt), 0, -np.cos(tilt)])
    y = np.array([-np.cos(tilt), 0, sign*np.sin(tilt)]) * (-1 if left else 1)
    return Rotation.from_matrix(np.column_stack([d, y, np.cross(d, y)])), d


def inner_hook(sign, left, tilt, probing, camera_cant=(1.0, 0.0, 0.0)):
    wrist, axis = hook_orientation(sign, left, tilt)
    if probing:
        # Cant each wrist away from its mirrored camera housing while the
        # fingers hook beneath an inner flap. Ease the cant as the flap rises.
        angle = np.interp(tilt, [.02, .65], [24., 18.])
        cant = Rotation.from_euler("xyz", np.asarray(camera_cant) * angle, degrees=True)
        offset = cant if not left else cant.inv()
        return offset * wrist, offset.apply(axis)
    return wrist, axis


def inner_probe_pose(hinge, sign, yoff, radius, lift, base_wrist, angle, rotate):
    radians = np.deg2rad(angle)
    tip = hinge + [sign * radius * np.cos(radians), yoff,
                   lift * np.sin(radians) - .003]
    wrist = (Rotation.from_rotvec([0., -sign * radians * rotate, 0.]) * base_wrist
             if rotate else base_wrist)
    return tip, wrist


def observed_panels(carton, attempts=None):
    def estimate(name):
        angle = carton.angle(name)
        if (angle is None and attempts is not None and name in FLAPS[2:]
                and name not in attempts.manipulated):
            outer_angles = [carton.angle(outer) for outer in FLAPS[:2]]
            closed = [value for value in outer_angles if value is not None and value < 25.]
            if closed:
                return (0., max(12., min(closed) + 3.))
        if angle is None and attempts is not None and name in attempts.stable_angles:
            # A released panel with three stable RGB-D samples can disappear
            # behind the next wrist without having moved.
            remembered = attempts.stable_angles[name]
            return remembered - 4., remembered + 4.
        return angle

    panels = []
    for i, name in enumerate(FLAPS):
        half_width, depth = (carton.panel_dimensions(name) if hasattr(carton, "panel_dimensions")
                             else (.20 if i < 2 else .15, .15))
        panels.append(dict(name=name, hinge=carton.hinge_position(name), angle=estimate(name),
                           inward_sign=1 if i % 2 == 0 else -1, flap_axis="y" if i < 2 else "x",
                           half_width=half_width + 1e-8, depth=depth))
    return panels


def panel_motion(panels, target, angles):
    """Use the visual estimate and planned lift to model the moving panel."""
    return lambda index: [
        dict(panel, angle=angles[index]) if panel["name"] == target else panel
        for panel in panels
    ]


def checked_waypoints(robot, side, route, panels, *, jaws=None, **options):
    if jaws is None:
        jaws = [0.] * len(route)
    return robot.preflight_sequence(
        [(label, side, (tip, wrist, jaw), ticks)
         for (label, tip, wrist, ticks), jaw in zip(route, jaws, strict=True)],
        panels, **options,
    )


def checked_motion(robot, carton, attempts, label, goals, wrist, duration):
    side, tip = next(iter(goals.items()))
    _, measured = robot.pose(side)
    panels = observed_panels(carton, attempts)
    try:
        plan, _ = checked_waypoints(robot, side, [(label, tip, wrist, duration)], panels)
    except ReachabilityError:
        plan, _ = checked_waypoints(robot, side, [(label, tip, measured, duration)], panels)
    robot.execute_planned(plan)


def open_outer(robot, carton, attempts, side, flap, sign, center, depth):
    hinge = carton.hinge_position(flap)
    half_length, outer_depth = carton.panel_dimensions(flap)
    scale = outer_depth / .150
    slipped = False
    for attempt in range(3):
        panels = observed_panels(carton, attempts)
        before = next(panel["angle"] for panel in panels if panel["name"] == flap)
        start_angle = max(0., before if before is not None else 10.)
        if start_angle > 25.:
            # Reenter horizontally only after the failed probe has settled.
            robot.wait(180, flap + ".retry.settle")
            panels = observed_panels(carton, attempts)
            before = next(panel["angle"] for panel in panels if panel["name"] == flap)
            start_angle = max(0., before if before is not None else 10.)
        tip, measured = robot.pose(side)
        prefix = flap if attempt == 0 else flap + ".retry"
        failures = {}
        variants = (
            (.22, 25., .025), (.16, 30., .025), (.12, 30., .025), (.22, 35., .025),
            (.32, 25., .025), (.42, 20., .025), (.42, 0., .025), (.48, 30., .032), (.55, 30., .032),
            (.32, -20., .025), (.48, -20., .032), (.55, 0., .025),
            (.65, 30., .025), (.65, -25., .025), (.65, 0., .025),
        )
        candidates = [(yaw, roll, inset, .122, .027) for yaw, roll, inset in variants]
        if side == "r":
            candidates[1:1] = [
                (yaw, roll, inset, radius, shift)
                for radius, shift in ((.114, .032), (.102, .030), (.090, .027))
                for yaw, roll, inset in ((.22, 32., .025), (.32, 38., .024), (.52, 48., .029))
            ]
        # Rotate the wrist forward as the rear tip travels away from the
        # shoulder. At entry keep its lateral orientation for clearance.
        candidates = [(yaw, roll, inset, radius, shift, yaw, roll, -.12)
                      for yaw, roll, inset, radius, shift in candidates]
        if side == "r":
            forward = [( .22, 25., .025, radius, shift, end_yaw, end_roll, end_pitch)
                       for end_yaw, end_roll, end_pitch in (
                           (.65, 55., -.35), (1.2, 70., -.45), (1.8, 95., -.55),
                           (.55, 10., -.25), (.85, -30., -.30), (1.2, -75., -.35),
                           (.35, 40., -.22), (.45, 28., -.06))
                       for radius, shift in ((.122, .026), (.100, .035), (.092, .042))]
            # Move closer to the hinge only after the finger is underneath.
            # This avoids running out of forward reach near the rear stop.
            compact = [(.22, 25., .025, radius, shift, yaw, roll, pitch)
                       for radius, shift, yaw, roll, pitch in (
                           (.080, .035, .18, 0., -.65), (.070, .035, .28, 38., -.48),
                           (.065, .035, .36, 50., -.40), (.060, .035, .58, -90., -.30),
                           (.080, .042, .30, 45., -.40), (.090, .039, .32, 30., -.26))]
            candidates[1:1] = compact + forward
            if slipped:
                # A shallow side contact can walk off the 400 mm edge as the
                # rear flap rolls over. Retry farther under the panel when
                # the checked housing bounds permit it.
                deeper = [(.22, 25., inset, radius, shift, .22, 25., -.12)
                          for inset, radius, shift in ((.030, .122, .007),
                                                       (.025, .112, .013), (.025, .102, .018))]
                candidates = deeper + compact + [c for c in candidates if c not in compact]
        for cross, roll, inset, radius, shift, end_yaw, end_roll, end_pitch in candidates:
            wrist = orientation([sign, cross, -.12]) * Rotation.from_euler(
                "x", sign * roll, degrees=True
            )
            inset *= scale
            radius *= scale
            shift *= scale
            entry_x = -sign * (half_length - inset)
            entry_heights = (.009, .009, .019) if side == "l" else (.009, .014, .019)
            entry_height = (entry_heights[attempt] if carton.rebound else .019) * scale
            y_offsets = (.024, .024, .042) if side == "l" else (.024, .034, .042)
            entry = center + [entry_x, -sign * y_offsets[attempt] * scale,
                              entry_height + depth]
            outside = entry.copy()
            outside[0] = center[0] - sign * (half_length + .040)
            hover = outside + [0., 0., .12]
            route = [(prefix + ".align", hover, wrist, 180),
                     (prefix + ".lower", outside, wrist, 150),
                     (prefix + ".insert", entry, wrist, 180)]
            if attempt:
                retreat = tip.copy()
                retreat[0] = outside[0]
                retreat[2] += .025
                route.insert(0, (prefix + ".retreat", retreat, measured, 140))
            if attempt == 0:
                # The long initial reach can ring through the 8?20 mm
                # opening during insertion. Stop above and outside the wall
                # before lowering, then settle below the observed free edge.
                route = [(prefix + ".align", hover, wrist, 300),
                         (prefix + ".align", hover, wrist, 240),
                         (prefix + ".lower", outside, wrist, 320),
                         (prefix + ".lower", outside, wrist, 280),
                         (prefix + ".insert", entry, wrist, 240),
                         (prefix + ".insert", entry, wrist, 96)]
            ranges = [before] * len(route)

            def pose_at(angle, clearance_shift=0., extra_roll=0., down=0.):
                a = np.deg2rad(angle)
                blend = np.interp(angle, [55., 125.], [0., 1.])
                yaw = cross + blend*(end_yaw-cross)
                pitch = -.12 + blend*(end_pitch+.12) + .002*max(0., angle-85.)
                lift_wrist = orientation([sign, yaw, pitch-down])
                lift_wrist *= Rotation.from_euler(
                    "x", sign*(roll + blend*(end_roll-roll) + extra_roll), degrees=True)
                outside_shift = np.interp(angle, [70., 125., 155.], [0., .63*shift, shift]) if side == "r" else 0.
                contact_radius = .122*scale + blend*(radius-.122*scale)
                return hinge + [entry_x - sign * (outside_shift + clearance_shift),
                                sign * contact_radius * np.cos(a),
                                contact_radius * np.sin(a) - .012*scale], lift_wrist

            angles = np.linspace(max(15., start_angle + 3.), 145. if side == "l" else 150., 29)
            previous = start_angle
            for index, angle in enumerate(angles):
                goal, sweep_wrist = pose_at(angle)
                route.append((flap + (".attempt" if index <= 6 else ".sweep"),
                              goal, sweep_wrist, 42))
                ranges.append((max(0., previous - 12.), min(165., angle + 18.)))
                previous = angle
            try:
                plan, quality = checked_waypoints(
                    robot, side, route, panel_motion(panels, flap, ranges)
                )
            except ReachabilityError as rejected:
                detail = rejected.details or {}
                if detail.get("obstacle") == "body_link5" and detail.get("phase", "").endswith(".align"):
                    # Carry the elbow forward of the shoulder before turning
                    # the wrist in toward the carton. Keep the approach outside the rim.
                    for forward, lateral in ((.10, .055), (.14, .035), (.075, .09)):
                        aim = tip + [-sign * lateral, forward, .025]
                        bridge = (prefix + ".align.outboard", aim, measured, 220)
                        try:
                            staged = [bridge, *route]
                            staged_ranges = [before, *ranges]
                            plan, quality = checked_waypoints(
                                robot, side, staged, panel_motion(panels, flap, staged_ranges)
                            )
                        except ReachabilityError:
                            continue
                        route, ranges = staged, staged_ranges
                        break
                    else:
                        plan = None
                else:
                    plan = None
                if plan is not None:
                    attempts.record(flap, side, "outer_route", "staged_approach",
                                    rejected_goal=detail, waypoint_m=aim.tolist())
                else:
                    key = (detail.get("reason"), detail.get("phase"),
                           detail.get("link"), detail.get("obstacle"))
                    if key not in failures:
                        failures[key] = detail
                        attempts.record(flap, side, "outer_route", "rejected",
                                        entry_inset_mm=inset * 1000, yaw=cross,
                                        roll_deg=sign * roll, rejected_goal=detail)
                    continue
            attempts.record(flap, side, "outer_route", "selected",
                            entry_inset_mm=inset * 1000, entry_height_mm=entry_height * 1000,
                            center_xy_m=center[:2].tolist(), sweep_radius_mm=radius*1000,
                            approach="forward wrist" if end_yaw != cross else "side",
                            terminal_yaw=end_yaw, terminal_roll_deg=end_roll*sign,
                            yaw=cross, roll_deg=sign * roll,
                            clearance_above_buffer_mm=round(quality[3] * 1000, 1))
            break
        else:
            return False

        probe_end = len(route) - len(angles) + 7
        robot.execute_planned(plan[:probe_end])
        if not attempts.follows(flap, side, before):
            continue
        robot.execute_planned(plan[probe_end:])

        def release_move(label, goals, duration):
            checked_motion(robot, carton, attempts, label, goals, pose_at(angles[-1])[1], duration)

        def recatch(predicted):
            current_panels = observed_panels(carton, attempts)
            start = max(0., predicted - 5.)
            recatch_angles = np.linspace(start, 155., 10)
            recatch_ranges = [(max(0., angle - 18.), min(165., angle + 18.))
                              for angle in recatch_angles]
            failure = None
            for extra, cant, down in ((0., 0., 0.), (.003, 0., 0.), (0., 8., .08),
                                      (.005, -12., .12), (.008, 16., .18), (.012, 0., .18)):
                route = [(flap + (".reengage" if i == 0 else ".reopen"),
                          *pose_at(angle, extra, cant, down), 48)
                         for i, angle in enumerate(recatch_angles)]
                try:
                    recatch_plan, _ = checked_waypoints(
                        robot, side, route, panel_motion(current_panels, flap, recatch_ranges)
                    )
                    break
                except ReachabilityError as rejected:
                    failure = rejected
            else:
                raise failure
            robot.execute_planned(recatch_plan)

        if attempts.released(flap, side, release_move, reopen=recatch) != "not_open":
            return True
        slipped = True
    return False


def inner_approaches(current, measured, hinge, center, sign, yoff, hook):
    tip, wrist = hook
    # Keep the high transit behind both front-side reach paths. Move the
    # reorientation between the corridor and the descent point when needed.
    for height, edge_x, clear_y, rotate_at_edge in (
        (.21, .201, .065, True), (.25, .181, .085, False),
        (.28, .161, .065, True), (.18, .201, .095, False),
        (.30, .145, .105, True), (.23, .181, .035, True),
    ):
        clear = np.array([current[0], center[1] + clear_y,
                          max(current[2], hinge[2] + height)])
        edge = hinge + [sign * edge_x, yoff, height]
        turn = edge if rotate_at_edge else clear
        if rotate_at_edge:
            yield [(clear, measured), (edge, measured), (turn, wrist)]
        else:
            yield [(clear, measured), (turn, wrist), (edge, wrist)]


def inner_contact_variants(side, sign):
    for yaw, pitch, roll, rotation_scale in (
        (0., .40, -30., 1.25), (0., .15, -60., .25),
        (0., -.15, -30., 0.), (0., .15, -30., .5),
        (0., .40, -60., .75), (0., .40, -60., 1.),
        (0., .15, -60., .5), (0., .10, 0., 1.),
        (-.15, .25, 0., 1.), (.15, .25, 0., 1.),
    ):
        wrist = orientation([-sign, yaw, pitch]) * Rotation.from_euler(
            "x", -sign * roll, degrees=True
        )
        yield wrist, rotation_scale


def steep_inner_route(robot, side, flap, sign, hinge, panels, before, attempt,
                      *, inward_travel=False):
    current, measured = robot.pose(side)
    failures = []
    entries = (
        (75., -85., -70., -.060, .138), (105., -85., -70., .0, .136),
        (75., -85., -70., .055, .141), (105., -85., -70., -.060, .141),
        (75., -72., -70., .0, .153), (105., -72., -70., -.06, .153),
    )
    # Turn the nearly vertical tool lower and farther forward before entering
    # the carton. A high wrist turn can bring the elbow up into the head.
    heights = (.085, .105, .125, .065) if side == "r" else (.125, .085, .105, .065)
    for yaw, pitch, roll, yoff, radius, height in (
        (*entry, height) for height in heights for entry in entries
    ):
        yoff += attempt * .015
        yaw_rad = np.deg2rad(yaw)
        wrist = orientation([-sign * np.cos(yaw_rad), np.sin(yaw_rad),
                             np.tan(np.deg2rad(pitch))])
        wrist *= Rotation.from_euler("x", -sign * roll, degrees=True)
        # With inward hinge travel, the fingertip must clear the free edge
        # before lowering. A finger brushing the top can follow it down.
        reach, dip = (.196, .027) if inward_travel else (.183, .026)
        edge = hinge + [sign * reach, yoff, .035]
        hover = edge + [0., 0., height]
        under_edge = edge.copy()
        under_edge[2] = hinge[2] - dip
        entry = hinge + [sign * radius, yoff, -dip]
        route = [
            (flap + ".approach", current + [0., 0., .08], measured, 72),
            (flap + ".approach", hover, measured, 72),
            (flap + ".approach", hover, wrist, 80),
            (flap + ".hook", edge, wrist, 64),
            (flap + ".hook", under_edge, wrist, 72),
            (flap + ".hook", entry, wrist, 72),
        ]
        angles = np.linspace(0., 149., 26)
        ranges = [before] * len(route)
        for index, angle in enumerate(angles):
            tip, rot = inner_probe_pose(hinge, sign, yoff, radius, .15, wrist, angle, 0.)
            tip[2] -= np.interp(angle, [0., 20., 85.], [.024 if inward_travel else .023, .008, 0.])
            route.append((flap + (".attempt" if index < 11 else ".sweep"), tip, rot, 48))
            ranges.append((max(0., angle - 10.), min(165., max(3.5, angle + np.interp(angle, [0., 8., 35.], [-3., -3., 8.])))))
        try:
            plan, quality = checked_waypoints(
                robot, side, route, panel_motion(panels, flap, ranges), camera_margin=LINK_MARGIN
            )
            # A large joint-branch change at a fixed fingertip goal can swing
            # the fingers through a previously released panel. Steer the wrist
            # through Cartesian poses above the opening before descending.
            if np.max(np.abs(plan[2][4] - plan[2][5])) > np.pi/2:
                turn = (wrist * measured.inv()).as_rotvec()
                rebuilt = None
                for direction in (turn, turn*(1.-2.*np.pi/max(np.linalg.norm(turn), 1e-8))):
                    count = max(2, int(np.ceil(np.linalg.norm(direction)/np.deg2rad(18.))))
                    rotation_path = [(flap + ".approach", hover,
                                      Rotation.from_rotvec(direction*t)*measured, 52)
                                     for t in np.linspace(1/count, 1., count)]
                    transit = route[:2] + rotation_path + route[3:]
                    transit_ranges = [before]*(len(transit)-len(angles)) + ranges[-len(angles):]
                    try:
                        candidate, measures = checked_waypoints(
                            robot, side, transit, panel_motion(panels, flap, transit_ranges),
                            camera_margin=LINK_MARGIN)
                    except ReachabilityError as rejected:
                        failures.append(rejected)
                        continue
                    if all(np.max(np.abs(pt[4]-pt[5])) < np.pi/2 for pt in candidate[2:2+count]):
                        rebuilt = candidate, measures, transit
                        break
                if rebuilt is None:
                    continue
                plan, quality, route = rebuilt
            return (plan, quality, yoff, radius, .15, wrist, 0., len(route) - len(angles) + 11), failures
        except ReachabilityError as rejected:
            failures.append(rejected)
    return None, failures


def open_narrow_inner(robot, carton, attempts, side, flap, sign):
    hinge = carton.hinge_position(flap)
    half_span, depth = carton.panel_dimensions(flap)
    length = carton.dimensions[0]
    seam = hinge + [sign * length/2, 0., 0.]
    other = "r" if side == "l" else "l"
    if other not in attempts.support:
        idle, idle_wrist = robot.pose(other)
        panels = observed_panels(carton, attempts)
        for dx, dy in ((.18, -.08), (.14, 0.), (.10, -.08)):
            park = [(flap+".park", idle + [sign*dx, dy, .07], idle_wrist, 180)]
            try:
                plan, _ = checked_waypoints(robot, other, park, panels)
            except ReachabilityError:
                continue
            robot.execute_planned(plan)
            break
    current, measured = robot.pose(side)
    panels = observed_panels(carton, attempts)
    failures = {}
    checked_routes = 0
    # The tapered outer pad approaches the seam alone. Close both jaws
    # around the free edge while holding the outer pad at its hook point.
    # These offsets are in the 244 mm tool frame at each jaw command.
    jaw_noses = {
        -28.: (.00751, .00042, -.04504), -20.: (.01020, .00059, -.03236),
        -12.: (.01117, .00076, -.01943), -8.: (.01101, .00085, -.01293),
        -6.: (.01077, .00089, -.00969), -4.: (.01042, .00093, -.00646),
        -3.: (.01021, .00095, -.00485),
    }
    grasp_jaw = -3.
    for jaw, y_fraction, y_lean, seam_offset, hook_tilt, inset in (
        (-28., .32, 0., -.00056, 55., .007),
        (-28., 0., 0., -.00056, 55., .007),
        (-20., .32, -.08, -.001, 42., .007),
    ):
        tilt = 12.
        nose_local = jaw_noses[jaw]
        grasp_nose = jaw_noses[grasp_jaw]

        def fingertip_goal(point, inclination):
            angle = np.deg2rad(inclination)
            direction = np.array([-sign*np.sin(angle), y_lean, -np.cos(angle)])
            direction /= np.linalg.norm(direction)
            normal = np.array([-sign*np.cos(angle), 0., np.sin(angle)])
            rot = Rotation.from_matrix(np.column_stack((direction, np.cross(normal, direction), normal)))
            return point - rot.apply(nose_local), rot

        edge = seam + [sign*seam_offset, y_fraction*half_span, 0.]
        hover, wrist = fingertip_goal(edge + [0., 0., .16], tilt)
        route = [(flap+".approach", current + [0., 0., .11], measured, 120),
                 (flap+".approach", hover, measured, 110),
                 (flap+".approach", hover, wrist, 110),
                 (flap+".seam", *fingertip_goal(edge + [0., 0., .024], tilt), 100),
                 (flap+".seam", *fingertip_goal(edge - [0., 0., .0015], tilt), 160)]
        jaws = [jaw] * len(route)
        for fraction in (.25, .5, .75, 1.):
            point = edge + [-sign*inset*fraction, 0., -.0015]
            route.append((flap+".hook", *fingertip_goal(point, tilt + (hook_tilt-tilt)*fraction), 72))
            jaws.append(jaw)
        # Counter the nose displacement as the fingers close over the 6 mm edge.
        point = edge + [-sign*inset, 0., -.003]
        tip, rot = fingertip_goal(point, hook_tilt)
        for grip, offset in jaw_noses.items():
            if grip > jaw:
                route.append((flap+".grasp", tip+rot.apply(np.subtract(nose_local, offset)), rot, 88))
                jaws.append(grip)
        before = next(panel["angle"] for panel in panels if panel["name"] == flap)
        ranges = [before] * len(route)
        radius = min(depth-.003, length/2-inset)

        def pose_at(angle):
            a = np.deg2rad(angle)
            radial = radius*np.cos(a) - np.interp(angle, [0., 4., 20., 55.], [0., .009, .009, 0.])
            vertical = np.interp(angle, [0., 4., 13., 34.], [-.003, -.007, -.012, -.004])
            point = hinge + [sign*radial, edge[1]-hinge[1], radius*np.sin(a)+vertical]
            inclination = float(np.interp(angle, [0., 12., 45.], [hook_tilt, hook_tilt+12., tilt]))
            tip, rot = fingertip_goal(point, inclination)
            # Reuse the grasp offset while tracking the panel.
            return tip + rot.apply(np.subtract(nose_local, grasp_nose)), rot

        angles = np.r_[np.linspace(0., 20., 8), np.linspace(24., 152., 28)]
        for angle in angles:
            route.append((flap+".sweep", *pose_at(angle), 60))
            ranges.append((max(0., angle-14.), min(165., angle+12.)))
            jaws.append(grasp_jaw)
        try:
            plan, quality = checked_waypoints(robot, side, route, panel_motion(panels, flap, ranges),
                                              jaws=jaws, camera_margin=LINK_MARGIN)
        except ReachabilityError as rejected:
            record_inner_rejection(attempts, flap, side, rejected, failures,
                                   edge[1]-hinge[1], "single_finger")
            continue
        checked_routes += 1
        attempts.record(flap, side, "continuous_route", "selected", approach_variant="single_finger",
                        entry_y_mm=round((edge[1]-hinge[1])*1000, 1), jaw_deg=jaw,
                        contact_radius_mm=round(radius*1000), joint_margin_deg=round(quality[2], 2),
                        clearance_above_buffer_mm=round(quality[3]*1000, 1))
        attempts.manipulated.add(flap)
        probe = len(route) - len(angles) + 11
        robot.execute_planned(plan[:probe])
        if not attempts.follows(flap, side, before):
            current, measured = robot.pose(side)
            panels = observed_panels(carton, attempts)
            continue
        robot.execute_planned(plan[probe:])

        def release_move(label, goals, duration):
            tip, measured_wrist = robot.pose(side)
            route = [(label, tip, measured_wrist, 60), (label, goals[side], measured_wrist, duration)]
            retreat, _ = checked_waypoints(robot, side, route, observed_panels(carton, attempts),
                                            jaws=[jaw, jaw])
            robot.execute_planned(retreat)

        def reopen(observed):
            angles = np.linspace(observed-5., 155., 10)
            route = [(flap+".reopen", *pose_at(angle), 48) for angle in angles]
            ranges = [(max(0., angle-15.), min(165., angle+15.)) for angle in angles]
            recatch, _ = checked_waypoints(
                robot, side, route, panel_motion(observed_panels(carton, attempts), flap, ranges),
                jaws=[grasp_jaw] * len(route), camera_margin=LINK_MARGIN)
            robot.execute_planned(recatch)

        if attempts.released(flap, side, release_move, reopen=reopen) != "not_open":
            return True
        current, measured = robot.pose(side)
        panels = observed_panels(carton, attempts)
    attempts.record(flap, side, "continuous_route",
                    "no_following_route" if checked_routes else "no_clear_route",
                    rejection_count=len(failures), checked_routes=checked_routes)
    return False


def open_inner_from_cavity(robot, carton, attempts, side, flap, sign):
    """Hook beneath the remaining leaf after RGB-D confirms its neighbor is stable."""
    hinge = carton.hinge_position(flap)
    half_span, depth = carton.panel_dimensions(flap)
    other = "r" if side == "l" else "l"
    panels = observed_panels(carton, attempts)
    idle, idle_wrist = robot.pose(other)
    for dx, dy, dz in ((.18, -.13, .10), (.18, -.12, .16), (.13, -.15, .16), (.16, -.10, .04)):
        park = [(flap + ".park", idle + [sign * dx, dy, dz], idle_wrist, 200)]
        try:
            motion, _ = checked_waypoints(robot, other, park, panels, camera_margin=LINK_MARGIN)
        except ReachabilityError:
            continue
        robot.execute_planned(motion)
        break

    failures = {}
    for yaw, pitch, roll, lateral in ((75., -85., -70., -.40),
                                      (105., -85., -70., 0.),
                                      (75., -85., -70., .38)):
        panels = observed_panels(carton, attempts)
        before = next(panel["angle"] for panel in panels if panel["name"] == flap)
        current, measured = robot.pose(side)
        a = np.deg2rad(yaw)
        wrist = orientation([-sign * np.cos(a), np.sin(a), np.tan(np.deg2rad(pitch))])
        wrist *= Rotation.from_rotvec([-sign * np.deg2rad(roll), 0., 0.])
        yoff = lateral * half_span
        radius = depth - .008
        reach = depth + .039
        dip = .025
        edge = hinge + [sign * reach, yoff, .023]
        hover = edge + [0., 0., .137]
        route = [
            (flap + ".approach", current + [0., 0., .11], measured, 110),
            (flap + ".approach", hover, measured, 120),
            (flap + ".approach", hover, wrist, 135),
            (flap + ".hook", edge, wrist, 130),
            (flap + ".hook", hinge + [sign * reach, yoff, -dip], wrist, 140),
            (flap + ".hook", hinge + [sign * radius, yoff, -dip], wrist, 130),
        ]

        def sweep_pose(angle):
            theta = np.deg2rad(angle)
            lift = (depth + .001) * np.sin(theta)
            offset = np.interp(angle, [0., 25., 85.], [dip, .011, .004])
            return hinge + [sign * radius * np.cos(theta), yoff, lift - offset], wrist

        probe_end = len(route) + 11
        ranges = [before] * len(route)
        for angle in np.linspace(0., 154., 32):
            route.append((flap + ".sweep", *sweep_pose(angle), 50))
            upper = max(4., angle + np.interp(angle, [0., 12., 35.], [-2., -2., 12.]))
            ranges.append((max(0., angle - 15.), min(165., upper)))
        try:
            plan, quality = checked_waypoints(
                robot, side, route, panel_motion(panels, flap, ranges), camera_margin=LINK_MARGIN)
        except ReachabilityError as rejected:
            record_inner_rejection(attempts, flap, side, rejected, failures, yoff, "cavity")
            continue
        attempts.record(flap, side, "continuous_route", "selected", approach_variant="cavity",
                        entry_y_mm=round(yoff * 1000, 1), contact_radius_mm=round(radius * 1000, 1),
                        clearance_above_buffer_mm=round(quality[3] * 1000, 1))
        attempts.manipulated.add(flap)
        robot.execute_planned(plan[:probe_end])
        if not attempts.follows(flap, side, before):
            continue
        robot.execute_planned(plan[probe_end:])

        def release_move(label, goals, ticks):
            checked_motion(robot, carton, attempts, label, goals, wrist, ticks)

        def reopen(observed):
            angles = np.linspace(observed - 5., 154., 12)
            route = [(flap + ".reopen", *sweep_pose(angle), 50) for angle in angles]
            ranges = [(max(0., angle - 18.), min(165., angle + 14.)) for angle in angles]
            recatch, _ = checked_waypoints(robot, side, route, panel_motion(
                observed_panels(carton, attempts), flap, ranges), camera_margin=LINK_MARGIN)
            robot.execute_planned(recatch)

        if attempts.released(flap, side, release_move, reopen=reopen) != "not_open":
            return True
    return False


def explore_narrow_seam(robot, carton, attempts, side, depressed_flap, sign):
    """Hold one leaf down while the second wrist hooks under the free edge."""
    lift_side = "r" if side == "l" else "l"
    target_flap = FLAPS[3] if depressed_flap == FLAPS[2] else FLAPS[2]
    hinge = carton.hinge_position(depressed_flap)
    target_hinge = carton.hinge_position(target_flap)
    half_span, depth = carton.panel_dimensions(depressed_flap)
    phase = depressed_flap + ".active_press"
    lift_phase = target_flap + ".under_edge"

    def stable_panels():
        panels = observed_panels(carton, attempts)
        for panel in panels:
            name = panel["name"]
            if name in attempts.stable_angles:
                angle = attempts.stable_angles[name]
                panel["angle"] = (angle - 4., angle + 4.)
        return panels

    def intervals(panels, **angles):
        return [dict(panel, angle=angles.get(panel["name"], panel["angle"])) for panel in panels]

    def check(hand, route, panels, jaw=0.):
        return checked_waypoints(
            robot, hand, route, panels, jaws=[jaw] * len(route), camera_margin=LINK_MARGIN)

    def press_route(lateral, yaw, pitch, roll, transit, radius, preload):
        azimuth = np.deg2rad(yaw)
        wrist = orientation([sign * np.cos(azimuth), np.sin(azimuth),
                             np.tan(np.deg2rad(pitch))])
        wrist *= Rotation.from_euler("x", sign * roll, degrees=True)
        nose = wrist.apply([.010, 0., 0.])

        def pose(angle, extra_height):
            a = np.deg2rad(angle)
            radial = radius * np.cos(a) - .006 * np.sin(a)
            height = radius * np.sin(a) + .006 * np.cos(a)
            return hinge + [sign * radial, lateral, height + extra_height] - nose

        current, measured = robot.pose(side)
        turn = pose(0., transit[2]) + [sign * transit[0], transit[1], 0.]
        start = current + [0., 0., max(.085, turn[2] - current[2])]
        halfway = Rotation.from_rotvec(.5 * (wrist * measured.inv()).as_rotvec()) * measured
        approach = [(phase + ".align", start, measured, 110),
                    (phase + ".align", turn, measured, 115),
                    (phase + ".align", turn, halfway, 90),
                    (phase + ".align", turn, wrist, 100)]
        approach += [(phase + ".lower", pose(0., z), wrist, 80)
                     for z in (.078, .030, .002)]
        press = [(phase + ".lower", pose(angle, -.002), wrist, 78)
                 for angle in (-5., -10., -15., -20., -25.)]
        if preload:
            press.extend((phase + ".lower", press[-1][1] + [0., 0., -preload / 3], wrist, 68)
                         for _ in range(3))
        retreat = [(phase + ".retreat", pose(angle, z), wrist, 90)
                   for angle, z in ((-25., .035), (0., .090))]
        return approach + press, retreat

    def lift_route():
        # Rotate at the staging pose, before crossing the pressing wrist.
        azimuth = np.deg2rad(-45.541388)
        wrist = orientation([sign * np.cos(azimuth), np.sin(azimuth),
                             np.tan(np.deg2rad(-65.779098))])
        wrist *= Rotation.from_euler("x", sign * 167.138811, degrees=True)
        current, measured = robot.pose(lift_side)
        stage = current + [-sign * .00654, -.02474, .12576]
        halfway = Rotation.from_rotvec(.5 * (wrist * measured.inv()).as_rotvec()) * measured

        def rotate(rotation):
            shaft = [.244, 0., 0.]
            return stage + .6 * (rotation.apply(shaft) - measured.apply(shaft))

        # The TCP lies between the jaws. With the jaws spread, the lower
        # fingertip is below the edge while the other stays clear of the top.
        edge = target_hinge + [-sign * (depth - .0181), -.59355 * half_span, -.005431]
        contact = edge + [sign * .028032, 0., 0.]
        route = [(lift_phase + ".align", tip, rotation, 110) for tip, rotation in (
            (stage, measured), (rotate(halfway), halfway), (rotate(wrist), wrist),
            (edge + [sign * .040, 0., .130], wrist))]
        route += [(lift_phase + ".lower", edge + [0., 0., z], wrist, 80)
                  for z in (.072, .040, .022, .009, 0.)]
        route += [(lift_phase + ".insert", tip, wrist, 60)
                  for tip in np.linspace(edge, contact, 7)[1:]]
        jaws = [-36.] * len(route)
        # Track the moving finger pad as the jaws close around the edge.
        for fraction in np.linspace(.2, 1., 5):
            tip = contact + [-sign * .010 * fraction, 0., 0.]
            route.append((lift_phase + ".close", tip, wrist, 60))
            jaws.append(-36. + 36. * fraction)
        start = route[-1][1]

        def sweep(angle):
            theta = np.deg2rad(angle)
            radial = (depth - .007) * (np.cos(theta) - 1.) - min(1., angle / 20.) * .030
            lift = depth * np.sin(theta) + np.interp(angle, [0., 20., 85.], [0., .008, .012])
            # Maintain contact as the pad rolls over toward vertical.
            ramp = np.clip((angle - 45.) / 50., 0., 1.)
            return start + [-sign * (radial + .036 * ramp), 0., lift + .014 * ramp]

        bounds = [(-4., 4.)] * len(route)
        for angle in np.arange(0., 46., 5.):
            route.append((lift_phase + ".follow", sweep(angle), wrist, 60))
            jaws.append(0.)
            upper = angle + np.interp(angle, [0., 15., 35.], [3., 3., 12.])
            bounds.append((max(-4., angle - 14.), max(5., upper)))
        return route, bounds, jaws, sweep, wrist

    def finish_lift(sweep, wrist, panels):
        angles = np.linspace(45., 154., 24)[1:13]
        route = [(lift_phase + ".sweep", sweep(a), wrist, 54) for a in angles]
        bounds = [(a - 27., a + 12.) for a in angles]
        jaws = [0.] * len(route)
        # Spread the pads over the crest, then press down along the outside.
        crest = sweep(angles[-1])
        shift = np.array([-sign * .010, .012, -.008])
        for f in np.linspace(.2, 1., 5):
            route.append((lift_phase + ".turn", crest + f * shift, wrist, 36))
            jaws.append(-30. * f)
            bounds.append((60., 110.))

        def push(f):
            return crest + shift + [sign * .065 * f, 0., -.039 * f - .029 * f**3]

        def push_range(f):
            return 76. + f * 64., min(165., 108. + f * 77.)

        fractions = np.linspace(0., 1., 13)
        for f in fractions:
            route.append((lift_phase + ".push", push(f), wrist, 38))
            jaws.append(-30.)
            bounds.append(push_range(f))
        move, quality = checked_waypoints(
            robot, lift_side, route, panel_motion(panels(), target_flap, bounds),
            jaws=jaws, camera_margin=LINK_MARGIN)
        attempts.record(target_flap, lift_side, "active_press_sweep", "selected",
                        clearance_above_buffer_mm=round(quality[3] * 1000., 2),
                        joint_margin_deg=round(quality[2], 2))
        robot.execute_planned(move)

        def release_move(label, goals, duration):
            _, measured = robot.pose(lift_side)
            motion, _ = check(lift_side, [(label, goals[lift_side], measured, duration)],
                              panels(), -30.)
            robot.execute_planned(motion)

        def reopen(angle):
            # Rejoin the outside arc slightly ahead of a returning panel.
            index = int(np.clip((angle - 100.) / 5. - 2., 0, 11))
            route, bounds = [], []
            for f in fractions[index:]:
                route.append((lift_phase + ".recatch", push(f), wrist, 38))
                lower, upper = push_range(f)
                bounds.append((min(angle - 12., lower) if f < .6 else lower,
                               min(165., max(angle + 8., upper))))
            motion, _ = check(lift_side, route, panel_motion(panels(), target_flap, bounds), -30.)
            robot.execute_planned(motion)

        return attempts.released(target_flap, lift_side, release_move, reopen=reopen) == "stable"

    if side == "r":
        press_poses = (
            (.45645, -3.2076, -63.6716, -126.3625, (-.058847, -.059761, .108791), .391, .005),
            (.62823, -27.5645, -77.1000, 54.1252, (-.034780, -.001404, .124680), .515, 0.),
        )
    else:
        press_poses = (
            (-.67072, 189.2144, -86.6353, 125.5268, (-.067005, .008744, .163299), .562, 0.),
            (-.51, 176.4, -81.4, 147.7, (-.038, -.013, .122), .510, 0.),
        )
    for lateral, yaw, pitch, roll, transit, radius, preload in press_poses:
        before = carton.shallow_inner_angle(depressed_flap)
        target_before = carton.shallow_inner_angle(target_flap)
        if (before is None or target_before is None or abs(before) > 4.
                or abs(target_before) > 4.):
            attempts.record(depressed_flap, side, "active_press", "seam_unobserved",
                            before_deg=before, target_deg=target_before)
            return False

        press, retreat = press_route(lateral * half_span, yaw, pitch, roll, transit,
                                     radius * depth, preload)

        def resting_panels():
            return intervals(stable_panels(), **{target_flap: (-4., 4.)})

        full_range = (-26., 4.)
        try:
            plan, quality = check(side, press + retreat, panel_motion(
                resting_panels(), depressed_flap, [full_range] * (len(press) + len(retreat))))
        except ReachabilityError as exc:
            attempts.record(depressed_flap, side, "active_press", "route_rejected",
                            before_deg=before, rejected_goal=exc.details)
            continue

        robot.execute_planned(plan[:len(press)])
        robot.wait(36, phase + ".hold")
        held = carton.shallow_inner_angle(depressed_flap)
        target_angle = carton.shallow_inner_angle(target_flap)
        step_gap = None
        if held is not None and target_angle is not None:
            step_gap = float(depth * (np.sin(np.deg2rad(target_angle)) - np.sin(np.deg2rad(held))))
        confirmed = (held is not None and held <= -12. and target_angle is not None
                     and abs(target_angle) <= 4. and step_gap >= .017)
        attempts.record(depressed_flap, side, "active_press",
                        "held_gap" if confirmed else "gap_unconfirmed",
                        before_deg=before, depressed_deg=held, target_deg=target_angle,
                        step_gap_mm=None if step_gap is None else round(step_gap * 1000., 2),
                        clearance_above_buffer_mm=round(quality[3] * 1000., 2),
                        joint_margin_deg=round(quality[2], 2))

        def withdraw_press(target_lift=None):
            angles = {depressed_flap: full_range}
            angle = (carton.shallow_inner_angle(target_flap) if target_lift is None
                     else target_lift)
            if angle is not None:
                angles[target_flap] = (angle - 4., angle + 4.)
            move, margin = check(side, retreat, intervals(stable_panels(), **angles))
            robot.execute_planned(move)
            robot.wait(100, phase + ".recover")
            recovered = carton.shallow_inner_angle(depressed_flap)
            attempts.record(depressed_flap, side, "active_press_retreat", "cleared",
                            recovered_deg=recovered, clearance_above_buffer_mm=round(margin[3] * 1000., 2))

        if not confirmed:
            withdraw_press()
            continue

        def held_panels():
            return intervals(stable_panels(), **{
                depressed_flap: (-26., max(-17., held + 4.))
            })

        route, bounds, jaws, sweep, wrist = lift_route()
        try:
            plan, quality = checked_waypoints(
                robot, lift_side, route, panel_motion(held_panels(), target_flap, bounds),
                jaws=jaws, camera_margin=LINK_MARGIN)
        except ReachabilityError as exc:
            attempts.record(target_flap, lift_side, "active_press_insert", "route_rejected",
                            rejected_goal=exc.details)
            withdraw_press()
            continue

        attempts.record(target_flap, lift_side, "active_press_insert", "route_selected",
                        clearance_above_buffer_mm=round(quality[3] * 1000., 2),
                        joint_margin_deg=round(quality[2], 2))
        attempts.manipulated.add(target_flap)
        robot.execute_planned(plan)
        following = attempts.follows(target_flap, lift_side, target_angle)
        lifted = carton.angle(target_flap) if following else None
        if lifted is None or lifted < 30.:
            position, measured = robot.pose(lift_side)
            move, _ = check(lift_side, [(lift_phase + ".retreat",
                                        position + [0., 0., .105], measured, 105)], held_panels())
            robot.execute_planned(move)
            withdraw_press()
            continue

        withdraw_press(lifted)
        recovered = carton.shallow_inner_angle(depressed_flap)
        if recovered is None or abs(recovered) > 4.:
            return False

        def released_panels():
            return intervals(stable_panels(), **{depressed_flap: (-4., 4.)})

        return finish_lift(sweep, wrist, released_panels)
    return False


def open_inner(robot, carton, attempts, side, flap, sign, center):
    _, depth = carton.panel_dimensions(flap)
    if carton.dimensions[0] - 2*depth < .02:
        opposite = FLAPS[3] if flap == FLAPS[2] else FLAPS[2]
        if attempts.stable_angles.get(opposite, 0.) > 140. and not attempts.support:
            return open_inner_from_cavity(robot, carton, attempts, side, flap, sign)
        return open_narrow_inner(robot, carton, attempts, side, flap, sign)
    hinge = carton.hinge_position(flap)
    left = side == "l"
    for attempt in range(2):
        panels = observed_panels(carton, attempts)
        before = next(panel["angle"] for panel in panels if panel["name"] == flap)
        current, measured = robot.pose(side)
        failures = {}
        selected, steep_failures = steep_inner_route(
            robot, side, flap, sign, hinge, panels, before, attempt,
            inward_travel=carton.dimensions[2] < .25,
        )
        for rejected in steep_failures:
            record_inner_rejection(attempts, flap, side, rejected, failures, 0., "steep")
        approach_index = "steep"
        for yoff, radius, cant, approach_index in (
            (yoff, radius, cant, approach_index)
            for yoff in (-.005, .025, -.035, .065, -.065, .095)
            for radius in (.145, .135)
            for cant in (-4., -3., -2.)
            for approach_index in range(6)
        ):
            if selected is not None:
                approach_index = "steep"
                break
            yoff += attempt * .01
            pivot = hinge + [sign * (.173 if left else .201), yoff, .090 if left else .108]
            hook = []
            for tilt in np.linspace(.02, 1.06 if left else .50, 12):
                wrist, direction = inner_hook(sign, left, tilt, True, (0., cant, 0.))
                hook.append((pivot + .150 * direction, wrist))
            approach = list(inner_approaches(
                current, measured, hinge, center, sign, yoff, hook[0]
            ))[approach_index]
            prefix = [(flap + ".approach", tip, wrist, 72) for tip, wrist in approach]
            prefix += [(flap + ".hook", tip, wrist, 48) for tip, wrist in hook]
            try:
                _, _ = checked_waypoints(robot, side, prefix, panels)
            except ReachabilityError as rejected:
                record_inner_rejection(attempts, flap, side, rejected, failures, yoff, approach_index)
                continue

            for probe_wrist, scale in inner_contact_variants(side, sign):
                lift = .150
                contact, _ = inner_probe_pose(hinge, sign, yoff, radius, lift, probe_wrist, 0., scale)
                hook_tip, hook_wrist = hook[-1]
                hover_z = max(hook_tip[2], hinge[2] + .17)
                above_hook = np.array([*hook_tip[:2], hover_z])
                above_contact = np.array([*contact[:2], hover_z])
                route = prefix + [
                    (flap + ".transition.lift", above_hook, hook_wrist, 72),
                    (flap + ".transition.align", above_contact, hook_wrist, 72),
                    (flap + ".transition.rotate", above_contact, probe_wrist, 80),
                ]
                ranges = [before] * len(route)
                angles = np.linspace(0., 146., 32)
                for index, angle in enumerate(angles):
                    tip, wrist = inner_probe_pose(hinge, sign, yoff, radius, lift, probe_wrist, angle, scale)
                    route.append((flap + (".attempt" if index < 14 else ".sweep"), tip, wrist, 48))
                    previous = angles[max(0, index - 1)]
                    ranges.append((max(0., previous - 12.), min(165., angle + 14.)))
                try:
                    plan, quality = checked_waypoints(
                        robot, side, route, panel_motion(panels, flap, ranges)
                    )
                except ReachabilityError as rejected:
                    record_inner_rejection(attempts, flap, side, rejected, failures, yoff, approach_index)
                    continue
                selected = plan, quality, yoff, radius, lift, probe_wrist, scale, len(route) - len(angles) + 14
                break
            if selected is not None:
                break
        if selected is None:
            attempts.record(flap, side, "continuous_route", "no_clear_route", rejection_count=len(failures))
            return False
        plan, quality, yoff, radius, lift, probe_wrist, scale, probe_end = selected
        attempts.record(flap, side, "continuous_route", "selected",
                        position_error_mm=round(quality[0] * 1000, 1),
                        rotation_error_deg=round(quality[1], 2),
                        joint_margin_deg=round(quality[2], 2),
                        clearance_above_buffer_mm=round(quality[3] * 1000, 1),
                        contact_radius_mm=round(radius * 1000),
                        entry_y_mm=round(yoff * 1000, 1), approach_variant=approach_index,
                        probe_wrist_xyzw=probe_wrist.as_quat().tolist(), rotation_scale=scale)
        attempts.manipulated.add(flap)
        robot.execute_planned(plan[:probe_end])
        if not attempts.follows(flap, side, before):
            continue
        robot.execute_planned(plan[probe_end:])

        def release_move(label, goals, duration):
            checked_motion(robot, carton, attempts, label, goals, plan[-1][2][1], duration)

        def reopen(observed):
            angles = np.linspace(max(0., observed - 5.), 153., 10)
            route = [
                (flap + (".reengage" if index == 0 else ".reopen"), *inner_probe_pose(
                    hinge, sign, yoff, radius, lift, probe_wrist, angle, scale), 48)
                for index, angle in enumerate(angles)
            ]
            ranges = [(max(0., angle - 12.), min(165., angle + (14. if index == 0 else 8.)))
                      for index, angle in enumerate(angles)]
            next_plan, _ = checked_waypoints(
                robot, side, route, panel_motion(observed_panels(carton, attempts), flap, ranges),
                camera_margin=LINK_MARGIN,
            )
            robot.execute_planned(next_plan)

        if attempts.released(flap, side, release_move, reopen=reopen) != "not_open":
            return True
    return False


def record_inner_rejection(attempts, flap, side, rejected, failures, yoff, approach_index):
    detail = rejected.details or {}
    key = (detail.get("reason"), detail.get("phase"), detail.get("link"), detail.get("obstacle"))
    if key not in failures:
        failures[key] = detail
        attempts.record(flap, side, "continuous_route", "rejected",
                        entry_y_mm=round(yoff * 1000, 1), approach_variant=approach_index,
                        rejected_goal=detail)


@overload
def main(robot: RobotActions, carton: CartonFeedback, params, *, attempts: None = None) -> bool: ...


@overload
def main(robot: CheckedRobotActions, carton: VisualCartonFeedback, params, *, attempts: "Attempts") -> bool: ...


def main(robot, carton, params, *, attempts=None) -> bool:
    if attempts is not None and getattr(carton, "yaw", 0.):
        from .attempts import Attempts
        from .policy_f1_free import CartonFrame, LocalArms

        carton = CartonFrame(carton)
        robot = LocalArms(robot, carton)
        attempts = Attempts(robot, carton, attempts.emit)
    front, back, il, ir = FLAPS
    center = (carton.hinge_position(front) + carton.hinge_position(back)) / 2
    p = {}
    rot = {}
    jaw = {"l": 0.0, "r": 0.0}

    def go(label, goals, duration=90):
        targets = {s: (np.asarray(pos), rot[s], jaw[s]) for s, pos in goals.items()}
        try:
            robot.move(label, targets, duration)
        except ReachabilityError as rejected:
            if not attempts or len(goals) != 1:
                raise
            # An unloaded withdrawal can preserve the measured wrist rotation.
            # The backend checks the alternative pose before issuing motion.
            side, point = next(iter(goals.items()))
            _, measured = robot.pose(side)
            if label.endswith((".release", ".clear")):
                alternative = measured
            elif label.startswith("Inner") and label.endswith((
                ".approach", ".insert", ".attempt", ".sweep", ".hook", ".reopen"
            )):
                # A rejected approach waypoint can be position limited even
                # when its orientation error is small. Reduce only the wrist
                # rotation correction for this waypoint, then blend back on
                # subsequent checked waypoints along the same clearance path.
                correction = (measured * rot[side].inv()).as_rotvec()
                weight = min(1., np.deg2rad(5.) / max(np.linalg.norm(correction), 1e-9))
                alternative = Rotation.from_rotvec(weight * correction) * rot[side]
            else:
                raise
            robot.move(label, {side: (point, alternative, jaw[side])}, duration)
            attempts.record(label.split(".")[0], side, "reach_retry", "adjusted_wrist",
                            rejected_goal=rejected.details)

    def path(label, goals, n=5, duration=48):
        starts = {s: robot.pose(s)[0] for s in goals}
        for frac in np.linspace(1 / n, 1, n):
            go(
                label,
                {s: starts[s] * (1 - frac) + end * frac for s, end in goals.items()},
                duration,
            )

    for s in ("l", "r"):
        pos, r = robot.pose(s)
        rot[s] = r
        p[s] = pos + [0, -0.07, 0.28]
    path("raise", p)
    # The workcell latches all non-arm and non-gripper joints at reset. Do not
    # issue a torso command here, even when legacy parameter files contain one.
    robot.wait(180)
    if attempts:
        for side, flap, sign in (("l", front, 1), ("r", back, -1)):
            if not open_outer(robot, carton, attempts, side, flap, sign, center, params["depth"]):
                return False
            if len(attempts.support) == 2:
                return False
            rot[side] = robot.pose(side)[1]
    else:
        for s, sgn in (("l", 1), ("r", -1)):
            rot[s] = orientation([sgn * .65, .75, -.10])
        entry_height = .006 if carton.rebound else .019
        start = {"l": center + [-.235, -.024, entry_height],
                 "r": center + [.235, .024, entry_height]}
        path("outer.align", {s: pt + [0, 0, .105] for s, pt in start.items()}, 8)
        path("outer.lower", start)
        insert = {"l": start["l"] + [.072, 0, params["depth"]],
                  "r": start["r"] + [-.072, 0, params["depth"]]}
        path("outer.insert", insert, 7)
        for side, flap, sign in (("l", front, 1), ("r", back, -1)):
            for angle in np.linspace(15, 142, 27):
                a = np.deg2rad(angle)
                goal = carton.hinge_position(flap) + [
                    insert[side][0] - center[0], sign * .122 * np.cos(a),
                    .122 * np.sin(a) - .012,
                ]
                go(flap + ".sweep", {side: goal}, 42)
            if not carton.is_qualified(flap):
                return False
    inner_order = [(ir, -1), (il, 1)]
    if (attempts and not attempts.support and carton.dimensions[0] - 2 * carton.inner_depth < .02
            and all(attempts.stable_angles.get(flap, 0.) > 140. for flap in (front, back))):
        for side, flap, sign in (("r", ir, -1), ("l", il, 1)):
            if explore_narrow_seam(robot, carton, attempts, side, flap, sign):
                if not open_inner_from_cavity(robot, carton, attempts, side, flap, sign):
                    return False
                robot.wait(60, "verify")
                return True
            if attempts.support:
                return False
    if attempts and ("r" in attempts.support or (
            not attempts.support and carton.dimensions[0] - 2*carton.inner_depth < .02)):
        inner_order.reverse()
    for n, sgn in inner_order:
        s = "r" if n == ir else "l"
        if attempts and s in attempts.support:
            if s != "l" or attempts.support[s] != front or "r" in attempts.support:
                return False
        if n == il and (("l" in attempts.support) if attempts else not carton.is_holding(front)):
            # Return outside the right wall before changing wrist orientation.
            if attempts:
                tip, measured = robot.pose("r")
                wrist = orientation([-1., .22, -.12]) * Rotation.from_euler("x", -25., degrees=True)
                half_length, panel_depth = carton.panel_dimensions(front)
                scale = panel_depth / .150
                outside = center + [half_length+.040, -.034*scale, .014*scale]
                contact_x = half_length-.025*scale
                transfer = [
                    ("transfer.out", tip + [.10, 0., .015], measured, 144),
                    ("transfer.clear", tip + [.10, 0., .235], measured, 144),
                    ("transfer.above", outside + [0., 0., .121], wrist, 168),
                    ("transfer.lower", outside, wrist, 144),
                    ("transfer.insert", center + [contact_x, -.034*scale, .014*scale], wrist, 144),
                    ("transfer.hold", carton.hinge_position(front) +
                     [contact_x, -.074*scale, .073*scale], wrist, 192),
                ]
                plan, _ = checked_waypoints(robot, "r", transfer, observed_panels(carton, attempts))
                robot.execute_planned(plan)
                supported = carton.angle(front)
                if supported is None or supported < 85:
                    attempts.record(front, "r", "transfer", "unconfirmed", angle_deg=supported)
                    return False
                attempts.support["r"] = front
                del attempts.support["l"]
            else:
                path("transfer.out", {"r": robot.pose("r")[0] + [.10, 0, .015]}, 6)
                path("transfer.clear", {"r": robot.pose("r")[0] + [0, 0, .22]}, 6)
                rot["r"] = orientation([-.65, .75, -.10])
                path("transfer.above", {"r": center + [.235, -.025, .14]}, 8)
                path("transfer.lower", {"r": center + [.235, -.025, .019]}, 6)
                path("transfer.insert", {"r": center + [.163, -.025, .019]}, 6)
                path("transfer.hold", {"r": carton.hinge_position(front) + [.16, -.074, .073]}, 12)
        if attempts:
            if not open_inner(robot, carton, attempts, s, n, sgn, center):
                return False
            continue

        yoff = -.075 if n == il else -.055
        path(n + ".clear", {s: robot.pose(s)[0] + [0, 0, .18]}, 5)
        rot[s], _ = inner_hook(sgn, n == il, .02, False)
        hinge = carton.hinge_position(n)
        edge = hinge + [sgn * .201, yoff, .19]
        path(n + ".approach", {s: edge}, 8)
        path(n + ".insert", {s: edge - [0, 0, .216]}, 8)
        pivot = hinge + [sgn * (.173 if n == il else .201), yoff, .090 if n == il else .108]
        for tilt in np.linspace(.02, 1.06 if n == il else .65, 22):
            rot[s], direction = inner_hook(sgn, n == il, tilt, False)
            go(n + ".hook", {s: pivot + direction * .150}, 45)
        for angle in np.linspace(0, 140, 32):
            a = np.deg2rad(angle)
            go(n + ".sweep", {s: hinge + [sgn * .092 * np.cos(a), yoff, .105 * np.sin(a) - .003]}, 48)
        if not carton.is_qualified(n):
            return False
    robot.wait(60, "verify")
    return True
