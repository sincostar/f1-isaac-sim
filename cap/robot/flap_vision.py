"""Estimate four flap angles from calibrated robot RGB-D and known carton dimensions."""
import numpy as np
from ..environment.feedback import FLAPS


def cardboard_points(rgb, depth, intr, distortion, min_depth=.02):
    """Unproject cardboard-coloured pixels into the USD camera frame (metres)."""
    r, g, b = np.moveaxis(np.asarray(rgb)[..., :3].astype(float), -1, 0)
    z = np.asarray(depth).reshape(r.shape)
    keep = (r > g + 4) & (g > b + 8) & (r > 1.18*b) & (z > min_depth) & (z < 2)
    v, u = np.where(keep & np.isfinite(z))
    fx, fy, cx, cy = intr
    xd, yd = (u + .5 - cx)/fx, (v + .5 - cy)/fy
    x, y = xd, yd
    k1, k2, p1, p2, k3 = distortion
    for _ in range(5):
        r2 = x*x + y*y
        radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
        x, y = ((xd - 2*p1*x*y - p2*(r2 + 2*x*x))/radial,
                (yd - p1*(r2 + 2*y*y) - 2*p2*x*y)/radial)
    return np.column_stack((x, -y, -np.ones_like(x))) * z[v, u, None]


class LocalizationError(ValueError):
    """RGB-D does not support a reliable carton localization."""


TABLE_Z = .722
# Length, width, body height and closed-panel depths, in metres.
CATALOG = ((.400, .300, .300, .150, .150),
           (.400, .300, .200, .150, .150),
           (.200, .200, .150, .100, .098))


def localize(cloud, table_z=TABLE_Z):
    above = cloud[np.isfinite(cloud).all(axis=1) & (cloud[:, 2] > table_z + .018)]
    matches = []
    evidence = []
    for model in CATALOG:
        length, width, height, depth, _ = model
        rim = table_z + height
        # The closed outer lids rise gently from the rim toward their seam.
        top = above[(above[:, 2] > rim + .002)
                    & (above[:, 2] < rim + .018 + .235 * depth)]
        if len(top) < 300:
            continue
        lo, hi = np.percentile(top[:, :2], [.4, 99.6], axis=0)
        dx, dy = hi-lo
        if dx > length + .033 or dy > width + .018:
            # Remote cardboard-coloured points can share the lid height.
            # Recover the dense cluster before measuring its complete bounds.
            core_lo, core_hi = np.percentile(top[:, :2], [10., 90.], axis=0)
            if np.any(core_hi-core_lo > [length, width]):
                continue
            center = (core_lo+core_hi)/2
            top = top[np.all(abs(top[:, :2]-center) < [length/2+.022, width/2+.022], axis=1)]
            if len(top) < 300:
                continue
            lo, hi = np.percentile(top[:, :2], [.4, 99.6], axis=0)
            dx, dy = hi-lo
        evidence.append((height, round(float(dx), 3), round(float(dy), 3)))
        if abs(dx-length) > .033 or not .55*width < dy < width+.018:
            continue
        # Distributed planar support excludes a height slice through the walls.
        front = top[(top[:, 1]>lo[1]+.10*depth) & (top[:, 1]<lo[1]+.67*depth)
                    & (abs(top[:, 0]-(lo[0]+hi[0])/2)<.40*length)]
        if len(front) < 100:
            continue
        slope, intercept = np.polyfit(front[:, 1]-lo[1], front[:, 2], 1)
        if (not -.03 < slope < .35 or abs(intercept-rim-.0135) > .010
                or np.median(abs(front[:, 2]-intercept-slope*(front[:, 1]-lo[1]))) > .003):
            continue
        if dy < width-.015:
            if not (.10 < slope < .27 and abs(dx-length) < .05*length):
                continue
            hi[1] = lo[1]+width
        elif dy < width and .10 < slope < .27:
            # If the far edge loses a row to perspective, the top face
            # still starts outside the front wall by the hinge offset
            # plus the horizontal projection of the 6 mm panel thickness.
            inset = .0018 + .006*np.sin(np.arctan(slope))
            hi[1] = lo[1] + width + 2*inset
        center = (lo+hi)/2
        # A quantile can miss an entire far row at the lid silhouette.
        # Independently back-project both top planes to their hinge axes.
        # Retain the silhouette within 1 mm to avoid amplifying depth noise.
        estimates = []
        for sign in (-1, 1):
            radial = sign*(top[:, 1]-center[1])
            patch = top[(radial > .10*width) & (radial < .40*width)
                        & (abs(top[:, 0]-center[0]) < .4*length)]
            if len(patch) < 100:
                continue
            # Seed from the front slope so the lower face visible from
            # the back cannot tilt the initial least-squares fit.
            offsets = patch[:, 2] + sign*slope*patch[:, 1]
            inlier = abs(offsets-np.median(offsets)) < .002
            if inlier.sum() < max(100, .75*len(patch)):
                continue
            k, b = np.polyfit(patch[inlier, 1], patch[inlier, 2], 1)
            if .10 < -sign*k < .27:
                hinge_y = (rim + .0075 + .006*np.hypot(1, k) - b)/k
                estimates.append(hinge_y - sign*(width/2 + .0018))
        if len(estimates) == 2 and np.ptp(estimates) < .001:
            refined = np.mean(estimates)
            if .001 < abs(refined-center[1]) < .005:
                # A shallow plane magnifies depth bias when extrapolated.
                # Give the two independent measurements equal weight.
                center[1] = (center[1] + refined) / 2
        matches.append((model, center))
    if len(matches) != 1:
        raise LocalizationError(f"Expected one supported closed lid, found {len(matches)}; "
                                f"observed (height, X span, Y span) in metres: {evidence}")
    return matches[0]


def _basis(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def panel_axes(flap, yaw=0.):
    i = FLAPS.index(flap)
    basis = _basis(yaw)
    return basis[:, int(i < 2)] * (-1 if i % 2 else 1), basis[:, int(i >= 2)]


def _dominant_axis(xy, prior):
    """Find a long straight wall, folding orthogonal lines onto a common yaw."""
    if len(xy) < 60:
        return prior
    rng = np.random.default_rng(42)
    pairs = rng.integers(len(xy), size=(256, 2))
    directions = xy[pairs[:, 1]] - xy[pairs[:, 0]]
    use = np.linalg.norm(directions, axis=1) > .065
    if not use.any():
        return prior
    directions = directions[use]
    normals = directions[:, ::-1] * [1., -1.]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    offsets = (xy[pairs[use, 0]] * normals).sum(1)
    sample = xy[::max(1, len(xy)//800)]
    errors = abs(sample[:, :1]*normals[:, 0] + sample[:, 1:]*normals[:, 1] - offsets)
    best = (errors < .002).sum(0).argmax()
    pts = sample[errors[:, best] < .002]
    if len(pts) < 30:
        return prior
    direction = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
    angle = np.arctan2(direction[1], direction[0])
    return float(prior + (angle-prior+np.pi/4) % (np.pi/2) - np.pi/4)


def localize_se2(cloud, table_z=TABLE_Z):
    """Deskew the closed lid about the observed lower wall direction."""
    valid = cloud[np.isfinite(cloud).all(1)]
    walls = valid[(valid[:, 2] > table_z+.025) & (valid[:, 2] < table_z+.12)]
    yaw = _dominant_axis(walls[:, :2], 0.)
    if len(walls) < 60 and len(valid) >= 300:
        # A top-only crop can still constrain yaw via the lid silhouette.
        xy = valid[valid[:, 2] > table_z+.15, :2]
        if len(xy) >= 300:
            from scipy.spatial import ConvexHull, QhullError
            try:
                hull = xy[ConvexHull(xy).vertices]
            except QhullError as exc:
                raise LocalizationError("Degenerate lid silhouette") from exc
            angles = np.arctan2(*np.diff(hull, axis=0).T[::-1])
            angles = (angles+np.pi/4) % (np.pi/2) - np.pi/4
            yaw = min(angles, key=lambda a: np.ptp(hull @ _basis(a)[:2, :2], axis=0).prod())
    if abs(yaw) < np.deg2rad(.05):
        yaw = 0.
    rot = _basis(yaw)
    model, center = localize(cloud @ rot if yaw else cloud, table_z)
    center = rot[:2, :2] @ center
    # The compact lid silhouette can miss a whole row while the lower walls
    # still constrain its center, including for an axis-aligned placement.
    if yaw or model[0] < .25:
        fit = _fit_walls(walls[:, :2], np.array(model[:2])/2, center, yaw)
        if fit is not None and np.linalg.norm(fit[0]-center) < .008 and abs(fit[1]-yaw)<.02:
            center, yaw, _ = fit
    return model, center, float(yaw)


def _fit_walls(xy, half, center, yaw):
    """Seed from orthogonal line consensus, then run truncated Huber IRLS."""
    if len(xy) < 100:
        return None
    xy = xy[::max(1, len(xy)//12000)]
    theta = _dominant_axis(xy, yaw)
    rot = _basis(theta)[:2, :2]
    local = (xy-center) @ rot
    shift = []
    for axis in (0, 1):
        col = local[:, axis]
        votes = col - np.sign(col)*half[axis]
        counts, edges = np.histogram(votes, bins=100, range=(-.15, .15))
        peak = edges[np.argmax(counts)] + .0015
        support = abs(votes - peak) < .004
        if support.sum() < 30:
            return None
        shift.append(np.median(votes[support]))
    position = center + rot @ shift
    for _ in range(8):
        rot = _basis(theta)[:2, :2]
        uv = (xy-position) @ rot
        d = abs(uv) - half
        # The nearest segment terminates at the corner when both coordinates
        # exceed their bounds. Use only its interior for the linearized fit.
        axis = np.argmax(d, axis=1)
        rows = np.arange(len(uv))
        residual = uv[rows, axis] - np.sign(uv[rows, axis])*half[axis]
        span = uv[rows, 1-axis]
        mask = (abs(residual) < .015) & (abs(span) < half[1-axis]-.008)
        if mask.sum() < 80:
            return None
        r = residual[mask]
        j = axis[mask]
        jac = np.column_stack((-rot.T[j], (1-2*j)*span[mask]))
        w = np.sqrt(.001 / np.maximum(abs(r), .001))
        delta = np.linalg.lstsq(jac*w[:, None], -r*w, rcond=None)[0]
        position += delta[:2]
        theta += delta[2]
        if np.linalg.norm(delta) < 1e-7:
            break
    median = float(np.median(abs(r)))
    for i in (0, 1):
        # A patch at a corner or a handful of silhouette pixels is insufficient.
        along = span[mask][(j == i) & (abs(r) < .004)]
        min_span = min(.065, .28 * (2 * half[1-i]))
        if len(along) < 40 or np.ptp(np.percentile(along, [5, 95])) < min_span:
            return None
    return position, theta, median


def _fit_complete_wall(xy, half, center, yaw, camera):
    """Use both silhouette ends of a fully visible exterior wall."""
    if len(xy) < 160:
        return None
    theta = _dominant_axis(xy, yaw)
    rot = _basis(theta)[:2, :2]
    camera_local = (camera[:2] - center) @ rot
    axis = int(np.argmax(abs(camera_local) - half))
    if abs(camera_local[axis]) < half[axis] + .020:
        return None
    uv = (xy - center) @ rot
    offsets = uv[:, axis] - np.sign(camera_local[axis]) * half[axis]
    counts, edges = np.histogram(offsets, bins=100, range=(-.15, .15))
    peak = edges[counts.argmax()] + .0015
    near = abs(offsets - peak) < .004
    if near.sum() < 160:
        return None
    normal = float(np.median(offsets[near]))
    error = abs(offsets - normal)
    inlier = error < .002
    along = uv[inlier, 1-axis]
    if len(along) < 160:
        return None
    low, high = np.percentile(along, [.5, 99.5])
    if abs(high - low - 2 * half[1-axis]) >= .006:
        return None
    coverage, _ = np.histogram(along, bins=np.linspace(low, high, 9))
    if coverage.min() < max(8, .015 * len(along)):
        return None
    shift = np.empty(2)
    shift[axis] = normal
    shift[1-axis] = (low + high) / 2
    return center + rot @ shift, theta, float(np.median(error[near]))


def _fit_open_outer_pair(head, half, depth, hinge_z, center, yaw, *, front_only=False):
    """Recover heading and hinge origins from two visible outward lid faces."""
    head = head[np.isfinite(head).all(1)]
    local = (head - [*center, hinge_z]) @ _basis(yaw)
    fits = []
    for sign in ((-1.,) if front_only else (-1., 1.)):
        radial = sign * local[:, 1] - half[1]
        face = local[(radial > .012) & (radial < depth+.04)
                     & (abs(local[:, 0]) < half[0]+.075)
                     & (local[:, 2] > .012) & (local[:, 2] < .85*depth)]
        if len(face) < 200:
            return None
        matrix = np.column_stack((face[:, :2], np.ones(len(face))))
        keep = np.ones(len(face), dtype=bool)
        for _ in range(3):
            slope_x, slope_y, intercept = np.linalg.lstsq(matrix[keep], face[keep, 2], rcond=None)[0]
            residuals = abs(matrix @ [slope_x, slope_y, intercept] - face[:, 2])
            keep = residuals < .0025
            if keep.sum() < max(160, .72 * len(face)):
                return None
        slope = np.hypot(slope_x, slope_y)
        if not .34 < sign * slope_y < 1.1:
            return None
        heading = np.arctan2(-sign*slope_x, sign*slope_y)
        normal = -intercept / (sign*slope) - sign*(half[1]+.0018)
        face = face[keep, :2]
        basis = _basis(heading)[:2, :2]
        if np.ptp(face @ basis[:, 1]) < .20*depth:
            return None
        fits.append((heading, normal, face, float(np.median(residuals[keep]))))
    if front_only:
        # Only the front lid has opened. Its visible underside intersects
        # the hinge at the calibrated height. Require both side edges and
        # distributed support to disambiguate translation along the hinge.
        heading, normal, face, error = fits[0]
        along = face @ _basis(heading)[:2, 0]
        low, high = np.percentile(along, [.2, 99.8])
        if (abs(high-low-2*half[0]) > .006 or error > .001 or abs(normal) > .035
                or np.histogram(along, bins=np.linspace(low, high, 11))[0].min() < 15):
            return None
        position = center + _basis(yaw+heading)[:2, :2] @ [(low+high)/2, normal]
        return position, yaw+heading, error
    if abs(fits[0][0] - fits[1][0]) > np.deg2rad(1.) or abs(fits[0][1] - fits[1][1]) > .006:
        return None
    heading = (fits[0][0] + fits[1][0]) / 2
    tangent = _basis(heading)[:2, 0]
    ends = [np.percentile(face @ tangent, [.5, 99.5]) for _, _, face, _ in fits]
    full = [np.mean(end) for end in ends if abs(np.ptp(end)-2*half[0]) < .009]
    if not full or np.ptp(full) > .004:
        return None
    position = center + _basis(yaw+heading)[:2, :2] @ [np.mean(full), (fits[0][1]+fits[1][1])/2]
    return position, yaw+heading, max(fits[0][3], fits[1][3])


class VisualCarton:
    def __init__(self, clouds, rebound, *, table_z=None, initial=None,
                 camera_origins=None, guard_partial_wrist_calibration=False):
        self.camera_origins = camera_origins
        self.clouds = clouds
        self.rebound = rebound
        if initial is None:
            initial = clouds()
        self.table_z = TABLE_Z if table_z is None else table_z
        model, center, self.yaw = localize_se2(initial["head"], self.table_z)
        length, width, height, self.outer_depth, self.inner_depth = model
        self.dimensions = (length, width, height)
        self.center = center.tolist()
        self._place_hinges()

        comparison = initial
        if camera_origins:
            comparison = _top_face_reference(initial, self, camera_origins)
        self.consistency = camera_consistency_report(comparison, self)
        if guard_partial_wrist_calibration and any(
                view["flagged"] for view in self.consistency.values()):
            # With one wrist out of calibration, a single visible plane is
            # insufficient to confirm the other's extrinsics. Keep the head
            # as the reference until both planes give agreement.
            for view in self.consistency.values():
                if not view["flagged"] and len(view["planes"]) < 2:
                    view.update(flagged=True, reason="partial_calibration_check")

    def panel_axes(self, flap):
        return panel_axes(flap, self.yaw)

    def _place_hinges(self):
        length, width, height = self.dimensions
        rim = np.array([*self.center, self.table_z+height])
        self.hinges = {}
        for i, flap in enumerate(FLAPS):
            inward, _ = self.panel_axes(flap)
            self.hinges[flap] = (rim - inward*(width/2+.0018) + [0., 0., .0075]
                                 if i < 2 else rim - inward*length/2)

    def refresh_pose(self):
        clouds = self._views()
        walls = []
        head_wall = None
        half = np.array(self.dimensions[:2]) / 2
        for name, cloud in clouds.items():
            valid = np.isfinite(cloud).all(1) & (cloud[:, 2] >= self.table_z+.025)
            valid &= cloud[:, 2] <= self.table_z+self.dimensions[2]-.030
            pts = cloud[valid, :2]
            if name == "head":
                head_wall = pts
            if self.camera_origins and name in self.camera_origins:
                # The inside faces exposed by open flaps are inset by one
                # board thickness. A camera inside that wall's half-space
                # sees its inner surface. Normalize to the exterior datum.
                basis = _basis(self.yaw)[:2, :2]
                uv = (pts-self.center) @ basis
                eye = (self.camera_origins[name][:2]-self.center) @ basis
                j = np.argmin(abs(abs(uv)-half), 1)
                sign = np.sign(uv[np.arange(len(pts)), j])
                inside = sign*eye[j] < half[j]-.006
                pts = pts + basis.T[j]*(.006*inside*sign)[:, None]
            walls.append(pts)
        xy = np.concatenate(walls) if walls else np.empty((0, 2))
        center = np.asarray(self.center)
        fit = _fit_walls(xy, half, center, self.yaw)
        source = "walls"
        low_carton = self.dimensions[2] < .25
        if low_carton and fit is not None and (
            np.linalg.norm(fit[0] - center) >= .075 or fit[2] >= .002
        ):
            # A depressed leaf can enter the lower wall band. Require
            # stronger agreement before treating it as a short wall.
            fit = None
        if (fit is None and low_carton and head_wall is not None
                and self.camera_origins and "head" in self.camera_origins):
            # Two wrists can hide both short walls while the head still sees
            # the front wall from end to end.
            fit = _fit_complete_wall(head_wall, half, center, self.yaw, self.camera_origins["head"])
            source = "head_wall"
        if fit is None and low_carton and "head" in clouds:
            fit = _fit_open_outer_pair(clouds["head"], half, self.outer_depth,
                                       self.table_z+self.dimensions[2]+.0075, center, self.yaw)
            source = "outer_flaps"
            if fit is None and len(xy) >= 100:
                fit = _fit_open_outer_pair(clouds["head"], half, self.outer_depth,
                                           self.table_z+self.dimensions[2]+.0075,
                                           center, self.yaw, front_only=True)
                if fit is not None:
                    # A single plane alone is ambiguous. Require independent
                    # returns at a wall below the hinge to confirm the pose.
                    uv = (xy-fit[0]) @ _basis(fit[1])[:2, :2]
                    residual = abs(np.max(abs(uv)-half, axis=1))
                    if np.count_nonzero(residual < .002) < max(80, .35*len(xy)):
                        fit = None
                source = "front_flap"
        accepted, distance, turn, residual = False, 0., 0., None
        if fit is not None:
            position, theta, median = fit
            distance = float(np.linalg.norm(position-center))
            turn = float(np.degrees(theta-self.yaw))
            residual = 1000*median
            max_step = .075 if low_carton else .15
            if distance < max_step and abs(turn) < 25 and median < .004:
                self.center, self.yaw = position.tolist(), float(theta)
                self._place_hinges()
                accepted = True
        observation = dict(updated=accepted, center_xy_m=list(self.center),
                           yaw_deg=float(np.degrees(self.yaw)), delta_xy_mm=1000*distance,
                           delta_yaw_deg=turn, wall_points=len(xy), median_residual_mm=residual)
        if low_carton:
            observation["pose_source"] = source if accepted else None
        return observation

    def _views(self):
        return {k: c for k, c in self.clouds().items()
                if not self.consistency.get(k, {}).get("flagged", False)}

    def panel_dimensions(self, flap):
        if flap in FLAPS[:2]:
            return self.dimensions[0]/2, self.outer_depth
        return self.dimensions[1]/2, self.inner_depth

    def hinge_position(self, flap):
        return self.hinges[flap].copy()

    def angle(self, flap):
        return estimate_angle(self._views(), self.hinges[flap], flap, *self.panel_dimensions(flap), yaw=self.yaw)

    def inner_edge_angle(self, flap):
        """Use the exposed ends of an inner leaf when the tool hides its center."""
        return estimate_angle(self._views(), self.hinges[flap], flap, *self.panel_dimensions(flap),
                              yaw=self.yaw, wide_inner=True)

    def shallow_inner_angle(self, flap):
        """Fit the top face of a shallow lifted or depressed inner panel."""
        hinge = self.hinges[flap]
        half_span, depth = self.panel_dimensions(flap)
        sign = 1 if flap == FLAPS[2] else -1
        estimates = {}
        candidates = np.deg2rad(np.arange(-28., 34.))
        slopes = np.tan(candidates)
        # For a 6 mm panel rotating about its underside, the top plane
        # intersects radial=0 at thickness / cos(angle).
        intercepts = .006 / np.cos(candidates)
        for name, cloud in self._views().items():
            x, y, z = ((cloud - hinge) @ _basis(self.yaw)).T
            radial = sign * x
            keep = ((radial > .18 * depth) & (radial < .90 * depth)
                    & (abs(y) < .75 * half_span) & (z > -.055) & (z < .055))
            radial, y, z = radial[keep], y[keep], z[keep]
            if len(z) < 40:
                continue
            # Try planes with the calibrated 6 mm thickness and refine the best
            # consensus with a free intercept to absorb small depth bias.
            residual = abs(z[:, None] - radial[:, None] * slopes - intercepts)
            support = residual < .0025
            mask = support[:, np.argmax(support.sum(axis=0))]
            if (mask.sum() < max(36, .55 * len(z)) or np.ptp(radial[mask]) < .38 * depth
                    or np.ptp(y[mask]) < .25 * half_span):
                continue
            slope, intercept = np.polyfit(radial[mask], z[mask], 1)
            angle = np.arctan(slope)
            if (-28. <= np.rad2deg(angle) <= 33.
                    and abs(intercept - .006 / np.cos(angle)) <= .003):
                estimates[name] = float(np.rad2deg(angle))
        kept = _consistent(estimates, 4.)
        return float(np.median(list(kept.values()))) if kept else None


def _top_face_reference(clouds, carton, origins):
    """Express underside observations in the head's top-face datum for calibration only.

    A low wrist can see the *underside* of the closed lid through the
    side gap. Determine the visible side from the camera origin and head
    plane, independently of measured wrist residuals. Keep raw points for
    all motion observations and leave the consistency limits untouched.
    """
    length, width, height = carton.dimensions
    center = np.array([*carton.center, carton.table_z+height])
    result = dict(clouds)
    x, y, z = ((clouds["head"] - center) @ _basis(carton.yaw)).T
    for sign in (-1, 1):
        patch = ((abs(x) < .4*length) & (sign*y > .1*width) & (sign*y < .4*width)
                 & (z > .01) & (z < .09))
        if patch.sum() < 100:
            continue
        k, b = np.polyfit(y[patch], z[patch], 1)
        residual = abs(z - k*y - b)
        good = patch & (residual < .003)
        if good.sum() < .6*patch.sum():
            continue
        k, b = np.polyfit(y[good], z[good], 1)
        for name, origin in origins.items():
            if name == "head":
                continue
            _, oy, oz = (origin - center) @ _basis(carton.yaw)
            thickness_z = .006*np.hypot(1., k)
            if oz < k*oy + b - thickness_z:
                if result[name] is clouds[name]:
                    result[name] = clouds[name].copy()
                side = sign*((clouds[name]-center) @ _basis(carton.yaw)[:, 1]) > 0
                result[name][side, 2] += thickness_z
    return result


def camera_consistency_report(clouds, visual_carton):
    """Compare closed outer lid planes before motion, using only observed points.

    A coherent error on both wrists can pass the per-flap vote. Fit each
    visible leaf independently and compare height and normal to the head
    over the *same* patch. Missing support is not evidence of slip.
    """
    length, width, height = visual_carton.dimensions
    center = np.array([*visual_carton.center, getattr(visual_carton, "table_z", TABLE_Z)+height])
    report = {name: dict(flagged=False, planes={}) for name in clouds if name != "head"}
    for sign, flap in zip((-1, 1), FLAPS[:2]):
        fits = {}
        for name, cloud in clouds.items():
            x, y, z = ((cloud-center) @ _basis(getattr(visual_carton, "yaw", 0.))).T
            keep = ((abs(x) < .40*length) & (sign*y > .10*width) & (sign*y < .40*width)
                    & (z > -.035) & (z < .090))
            patch = np.column_stack((x[keep], y[keep], z[keep]))
            if len(patch) < 80 or np.any(np.ptp(patch[:, :2], axis=0) < [.14*length, .10*width]):
                continue
            design = np.column_stack((patch[:, :2], np.ones(len(patch))))
            coef = np.linalg.lstsq(design, patch[:, 2], rcond=None)[0]
            # Remove glimpses of the wall or underlying leaf before
            # computing the normal, particularly at grazing incidence.
            support = abs(design @ coef - patch[:, 2]) < .002
            if support.sum() < max(60, .60*len(patch)):
                continue
            patch = patch[support]
            coef = np.linalg.lstsq(design[support], patch[:, 2], rcond=None)[0]
            normal = np.r_[coef[:2], -1.]
            fits[name] = (normal/np.linalg.norm(normal), coef, patch)
        if "head" not in fits:
            continue
        head, ref, _ = fits["head"]
        for name, (normal, coef, patch) in fits.items():
            if name == "head":
                continue
            tilt = float(np.degrees(np.arccos(np.clip(normal @ head, -1., 1.))))
            dz = float(1000*abs(np.r_[np.median(patch[:, :2], axis=0), 1.] @ (coef-ref)))
            report[name]["planes"][flap] = dict(tilt_deg=tilt, height_error_mm=dz)
            report[name]["flagged"] |= tilt > 3. or dz > 5.
    return report


def _consistent(angles, tolerance):
    """Keep head-supported views or require mutual wrist agreement."""
    if "head" in angles:
        return {k: a for k, a in angles.items() if abs(a-angles["head"]) <= tolerance}
    if angles and np.ptp(list(angles.values())) > tolerance:
        return {}
    return angles


def open_surface_angle(radial, along, z, half_span=.200, depth=.150):
    """Fit the open panel face, allowing a small face-to-hinge offset."""
    distance = np.hypot(radial, z)
    scale = depth / .150
    mask = ((radial < -.018*scale) & (np.abs(along) < .775*half_span) & (z > .001)
            & (distance > .045*scale) & (distance < depth + .003))
    points = np.column_stack((radial[mask], z[mask]))
    if len(points) < 40 or np.ptp(along[mask]) < .20*half_span:
        return None
    points = points[::max(1, len(points)//1200)]
    pairs = np.random.default_rng(16).integers(len(points), size=(120, 2))
    directions = points[pairs[:, 1]] - points[pairs[:, 0]]
    lengths = np.linalg.norm(directions, axis=1)
    long = lengths > .035*scale
    directions = directions[long] / lengths[long, None]
    normals = np.column_stack((-directions[:, 1], directions[:, 0]))
    offsets = (points[pairs[long, 0]] * normals).sum(axis=1)
    plausible = np.abs(offsets) < .022
    if not plausible.any():
        return None
    residuals = np.abs(points @ normals[plausible].T - offsets[plausible])
    inliers = residuals < .0015
    support = inliers[:, np.argmax(inliers.sum(axis=0))]
    if support.sum() < max(30, .50*len(points)):
        return None
    face = points[support]
    if np.linalg.norm(np.ptp(face, axis=0)) < .035*scale:
        return None
    _, _, axes = np.linalg.svd(face-face.mean(axis=0), full_matrices=False)
    angle = float(np.degrees(np.arctan2(axes[0, 1], axes[0, 0])) % 180.)
    return angle if 95. < angle < 172. else None


def estimate_angle(clouds, hinge, flap, half_span=None, depth=.150, yaw=0., *, wide_inner=False):
    """Vote for a panel plane constrained to rotate around the known hinge."""
    outer = flap in FLAPS[:2]
    reference_span = .200 if outer else .150
    span_scale = (half_span or reference_span) / reference_span
    scale = depth / .150
    axis = 1 if outer else 0
    direction = 1 if flap in (FLAPS[0], FLAPS[2]) else -1
    estimates = {}
    surfaces = {}
    for name, cloud in clouds.items():
        data = (cloud - hinge) @ _basis(yaw) if yaw else cloud - hinge
        along = data[:, 1-axis]
        radial, z = direction*data[:, axis], data[:, 2]
        if outer:
            face = open_surface_angle(radial, along, z, half_span or reference_span, depth)
            if face is not None:
                surfaces[name] = face
        distance = np.hypot(radial,z)
        use = ((np.abs(along) < (.039 if outer else .105 if wide_inner else .047)*span_scale) & (distance > .052*scale)
               & (distance < depth - .001) & (z > .0005))
        angles = np.rad2deg(np.arctan2(z[use], radial[use]))
        angles = np.clip(angles, 0, 180)
        if len(angles) < 30:
            continue
        hist, _ = np.histogram(angles, bins=np.arange(-.5, 181.5))
        votes = np.convolve(hist, np.ones(9), mode="same")
        peak = int(np.argmax(votes))
        cluster = np.abs(angles - peak) <= 5
        if (cluster.sum() < max(30, .45*len(angles))
                or np.ptp(distance[use][cluster]) < .033*scale
                or np.ptp(along[use][cluster]) < .035*span_scale):
            continue
        estimates[name] = float(np.median(angles[cluster]))
    # Prefer a surface over a ray vote per camera. Anchor both methods
    # even when only one of them sees the head or the opposite wrist.
    preferred = {**estimates, **surfaces}
    kept = _consistent(preferred, 6.)
    if not kept:
        return None
    faces = [a for k, a in surfaces.items() if k in kept]
    if faces:
        return float(np.median(faces))
    estimates = list(kept.values())
    # A wrist camera can see an arm shadow or the opposing panel as a stronger
    # histogram peak. Combine independent views by consensus rather than points.
    estimates = np.asarray(estimates)
    median = float(np.median(estimates))
    agreeing = estimates[np.abs(estimates - median) <= 4.0]
    if len(agreeing) < (2 if len(estimates) > 1 else 1):
        return None
    return float(np.median(agreeing))
