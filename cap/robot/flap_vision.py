"""Measure an RSC carton pose, dimensions and flap angles from calibrated RGB-D."""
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
    """Measure a closed RSC positioned in the workcell frame."""
    model, center, _ = localize_se2(cloud, table_z)
    return model, center


BOARD_THICKNESS = .006
OUTER_HINGE_RISE = .0075
OUTER_HINGE_INSET = .0018


def _lid_plane(patch):
    """Fit z = k*y + b from spatially distributed returns on one lid face."""
    if len(patch) < 70:
        return None
    # The upper plane can share its projected location with a few returns
    # through the seam or under a grazing lid. Seed from height bins along Y.
    y, z = patch[:, 1:].T
    edges = np.linspace(*np.percentile(y, [2, 98]), 10)
    bins = np.digitize(y, edges)
    strips = [patch[bins == i, 1:] for i in range(1, len(edges))]
    medians = np.array([np.median(strip, axis=0) for strip in strips if len(strip) >= 5])
    if len(medians) < 5:
        return None
    k, b = np.polyfit(*medians.T, 1)
    for _ in range(3):
        inlier = abs(z - (k*y + b)) < .006
        if inlier.sum() < max(60, .54 * len(patch)):
            return None
        k, b = np.polyfit(y[inlier], z[inlier], 1)
    face = patch[inlier]
    if np.ptp(np.percentile(face[:, 0], [5, 95])) < .045:
        return None
    return k, b


def _lid_planes(points, limits):
    span = np.ptp(limits, axis=0)
    center = limits.mean(axis=0)
    interior = abs(points[:, 0] - center[0]) < .42 * span[0]
    fits = []
    for sign in (-1, 1):
        radial = sign * (points[:, 1] - center[1])
        patch = points[interior & (radial > .045 * span[1]) & (radial < .44 * span[1])]
        fit = _lid_plane(patch)
        if fit is None:
            return None
        fits.append(fit)
    return np.array(fits)


def _closed_lid(points):
    """Find which orthogonal assignment gives opposing slopes across the seam."""
    observations = []
    for swap in (False, True):
        # A quarter turn preserves a right-handed length-width frame.
        view = points[:, [1, 0, 2]] * [1, -1, 1] if swap else points
        limits = np.percentile(view[:, :2], [.4, 99.6], axis=0)
        fits = _lid_planes(view, limits)
        if fits is None:
            continue
        slopes = fits[:, 0] * [1, -1]
        if np.all((slopes > .03) & (slopes < .34)) and np.ptp(slopes) < .11:
            seam = (fits[1, 1] - fits[0, 1]) / (fits[0, 0] - fits[1, 0])
            if abs(seam - limits[:, 1].mean()) < .16 * np.ptp(limits[:, 1]):
                observations.append((np.mean(slopes), swap, fits, view, limits))
        elif np.max(abs(slopes)) < .03 and abs(np.ptp(fits[:, 1])) < .008:
            length, width = np.ptp(limits, axis=0)
            if length >= width or (not swap and width - length < .005):
                observations.append((0., swap, fits, view, limits))
    if not observations:
        raise LocalizationError("Expected distributed support on both closed outer lids")
    return max(observations, key=lambda fit: fit[0])[1:]


def _wall_limit(walls, axis, edge, limits):
    """Return an exterior wall coordinate when a broad side supports it."""
    tangent = 1 - axis
    middle = limits[:, tangent].mean()
    width = np.ptp(limits[:, tangent])
    patch = walls[(abs(walls[:, tangent] - middle) < .45 * width)
                  & (abs(walls[:, axis] - edge) < .018)]
    if len(patch) < 45:
        return None
    col = patch[:, axis]
    counts, bins = np.histogram(col, bins=np.arange(edge-.020, edge+.022, .002))
    peak = bins[counts.argmax()] + .001
    face = patch[abs(col - peak) < .004]
    if len(face) < 40 or np.ptp(np.percentile(face[:, tangent], [5, 95])) < .32 * width:
        return None
    if np.ptp(np.percentile(face[:, 2], [5, 95])) < .025:
        return None
    return float(np.median(face[:, axis]))


def _silhouette_yaw(xy):
    from scipy.spatial import ConvexHull, QhullError

    try:
        ring = xy[ConvexHull(xy).vertices]
    except QhullError as exc:
        raise LocalizationError("Degenerate lid silhouette") from exc
    edges = np.roll(ring, -1, axis=0) - ring
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    angles = (angles+np.pi/4) % (np.pi/2) - np.pi/4
    sample = xy[::max(1, len(xy)//3000)]

    def area(angle):
        uv = sample @ _basis(angle)[:2, :2]
        return np.ptp(np.percentile(uv, [.4, 99.6], axis=0), axis=0).prod()

    return min(angles, key=area)


def _basis(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def panel_axes(flap, yaw=0.):
    i = FLAPS.index(flap)
    basis = _basis(yaw)
    return basis[:, int(i < 2)] * (-1 if i % 2 else 1), basis[:, int(i >= 2)]


def _dominant_axis(xy, prior, *, fallback_to_prior=True):
    """Find a long straight wall, folding orthogonal lines onto a common yaw."""
    fallback = prior if fallback_to_prior else None
    if len(xy) < 60:
        return fallback
    rng = np.random.default_rng(42)
    pairs = rng.integers(len(xy), size=(256, 2))
    directions = xy[pairs[:, 1]] - xy[pairs[:, 0]]
    use = np.linalg.norm(directions, axis=1) > .065
    if not use.any():
        return fallback
    directions = directions[use]
    normals = directions[:, ::-1] * [1., -1.]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    offsets = (xy[pairs[use, 0]] * normals).sum(1)
    sample = xy[::max(1, len(xy)//800)]
    errors = abs(sample[:, :1]*normals[:, 0] + sample[:, 1:]*normals[:, 1] - offsets)
    best = (errors < .002).sum(0).argmax()
    pts = sample[errors[:, best] < .002]
    if len(pts) < 30:
        return fallback
    direction = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
    if not fallback_to_prior and (len(pts) < .11 * len(sample)
                                  or np.ptp(np.percentile(pts @ direction, [5, 95])) < .055):
        return None
    angle = np.arctan2(direction[1], direction[0])
    return float(prior + (angle-prior+np.pi/4) % (np.pi/2) - np.pi/4)


def localize_se2(cloud, table_z=TABLE_Z):
    """Measure exterior dimensions, center and heading from a segmented cloud."""
    from scipy.spatial import cKDTree

    cloud = np.asarray(cloud, dtype=float)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(table_z):
        raise LocalizationError("Expected finite table height and an N-by-3 cloud")
    points = cloud[np.isfinite(cloud).all(axis=1) & (cloud[:, 2] > table_z + .018)]
    if len(points) < 300:
        raise LocalizationError("Insufficient carton points above the worktable")
    # Reject isolated depth spikes before choosing the upper band and hull.
    neighbors = cKDTree(points).query_ball_point(points, .014, return_length=True)
    points = points[neighbors >= 7]
    if len(points) < 300:
        raise LocalizationError("Insufficient connected surface support")
    high = np.percentile(points[:, 2], 98)
    top = points[points[:, 2] > max(table_z + .078, high - .052)]
    if len(top) < 220:
        raise LocalizationError("Insufficient closed-lid points")
    lower = points[(points[:, 2] > table_z + .025)
                   & (points[:, 2] < max(table_z + .072, high - .065))]
    yaw = _dominant_axis(lower[:, :2], 0., fallback_to_prior=False)
    if yaw is None:
        yaw = _silhouette_yaw(top[:, :2])
    if abs(yaw) < np.deg2rad(.05):
        yaw = 0.
    origin = np.median(top, axis=0)
    origin[2] = table_z
    basis = _basis(yaw)
    swap, fits, lid, limits = _closed_lid((top-origin) @ basis)
    if swap:
        yaw += np.pi / 2
        basis = _basis(yaw)
    # A lid top extends past its hinge by the projected board thickness.
    # Measure remaining edges on the supported planes, ignoring wall points.
    middle = limits[:, 1].mean()
    side = (lid[:, 1] >= middle).astype(int)
    residual = lid[:, 2] - (fits[side, 0]*lid[:, 1] + fits[side, 1])
    face = lid[abs(residual) < .006]
    limits = np.column_stack((np.percentile(face[:, 0], [.02, 99.98]),
                              np.percentile(face[:, 1], [.25, 99.75])))
    slopes = abs(fits[:, 0])
    inset = OUTER_HINGE_INSET + BOARD_THICKNESS * slopes / np.hypot(1., slopes)
    limits[:, 1] += [inset[0], -inset[1]]
    rim_at_edge = (fits[:, 0]*(limits[:, 1] + [-OUTER_HINGE_INSET, OUTER_HINGE_INSET])
                   + fits[:, 1] - OUTER_HINGE_RISE - BOARD_THICKNESS*np.hypot(1., slopes))
    walls = (points-origin) @ basis
    walls = walls[(walls[:, 2] > .025) & (walls[:, 2] < min(rim_at_edge) - .021)]
    supported = np.zeros_like(limits, dtype=bool)
    for row in (0, 1):
        for axis in (0, 1):
            bound = _wall_limit(walls, axis, limits[row, axis], limits)
            if bound is not None:
                limits[row, axis] = bound
                supported[row, axis] = True
    # When one edge is hidden, the opposing plane can recover it from the
    # observed wall and the shared rim, provided the two planes are sloped.
    hinge_offsets = np.array([-OUTER_HINGE_INSET, OUTER_HINGE_INSET])
    rise = OUTER_HINGE_RISE + BOARD_THICKNESS * np.hypot(1., slopes)
    rim = fits[:, 0] * (limits[:, 1] + hinge_offsets) + fits[:, 1] - rise
    if supported[:, 1].sum() == 1 and np.min(slopes) > .06:
        known = int(supported[1, 1])
        hidden = 1 - known
        inferred = (rim[known] + rise[hidden] - fits[hidden, 1]) / fits[hidden, 0]
        inferred -= hinge_offsets[hidden]
        outward = (inferred - limits[hidden, 1]) * (2 * hidden - 1)
        if 0 < outward < .032:
            if min(rim) >= .25 and outward > BOARD_THICKNESS and np.ptp(slopes) > .035:
                # The silhouette of a tall carton is measured closer to the head camera.
                # Blend it with the shared-rim estimate when uneven lids bias extrapolation.
                inferred = (inferred + limits[hidden, 1]) / 2.
                rim[hidden] = (fits[hidden, 0] * (inferred + hinge_offsets[hidden])
                               + fits[hidden, 1] - rise[hidden])
            else:
                rim[hidden] = rim[known]
            limits[hidden, 1] = inferred
    if abs(rim[0] - rim[1]) > .012:
        raise LocalizationError("Outer-lid planes disagree on the carton rim height")
    length, width = np.ptp(limits, axis=0)
    height = rim.mean()
    # Allow for centimetre-scale measurement uncertainty at the endpoints.
    if not (.150 <= length <= .512 and .130 <= width <= .432 and .090 <= height <= .392):
        raise LocalizationError(f"Implausible carton dimensions {(length, width, height)}")
    if np.max(slopes) < .03 and not supported.any():
        raise LocalizationError("A flat lid needs exterior wall support")
    center = origin[:2] + basis[:2, :2] @ limits.mean(axis=0)
    outer_depth = width / 2
    model = (length, width, height, outer_depth, min(outer_depth, length*.49))
    yaw = (yaw+np.pi/2) % np.pi - np.pi/2
    return tuple(map(float, model)), center, float(yaw)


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
            self.hinges[flap] = (
                rim - inward*(width/2 + OUTER_HINGE_INSET) + [0., 0., OUTER_HINGE_RISE]
                if i < 2 else rim - inward*length/2)

    def refresh_pose(self, *, open_pair=False, max_step_m=None, closed_lid=False):
        """Fit mounted depth to the walls, with an optional known motion budget."""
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
                pts = pts + basis.T[j]*(BOARD_THICKNESS*inside*sign)[:, None]
            walls.append(pts)
        xy = np.concatenate(walls) if walls else np.empty((0, 2))
        center = np.asarray(self.center)
        fit = _fit_walls(xy, half, center, self.yaw)
        source = "walls"
        low_carton = self.dimensions[2] < .25
        max_step = .075 if low_carton else .15
        if max_step_m is not None:
            max_step = min(.15, max_step_m)
        if low_carton and fit is not None and (
            np.linalg.norm(fit[0] - center) >= max_step or fit[2] >= .002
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
        # Tall boxes can lose both wall views under the loaded wrists.
        # Only use the two-face fit when both lids have passed release.
        if fit is None and (low_carton or open_pair) and "head" in clouds:
            fit = _fit_open_outer_pair(clouds["head"], half, self.outer_depth,
                                       self.table_z+self.dimensions[2]+OUTER_HINGE_RISE,
                                       center, self.yaw)
            source = "outer_flaps"
            if fit is None and low_carton and len(xy) >= 100:
                fit = _fit_open_outer_pair(clouds["head"], half, self.outer_depth,
                                           self.table_z+self.dimensions[2]+OUTER_HINGE_RISE,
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
            if distance < max_step and abs(turn) < 25 and median < .004:
                self.center, self.yaw = position.tolist(), float(theta)
                self._place_hinges()
                accepted = True
        if not accepted and closed_lid and not open_pair and "head" in clouds:
            # After straightening, only the front wall may face the cameras.
            # Recover the missing axis from both still-closed lid planes.
            try:
                model, position, theta = localize_se2(clouds["head"], self.table_z)
            except LocalizationError:
                pass
            else:
                distance = float(np.linalg.norm(position-center))
                turn = float(np.degrees(theta-self.yaw))
                residual = None
                if (distance < max_step and abs(turn) < 25.
                        and np.max(np.abs(np.asarray(model[:3])-self.dimensions)) < .012):
                    self.center, self.yaw = position.tolist(), float(theta)
                    self._place_hinges()
                    accepted, source = True, "closed_lid"
        observation = dict(updated=accepted, center_xy_m=list(self.center),
                           yaw_deg=float(np.degrees(self.yaw)), delta_xy_mm=1000*distance,
                           delta_yaw_deg=turn, wall_points=len(xy), median_residual_mm=residual)
        if low_carton or open_pair or closed_lid:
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

    def probe_angle(self, flap, *, angle_range=(23., 94.)):
        """Fit a lifted face when the narrow angle vote loses its view."""
        inward, tangent = self.panel_axes(flap)
        half_span, depth = self.panel_dimensions(flap)
        estimates = {}
        for name, cloud in self._views().items():
            relative = cloud - self.hinges[flap]
            angle = _probe_face(relative @ inward, relative @ tangent, relative[:, 2],
                                half_span, depth, angle_range=angle_range)
            if angle is not None:
                estimates[name] = angle
        return _combine_angle_views({}, estimates)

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
        intercepts = BOARD_THICKNESS / np.cos(candidates)
        for name, cloud in self._views().items():
            x, y, z = ((cloud - hinge) @ _basis(self.yaw)).T
            radial = sign * x
            keep = ((radial > .18 * depth) & (radial < .90 * depth)
                    & (abs(y) < .75 * half_span) & (z > -.055) & (z < .055))
            radial, y, z = radial[keep], y[keep], z[keep]
            if len(z) < 30:
                continue
            # Try planes with the calibrated 6 mm thickness and refine the best
            # consensus with a free intercept to absorb small depth bias.
            residual = abs(z[:, None] - radial[:, None] * slopes - intercepts)
            for tolerance, minimum in ((.0025, 36), (.004, 28)):
                support = residual < tolerance
                mask = support[:, np.argmax(support.sum(axis=0))]
                if (mask.sum() < max(minimum, .55 * len(z)) or np.ptp(radial[mask]) < .38 * depth
                        or np.ptp(y[mask]) < .25 * half_span):
                    continue
                slope, intercept = np.polyfit(radial[mask], z[mask], 1)
                angle = np.arctan(slope)
                if (-28. <= np.rad2deg(angle) <= 33.
                        and abs(intercept - BOARD_THICKNESS / np.cos(angle)) <= .003):
                    estimates[name] = float(np.rad2deg(angle))
                    break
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
            if name == "head" or name not in clouds:
                continue
            _, oy, oz = (origin - center) @ _basis(carton.yaw)
            thickness_z = BOARD_THICKNESS*np.hypot(1., k)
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
            span = [.14*length, .10*width]
            if len(patch) < 55 or np.any(np.ptp(patch[:, :2], axis=0) < span):
                continue
            design = np.column_stack((patch[:, :2], np.ones(len(patch))))
            coef = np.linalg.lstsq(design, patch[:, 2], rcond=None)[0]
            # Remove glimpses of the wall or underlying leaf before
            # computing the normal, particularly at grazing incidence.
            residual = patch[:, 2] - design @ coef
            for tolerance, minimum in ((.002, 60), (.004, 45)):
                # Centre the noisy pass on the dominant surface residual so
                # a minority of wall returns cannot inflate the fitted tilt.
                bias = np.median(residual) if tolerance > .002 else 0.
                support = abs(residual - bias) < tolerance
                face = patch[support]
                if len(face) < max(minimum, .60*len(patch)):
                    continue
                if np.any(np.ptp(face[:, :2], axis=0) < span):
                    continue
                coef = np.linalg.lstsq(design[support], face[:, 2], rcond=None)[0]
                normal = np.r_[coef[:2], -1.]
                fits[name] = (normal/np.linalg.norm(normal), coef, face)
                break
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
    angle, _ = _open_surface_fit(radial, along, z, half_span, depth)
    return angle


def _open_surface_fit(radial, along, z, half_span, depth):
    distance = np.hypot(radial, z)
    scale = depth / .150
    mask = ((radial < -.018*scale) & (np.abs(along) < .775*half_span) & (z > .001)
            & (distance > .045*scale) & (distance < depth + .003))
    points = np.column_stack((radial[mask], z[mask]))
    if len(points) < 28 or np.ptp(along[mask]) < .20*half_span:
        return None, False
    step = max(1, len(points)//1200)
    span = along[mask][::step]
    points = points[::step]
    pairs = np.random.default_rng(16).integers(len(points), size=(120, 2))
    directions = points[pairs[:, 1]] - points[pairs[:, 0]]
    lengths = np.linalg.norm(directions, axis=1)
    long = lengths > .035*scale
    directions = directions[long] / lengths[long, None]
    normals = np.column_stack((-directions[:, 1], directions[:, 0]))
    offsets = (points[pairs[long, 0]] * normals).sum(axis=1)
    headings = np.degrees(np.arctan2(directions[:, 1], directions[:, 0])) % 180.
    plausible = abs(offsets) < .022
    for tight in (True, False):
        candidates = plausible if tight else plausible & (headings > 93.) & (headings < 174.)
        if not candidates.any() or (tight and len(span) < 40):
            continue
        tolerance, minimum = (.0015, 30) if tight else (.0038, 24)
        residuals = np.abs(points @ normals[candidates].T - offsets[candidates])
        inliers = residuals < tolerance
        support = inliers[:, np.argmax(inliers.sum(axis=0))]
        face = points[support]
        if len(face) < max(minimum, .50*len(points)):
            continue
        if np.linalg.norm(np.ptp(face, axis=0)) < .035*scale:
            continue
        center = face.mean(axis=0)
        _, _, axes = np.linalg.svd(face-center, full_matrices=False)
        if not tight:
            axial = (face-center) @ axes[0]
            lo, hi = np.percentile(axial, (5, 95))
            if (hi-lo < .032*scale or np.ptp(span[support]) < .20*half_span
                    or abs(center @ axes[1]) > .014):
                continue
        angle = float(np.degrees(np.arctan2(axes[0, 1], axes[0, 0])) % 180.)
        if 95. < angle < 172.:
            return angle, tight
    return None, False


def _exposed_inner_face(radial, along, z, half_span, depth):
    """Fit a hinge-aligned face supported by an exposed portion of an inner flap."""
    radius = np.hypot(radial, z)
    # Leave out the front and back corners, the rim, and returns through
    # the seam. The remaining patch can lie entirely on one side of the hand.
    use = ((abs(along) < .80 * half_span) & (z > .012)
           & (radius > .22 * depth) & (radius < depth + .004))
    points = np.column_stack((radial[use], z[use], along[use]))
    if len(points) < 35:
        return None
    points = points[::max(1, len(points) // 1100)]
    section = points[:, :2]
    pairs = np.random.default_rng(45).integers(len(points), size=(160, 2))
    delta = section[pairs[:, 1]] - section[pairs[:, 0]]
    headings = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 180.
    usable = ((np.linalg.norm(delta, axis=1) > .30 * depth)
              & (headings >= 23.) & (headings <= 176.))
    angles = np.deg2rad(headings[usable])
    normals = np.column_stack((-np.sin(angles), np.cos(angles)))
    offsets = np.einsum("ij,ij->i", section[pairs[usable, 0]], normals)
    # Either board face can be visible. Allow for the board thickness and
    # small errors in the measured hinge while rejecting unrelated planes.
    near_hinge = (offsets >= -.008) & (offsets <= BOARD_THICKNESS + .007)
    if not near_hinge.any():
        return None
    support = abs(section @ normals[near_hinge].T - offsets[near_hinge]) < .003
    for index in np.argsort(support.sum(axis=0))[-8:][::-1]:
        face = points[support[:, index]]
        if len(face) < max(35, .35 * len(points)):
            break
        center = face.mean(axis=0)
        _, _, axes = np.linalg.svd(face - center, full_matrices=False)
        normal = axes[-1]
        angle = float(np.degrees(np.arctan2(-normal[0], normal[1])) % 180.)
        if abs(normal[2]) > .10 or not 23. <= angle <= 176.:
            continue
        theta = np.deg2rad(angle)
        offset = center[:2] @ [-np.sin(theta), np.cos(theta)]
        if not -.008 < offset < BOARD_THICKNESS + .007:
            continue
        axial = face[:, :2] @ [np.cos(theta), np.sin(theta)]
        low, high = np.percentile(axial, [5, 95])
        left, right = np.percentile(face[:, 2], [5, 95])
        if high - low < .34 * depth or right - left < .30 * half_span:
            continue
        # Support in both panel directions rejects narrow fingers and
        # silhouette edges even when their slope agrees with the hinge.
        coverage, _, _ = np.histogram2d(
            axial, face[:, 2], bins=(np.linspace(low, high, 5), np.linspace(left, right, 4)))
        if (coverage >= 2).sum() >= 8:
            return angle
    return None


def _probe_face(radial, along, z, half_span, depth, *, angle_range=(23., 94.)):
    """Find a two-dimensional patch of either board face near the observed hinge."""
    radius = np.hypot(radial, z)
    keep = ((abs(along) < .98*half_span) & (z > .012)
            & (radius > .22*depth) & (radius < depth+.008))
    if keep.sum() < 40:
        return None
    section = np.column_stack((radial[keep], z[keep]))
    along = along[keep]
    stride = max(1, len(section)//1500)
    sample = section[::stride]
    lower, upper = angle_range
    angles = np.deg2rad(np.arange(lower - 1., upper, 2.))
    normals = np.column_stack((-np.sin(angles), np.cos(angles)))
    offsets = np.arange(-.010, BOARD_THICKNESS+.008, .002)
    residual = sample @ normals.T
    votes = (abs(residual[..., None]-offsets) < .0028).sum(axis=0)
    for index in np.argsort(votes, axis=None)[-20:][::-1]:
        i, j = np.unravel_index(index, votes.shape)
        face = abs(section @ normals[i]-offsets[j]) < .0028
        if face.sum() < 40:
            break
        points = section[face]
        center = points.mean(axis=0)
        _, _, axes = np.linalg.svd(points-center, full_matrices=False)
        angle = np.degrees(np.arctan2(axes[0, 1], axes[0, 0])) % 180.
        theta = np.deg2rad(angle)
        offset = center @ [-np.sin(theta), np.cos(theta)]
        if not (lower <= angle <= upper and -.009 <= offset <= BOARD_THICKNESS+.007):
            continue
        axial = points @ [np.cos(theta), np.sin(theta)]
        low, high = np.percentile(axial, (5, 95))
        left, right = np.percentile(along[face], (5, 95))
        span = right-left
        # A wrist can hide the center while leaving a long strip beside it.
        # Require area as well as extent in each direction to reject edges.
        if (high-low < .32*depth or span < max(.012, .10*half_span)
                or span*(high-low) < .064*half_span*depth):
            continue
        coverage, _, _ = np.histogram2d(
            axial, along[face], bins=(np.linspace(low, high, 5), np.linspace(left, right, 4)))
        if (coverage >= 3).sum() >= 8:
            return float(angle)
    return None


def estimate_angle(clouds, hinge, flap, half_span=None, depth=.150, yaw=0., *, wide_inner=False):
    """Vote for a panel plane constrained to rotate around the known hinge."""
    outer = flap in FLAPS[:2]
    reference_span = .200 if outer else .150
    half_span = half_span or reference_span
    span_scale = half_span / reference_span
    scale = depth / .150
    axis = 1 if outer else 0
    direction = 1 if flap in (FLAPS[0], FLAPS[2]) else -1
    estimates = {}
    surfaces = {}
    sparse = {}
    noisy_surfaces = {}
    inner_views = {}
    for name, cloud in clouds.items():
        data = (cloud - hinge) @ _basis(yaw) if yaw else cloud - hinge
        along = data[:, 1-axis]
        radial, z = direction*data[:, axis], data[:, 2]
        if outer:
            face, tight = _open_surface_fit(radial, along, z, half_span, depth)
            if face is not None:
                (surfaces if tight else noisy_surfaces)[name] = face
        elif not wide_inner:
            inner_views[name] = (radial, along, z)
        distance = np.hypot(radial,z)
        use = ((np.abs(along) < (.039 if outer else .105 if wide_inner else .047)*span_scale) & (distance > .052*scale)
               & (distance < depth - .001) & (z > .0005))
        angles = np.rad2deg(np.arctan2(z[use], radial[use]))
        angles = np.clip(angles, 0, 180)
        if len(angles) < 22:
            continue
        hist, _ = np.histogram(angles, bins=np.arange(-.5, 181.5))
        votes = np.convolve(hist, np.ones(9), mode="same")
        peak = int(np.argmax(votes))
        cluster = np.abs(angles - peak) <= 5
        hits = cluster.sum()
        if hits < max(22, .45*len(angles)):
            continue
        radius, width = distance[use][cluster], along[use][cluster]
        if np.ptp(radius) < .033*scale or np.ptp(width) < .035*span_scale:
            continue
        if hits < 30 and (hits < .70*len(angles) or np.ptp(radius) < .044*scale
                          or np.ptp(width) < .045*span_scale):
            continue
        (estimates if hits >= 30 else sparse)[name] = float(np.median(angles[cluster]))
    angle = _combine_angle_views(estimates, surfaces)
    if angle is not None:
        return angle
    angle = _combine_angle_views({**sparse, **estimates}, {**noisy_surfaces, **surfaces})
    # Keep an explicit disagreement between existing camera estimates.
    # The exposed-face fit fills in missing observations.
    if angle is not None or estimates or sparse:
        return angle
    exposed = {name: face for name, view in inner_views.items()
               if (face := _exposed_inner_face(*view, half_span, depth)) is not None}
    return _combine_angle_views({}, exposed)


def _combine_angle_views(estimates, surfaces):
    # Prefer a surface over a ray vote per camera. Anchor both methods
    # even when only one of them sees the head or the opposite wrist.
    preferred = {**estimates, **surfaces}
    kept = _consistent(preferred, 6.)
    if not kept:
        return None
    faces = [a for k, a in surfaces.items() if k in kept]
    if faces:
        return float(np.median(faces))
    # A wrist camera can see an arm shadow or the opposing panel as a stronger
    # histogram peak. Combine independent views by consensus rather than points.
    estimates = np.asarray(list(kept.values()))
    median = float(np.median(estimates))
    agreeing = estimates[np.abs(estimates - median) <= 4.0]
    if len(agreeing) < (2 if len(estimates) > 1 else 1):
        return None
    return float(np.median(agreeing))
