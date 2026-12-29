"""Wrist-camera housing clearance over the carton outer flaps."""
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from .profiles import get_profile


def _housing(side, profile):
    return np.array(list(product(*profile.camera_tool_bounds_m(side))))


HOUSING = {side: _housing(side, get_profile("g2")) for side in "lr"}
MARGIN = .015
LINK_MARGIN = .008


def preflight_margins(profile, side, names, camera_margin, *, stationary=False):
    """Inflate both F1 camera housings even when one arm is stationary."""
    cameras = profile.camera_link_names(side)
    # G2 historically uses LINK_MARGIN on every stationary obstacle.
    camera = (LINK_MARGIN if stationary and not profile.camera_drift_margin_m
              else camera_margin + profile.camera_drift_margin_m)
    return np.array([camera if name in cameras else LINK_MARGIN for name in names])[:, None]


def flap_gap(tip, wrist, hinge, angle, side, inward_sign, flap_axis="y", *, profile=None):
    """Conservative separation from a finite panel in the carton local axes."""
    corners = HOUSING[side] if profile is None else _housing(side, profile)
    housing = wrist.apply(corners) + tip - hinge
    if flap_axis == "y":
        radial = inward_sign * housing[:, 1]
        tangent = housing[:, 0]
        half_width = .201
    else:
        radial = inward_sign * housing[:, 0]
        tangent = housing[:, 1]
        half_width = .151
    if angle is None:
        lo, hi = [-half_width, 0, -.003], [half_width, .153, .153]
        pts = np.column_stack((tangent, radial, housing[:, 2]))
    else:
        a = np.deg2rad(angle)
        pts = np.column_stack((
            tangent, radial * np.cos(a) + housing[:, 2] * np.sin(a),
            -radial * np.sin(a) + housing[:, 2] * np.cos(a),
        ))
        lo, hi = [-half_width, -.002, -.003], [half_width, .152, .003]
    return float(max(np.max(lo-pts.max(axis=0)), np.max(pts.min(axis=0)-hi)))


def swept_gap(start, end, hinge, angle, side, inward_sign, flap_axis="y", *, profile=None):
    p, r = start
    q, s = end
    rv = (s*r.inv()).as_rotvec()
    # Lipschitz bound between sampled poses, including travel of a housing corner.
    corners = HOUSING[side] if profile is None else _housing(side, profile)
    radius = max(.22, np.linalg.norm(corners, axis=1).max())
    travel = np.linalg.norm(q-p) + radius*np.linalg.norm(rv)
    count = max(1, int(np.ceil(travel / .008)))
    fractions = np.linspace(0., 1., count + 1)
    rotations = Rotation.from_rotvec(fractions[:, None] * rv) * r
    housing = np.einsum("nij,kj->nki", rotations.as_matrix(), corners)
    housing += (p + fractions[:, None] * (q - p) - hinge)[:, None, :]
    if flap_axis == "y":
        tangent, radial, height = housing[:, :, 0], inward_sign * housing[:, :, 1], housing[:, :, 2]
        half_width = .201
    else:
        tangent, radial, height = housing[:, :, 1], inward_sign * housing[:, :, 0], housing[:, :, 2]
        half_width = .151
    if angle is None:
        pts = np.stack((tangent, radial, height), axis=-1)
        lo, hi = np.array([-half_width, 0, -.003]), np.array([half_width, .153, .153])
    else:
        a = np.deg2rad(angle)
        pts = np.stack((tangent, radial*np.cos(a)+height*np.sin(a),
                        -radial*np.sin(a)+height*np.cos(a)), axis=-1)
        lo, hi = np.array([-half_width, -.002, -.003]), np.array([half_width, .152, .003])
    gaps = np.maximum(lo - pts.max(axis=1), pts.min(axis=1) - hi).max(axis=1)
    return float(gaps.min() - travel / (2 * count))


def point_to_flap_gap(point, hinge, angle, inward_sign, flap_axis="y"):
    """Signed distance from a point to the finite hinged panel box."""
    local = np.asarray(point, dtype=float) - np.asarray(hinge, dtype=float)
    if flap_axis == "y":
        tangent, radial, normal = local[0], inward_sign * local[1], local[2]
        half_width = .201
    else:
        tangent, radial, normal = local[1], inward_sign * local[0], local[2]
        half_width = .151
    if angle is None:
        # A hidden panel can occupy the entire range from closed to folded out.
        lower = np.array([-half_width, -.155, -.004])
        upper = np.array([half_width, .155, .155])
    else:
        a = np.deg2rad(angle)
        radial, normal = radial * np.cos(a) + normal * np.sin(a), -radial * np.sin(a) + normal * np.cos(a)
        lower = np.array([-half_width, -.002, -.003])
        upper = np.array([half_width, .152, .003])
    point_box = np.array([tangent, radial, normal])
    outside = np.maximum(np.maximum(lower - point_box, point_box - upper), 0.0)
    distance = float(np.linalg.norm(outside))
    if distance:
        return distance
    return -float(np.min(np.minimum(point_box - lower, upper - point_box)))


def flap_panel_box(hinge, angle, inward_sign, flap_axis, half_width=None, depth=None, yaw=0.):
    """Build the audited panel bounds in the visually estimated hinge frame.

    A two-angle interval encloses the panel throughout that interval. An
    unknown angle encloses the full 0?165 degree sweep.
    """
    tangent = np.array([1., 0., 0.]) if flap_axis == "y" else np.array([0., 1., 0.])
    inward = np.array([0., 1., 0.]) if flap_axis == "y" else np.array([1., 0., 0.])
    if yaw:
        tangent, inward = Rotation.from_euler("z", yaw).apply([tangent, inward])
    inward *= inward_sign
    up = np.array([0., 0., 1.])
    if half_width is None:
        half_width = .20000001 if flap_axis == "y" else .15000001
    half_depth = (.150 if depth is None else depth) / 2
    extent = np.array([half_width, half_depth + 1e-8, .00300001])
    if angle is None:
        radius = np.hypot(half_depth + extent[1], .003 + extent[2])
        return (np.asarray(hinge) + up * (radius - extent[2]) / 2,
                np.column_stack((tangent, inward, up)),
                np.array([extent[0], radius, (radius + extent[2]) / 2 + .003]))
    low, high = (angle, angle) if np.isscalar(angle) else sorted(angle)
    middle = np.deg2rad((low + high) / 2)
    radial = np.cos(middle) * inward + np.sin(middle) * up
    normal = -np.sin(middle) * inward + np.cos(middle) * up
    half_travel = np.deg2rad(high - low) / 2
    axes = np.column_stack((tangent, radial, normal))
    radial_normal = np.array(list(product(
        (half_depth - extent[1], half_depth + extent[1]), (.003 - extent[2], .003 + extent[2])
    )))
    cos, sin = np.cos(half_travel), np.sin(half_travel)
    endpoint_a = radial_normal @ np.array([[cos, -sin], [sin, cos]])
    endpoint_b = radial_normal @ np.array([[cos, sin], [-sin, cos]])
    # Each rotating corner stays within this sagitta of its endpoint chord.
    sagitta = np.linalg.norm(radial_normal, axis=1).max() * (1. - cos)
    lower = np.minimum(endpoint_a.min(axis=0), endpoint_b.min(axis=0)) - sagitta
    upper = np.maximum(endpoint_a.max(axis=0), endpoint_b.max(axis=0)) + sagitta
    center = np.asarray(hinge) + axes[:, 1:] @ ((lower + upper) / 2)
    return center, axes, np.array([extent[0], *((upper - lower) / 2)])


def split_panel_interval(panel, max_step_deg=1.):
    """Cover the original angle interval with smaller swept panel bounds."""
    angle = panel["angle"]
    if angle is None or np.isscalar(angle):
        return [panel]
    low, high = sorted(angle)
    count = int(np.ceil((high-low)/max_step_deg))
    if count <= 1:
        return [panel]
    edges = np.linspace(low, high, count+1)
    return [dict(panel, name=f"{panel['name']}.{index}", angle=(a, b))
            for index, (a, b) in enumerate(zip(edges, edges[1:]))]



def oriented_box_gaps(first, second):
    """Maximum signed separation on the 15 unit SAT axes, with broadcasting."""
    center_a, rotation_a, extent_a = first
    center_b, rotation_b, extent_b = second
    axes_a = np.swapaxes(rotation_a, -1, -2)
    axes_b = np.swapaxes(rotation_b, -1, -2)
    shape = np.broadcast_shapes(axes_a.shape, axes_b.shape)
    crosses = np.cross(axes_a[..., :, None, :], axes_b[..., None, :, :])
    crosses = crosses.reshape(*shape[:-2], 9, 3)
    axes = np.concatenate((np.broadcast_to(axes_a, shape),
                           np.broadcast_to(axes_b, shape), crosses), axis=-2)
    lengths = np.linalg.norm(axes, axis=-1)
    delta = center_b - center_a
    projections = np.abs((axes @ delta[..., None])[..., 0])
    bound_a = (np.abs(axes @ rotation_a) @ extent_a[..., None])[..., 0]
    bound_b = (np.abs(axes @ rotation_b) @ extent_b[..., None])[..., 0]
    gaps = np.full_like(lengths, -np.inf)
    np.divide(projections - bound_a - bound_b, lengths, out=gaps, where=lengths > 1e-9)
    return gaps.max(axis=-1)


def oriented_box_gap(first, second) -> float:
    """Signed SAT gap in metres. Negative values indicate overlap."""
    return float(oriented_box_gaps(first, second))


def oriented_box_overlap(first, second):
    """Separating-axis test of two conservative oriented mesh bounds."""
    center_a, rotation_a, extent_a = first
    center_b, rotation_b, extent_b = second
    delta = center_b - center_a
    if np.linalg.norm(delta) > np.linalg.norm(extent_a) + np.linalg.norm(extent_b):
        return False
    axes_a, axes_b = rotation_a.T, rotation_b.T
    crosses = np.cross(axes_a[:, None, :], axes_b[None, :, :]).reshape(-1, 3)
    axes = np.vstack((axes_a, axes_b, crosses))
    axes = axes[np.linalg.norm(axes, axis=1) > 1e-9]
    projections = np.abs(axes @ delta)
    bound = np.abs(axes @ rotation_a) @ extent_a + np.abs(axes @ rotation_b) @ extent_b
    return bool(np.all(projections <= bound))


def world_boxes(transforms, local_bounds):
    """Transform link-local collision bounds into the measured world poses."""
    boxes = {}
    for index, (center, half_extent) in local_bounds.items():
        transform = transforms[index]
        rotation = Rotation.from_quat(transform[3:])
        boxes[index] = (transform[:3] + rotation.apply(center),
                        rotation.as_matrix(), half_extent)
    return boxes
