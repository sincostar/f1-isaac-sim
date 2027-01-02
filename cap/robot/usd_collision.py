"""Conservative link-local OBBs for the composed USD collision geometry."""
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


# These rounded shells have large empty corners in a single box. Bound
# separate slices of each authored convex hull along its longest mesh axis.
SLICED_COLLIDERS = frozenset(("body_link_4", "body_link_5", "Head_link",
                              "body_link5", "head_link3",
                              *(f"arm_{s}_link{i}" for s in "lr" for i in (2, 3, 5)),
                              *(f"AR10_10_08{s}_W4C1C15_link{i}" for s in "LR" for i in (4, 5))))


def _clip_slices(vertices, dim, divisions):
    hull = ConvexHull(vertices)
    edges = hull.simplices[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = vertices[edges].transpose(1, 0, 2)
    vertices = vertices[hull.vertices]
    values = vertices[:, dim]
    planes = np.linspace(values.min(), values.max(), divisions + 1)
    for lo, hi in zip(planes, planes[1:]):
        points = [vertices[(lo <= values) & (values <= hi)]]
        for plane in (lo, hi):
            crosses = (a[:, dim] - plane) * (b[:, dim] - plane) < 0
            start, delta = a[crosses], b[crosses] - a[crosses]
            points.append(start + ((plane - start[:, dim]) / delta[:, dim])[:, None] * delta)
        yield np.concatenate(points)


def _hull_slices(vertices):
    dim = np.argmax(np.ptp(vertices, axis=0))
    rotations = Rotation.from_rotvec(np.deg2rad(np.arange(0, 90, 15))[:, None] * np.eye(3)[dim])
    axes = rotations.as_matrix()
    for points in _clip_slices(vertices, dim, 8):
        # The vertices and edge intersections enclose the whole clipped hull.
        projected = points @ axes
        low, high = projected.min(axis=1), projected.max(axis=1)
        best = np.argmin(np.prod(high - low, axis=1))
        yield axes[best] @ ((high[best] + low[best]) / 2), axes[best], (high[best] - low[best]) / 2


def _shoulder_boxes(points):
    # G2 link2 turns past the chest on the rounded side of its casting.
    # Slice the XY profile along both axes to retain its curved outline.
    for row in _clip_slices(points, 0, 6):
        for section in _clip_slices(row, 1, 8):
            low, high = section.min(axis=0), section.max(axis=0)
            yield (high + low) / 2, np.eye(3), (high - low) / 2


def local_collision_boxes(link, cache):
    """Extract each enabled collider in the physics link's coordinate frame."""
    inverse = cache.GetLocalToWorldTransform(link).GetInverse()
    for prim in Usd.PrimRange(link):
        collision = UsdPhysics.CollisionAPI(prim)
        if not collision or not collision.GetCollisionEnabledAttr().Get():
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        linear, origin = matrix[:3, :3], matrix[3, :3]
        scales = np.linalg.norm(linear, axis=1)
        axes = linear.T / scales
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-8):
                points, scales, axes = points @ linear, np.ones(3), np.eye(3)
            points = points * scales
            if link.GetName() in SLICED_COLLIDERS:
                slices = (_shoulder_boxes(points) if link.GetName() in ("arm_l_link2", "arm_r_link2")
                          else _hull_slices(points))
                for center, rotation, half in slices:
                    yield origin + axes @ center, axes @ rotation, half
                continue
            lower, upper = points.min(axis=0), points.max(axis=0)
        else:
            if prim.IsA(UsdGeom.Cube):
                half = np.full(3, UsdGeom.Cube(prim).GetSizeAttr().Get() / 2)
            elif prim.IsA(UsdGeom.Cylinder):
                cylinder = UsdGeom.Cylinder(prim)
                half = np.full(3, cylinder.GetRadiusAttr().Get())
                half["XYZ".index(cylinder.GetAxisAttr().Get())] = cylinder.GetHeightAttr().Get() / 2
            else:
                raise RuntimeError(f"Unsupported robot collider {prim.GetPath()} ({prim.GetTypeName()})")
            if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-8):
                yield origin, np.eye(3), np.abs(linear.T) @ half
                continue
            lower, upper = -half * scales, half * scales
        yield origin + axes @ ((lower + upper) / 2), axes, (upper - lower) / 2
