"""Rebuild F1 from the local huaqin_20260924 and f1l01 CAD exports.

Run with Isaac Sim 6.2 python.bat. The material pass precedes the
build_f1_cameras.author pass. Verify the result without changing the USD
with python.bat asset/f1/build_f1_cameras.py --check.
"""
from __future__ import annotations

import copy
import json
import math
import re
import shutil
import struct
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
F1 = ROOT / "asset/f1"
PARAMETERS = F1 / "F1_parameters_ar10"
PRIMARY = F1 / "huaqin_20260924"
SECONDARY = F1 / "f1l01"
LOCAL = PARAMETERS / "urdf/f1_ar10_dh.local.urdf"
SCENE = ROOT / "env/unboxing_workcell_f1_isaac.usd"
WORKCELL = "/UnboxingWorkcellF1"
ROBOT = WORKCELL + "/Robot/F1"
STL = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attribute", "<u2")])
RADARS = {"LF_Radar_link", "LFF_Radar_link", "Lb_Radar_link", "Lbb_Radar_link",
          "RF_Radar_link", "RFF_Radar_link", "Rb_Radar_link", "Rbb_Radar_link",
          "LFU_Radar_Link", "LbU_Radar_Link", "AGV_camera_Link"}
FLANGE = .1105
FLANGE_MOUNTS = ("dh_gripper_base_joint", "D_Claw_Joint", "U_Claw_Joint", "arm_camera_joint")
FLANGE_ROLL_DEG = {"L": 90.0, "R": -90.0}
# First contact between D's raised pad and U's teeth is at 66.40 mm of
# relative travel from CAD zero. Leave 10 microns for PhysX float precision.
CLOSE_L = (.06640 - .00001) / 2
STROKE_L = .040
OUTER_STOP = STROKE_L - CLOSE_L
RIGHT_STANDOFF = 0.0
BASE_TILT_DEG = 1.5
CENTER = np.array([.68, .24, .722])
CAMERAS = {"head_front_rgb": "forehead_camera_Link",
           "hand_left_rgb": "L_arm_camera_Link", "hand_right_rgb": "R_arm_camera_Link"}


def tool_rotation(side):
    return Rotation.from_euler("z", FLANGE_ROLL_DEG[side], degrees=True).as_matrix().round(15)


def vector(values):
    return " ".join(f"{float(x):.15g}" for x in values)


def stl_triangles(path):
    with path.open("rb") as stream:
        header = stream.read(84)
        count, = struct.unpack_from("<I", header, 80)
        if path.stat().st_size != 84 + STL.itemsize * count:
            raise ValueError(f"Expected binary STL: {path}")
        return np.fromfile(stream, dtype=STL, count=count)


def write_stl(path, triangles):
    with path.open("wb") as stream:
        stream.write(b"F1 AR10 mesh".ljust(80, b"\0") + struct.pack("<I", len(triangles)))
        triangles.tofile(stream)


def origin(element):
    node = element.find("origin")
    return (np.fromstring(node.get("xyz", "0 0 0"), sep=" "),
            Rotation.from_euler("xyz", np.fromstring(node.get("rpy", "0 0 0"), sep=" ")).as_matrix())


def transform(translation, rotation):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, translation
    return result


def tree_fk(urdf, positions=None):
    positions = positions or {}
    joints = urdf.findall("joint")
    links = {link.get("name") for link in urdf.findall("link")}
    roots = links - {joint.find("child").get("link") for joint in joints}
    if len(roots) != 1:
        raise ValueError(roots)
    world = {roots.pop(): np.eye(4)}
    while joints:
        pending = []
        for joint in joints:
            parent, child = (joint.find(label).get("link") for label in ("parent", "child"))
            if parent not in world:
                pending.append(joint)
                continue
            location, rotation = origin(joint)
            q = positions.get(joint.get("name"), 0.0)
            mimic = joint.find("mimic")
            if mimic is not None:
                q = (positions.get(mimic.get("joint"), 0.0) * float(mimic.get("multiplier", "1"))
                     + float(mimic.get("offset", "0")))
            if q and joint.get("type") == "revolute":
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                rotation = rotation @ Rotation.from_rotvec(axis / np.linalg.norm(axis) * q).as_matrix()
            if joint.get("type") == "prismatic":
                location += rotation @ np.fromstring(joint.find("axis").get("xyz"), sep=" ") * q
            world[child] = world[parent] @ transform(location, rotation)
        if len(pending) == len(joints):
            raise ValueError("Disconnected URDF joints")
        joints = pending
    return world



def arm(side, suffix):
    return f"AR10-10_08{side.upper()}-W4C1C15_{suffix}"


def usd_name(name):
    return name.replace("-", "_")


def components(triangles):
    # Weld only for component classification. Keep original CAD tessellation.
    points = triangles["points"].astype(float).reshape(-1, 3)
    vertices, inverse = np.unique(points.round(6), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(vertices),)*2)
    _, groups = connected_components(graph.tocsr(), directed=False)
    return groups[faces[:, 0]]


def register_tool(side, primary, secondary, folder):
    t = stl_triangles(SECONDARY / "meshes" / f"arm_{side}_Link7.STL")
    g = components(t)
    # First register the assembly to the flange using the old claw transform.
    def frame(robot, name):
        return transform(*origin(robot.find(f"joint[@name='{side}_{name}']")))

    registration = frame(primary, "D_Claw_Joint") @ np.linalg.inv(frame(secondary, "D_Claw_Joint"))
    camera = frame(primary, "arm_camera_joint")
    plate = camera @ np.linalg.inv(frame(secondary, "arm_camera_joint"))
    points = t["points"]
    keep = np.zeros(len(t), bool)
    sliders = {}
    plate_error = None
    for group in np.unique(g):
        mask = g == group
        xyz = points[mask].astype(float)
        low, high = xyz.min((0, 1)), xyz.max((0, 1))
        if high[2] <= FLANGE + 1e-6:
            continue
        # Re-seat the adjustable camera shoe, its two countersunk fasteners
        # and three side screws on the later camera frame.
        shoe = low[2] > .195 and min(abs(low[1]), abs(high[1])) > .06 and (
            high[2] > .275 or (high[2] < .270 and low[2] > .235))
        xform = plate if shoe else registration
        points[mask] = apply_transform(xform, xyz)
        t["normal"][mask] = t["normal"][mask] @ xform[:3, :3].T
        if shoe and len(xyz) > 3000:
            local = apply_transform(np.linalg.inv(camera), points[mask])
            # Compare the broad backplate plane to the camera back face.
            back = stl_triangles(PRIMARY / "meshes" / f"{side}_arm_camera_Link.STL")["points"][:, :, 0].min()
            flat = local[:, :, 0]
            planes = flat[(np.ptp(flat, axis=1) < 5e-6) & (abs(flat.mean(1)-back) < .00002)]
            if len(planes) < 5:
                raise ValueError("Cannot identify camera seating plane")
            plate_error = float(abs(np.median(planes)-back))
        # The two separate motor slides must move with their jaw plates.
        if abs(high[2]-.2475) < 1e-6 and low[2] > .229:
            jaw = "D" if (points[mask, :, 1].mean() > 0) == (side == "L") else "U"
            sliders[jaw] = t[mask].copy()
            continue
        keep |= mask
    if set(sliders) != {"D", "U"} or plate_error is None or plate_error > 5e-6:
        raise ValueError((side, sliders.keys(), plate_error))
    # Trim locating bosses and bolt ends at the flange, without duplicating
    # the old wrist's coplanar end faces.
    tool = t[keep].copy()
    tool["points"][:, :, 2] = np.maximum(tool["points"][:, :, 2], FLANGE)
    p = tool["points"].astype(float)
    normals = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-14
    tool["normal"][valid] = normals[valid] / lengths[valid, None]
    tool = tool[valid]
    wrist = stl_triangles(folder / (arm(side, "link7") + ".stl"))
    seam = float(tool["points"][:, :, 2].min() - wrist["points"][:, :, 2].max())
    if abs(seam) > 1e-6:
        raise ValueError(f"Wrist flange mismatch {seam}")
    write_stl(folder / f"{side}_dh_gripper_base.stl", tool)
    for jaw, slide in sliders.items():
        slide["points"][:, :, 2] = np.minimum(slide["points"][:, :, 2], .2475 if side == "R" else .247499)
        write_stl(folder / f"{side}_{jaw}_slide.stl", slide)
    return dict(source_triangles=len(t), housing_bracket_triangles=len(tool),
                flange_gap_mm=1000*seam, camera_seat_plane_error_mm=1000*plate_error,
                flange_registration=registration.tolist(), camera_plate_registration=plate.tolist())


def add_shape(link, xyz, rpy, filename):
    for tag in ("visual", "collision"):
        shape = ET.SubElement(link, tag)
        ET.SubElement(shape, "origin", xyz=vector(xyz), rpy=vector(rpy))
        geometry = ET.SubElement(shape, "geometry")
        ET.SubElement(geometry, "mesh", filename="../meshes/" + filename)


def first_contact_right():
    """Earliest +Y translation of D touching U, from factory zero (metres).

    Intersect time intervals of overlap on triangle SAT axes. Edge x Y
    adds side normals. Edge x face normal handles coplanar triangles.
    """
    urdf = ET.parse(PRIMARY / "urdf/huaqin_20260924.urdf").getroot()
    def faces(jaw):
        key = f"R_{jaw}_Claw_"
        mount = transform(*origin(urdf.find(f"joint[@name='{key}Joint']")))
        link = urdf.find(f"link[@name='{key}Link']")
        return apply_transform(mount, geometry_points(link, PRIMARY / "meshes")).reshape(-1, 3, 3)

    lower, upper = faces("D"), faces("U")
    low, high = upper.min(1), upper.max(1)
    y = np.array([0., 1., 0.])
    best = np.inf
    for tri in lower:
        # Reject pairs outside the current swept AABB before forming axes.
        mask = (high >= tri.min(0)).all(1) & (low[:, 1] <= tri[:, 1].max()+best)
        mask &= (low[:, ::2] <= tri[:, ::2].max(0)).all(1)
        if not mask.any():
            continue
        other = upper[mask]
        a = np.broadcast_to(np.roll(tri, 1, axis=0)-tri, other.shape)
        b = np.roll(other, 1, axis=1)-other
        axes = np.concatenate([np.cross(a[:, :1], a[:, 1:2]), np.cross(b[:, :1], b[:, 1:2]),
                               np.cross(a, np.cross(a[:, :1], a[:, 1:2])),
                               np.cross(b, np.cross(b[:, :1], b[:, 1:2])),
                               np.broadcast_to(y, a[:, :1].shape), np.cross(a, y), np.cross(b, y),
                               np.cross(a[:, :, None], b[:, None]).reshape(-1, 9, 3)], axis=1)
        axes /= np.maximum(np.linalg.norm(axes, axis=2, keepdims=True), 1e-24)
        p, q = axes @ tri.T, axes @ other.transpose(0, 2, 1)
        lo, hi = q.min(2)-p.max(2), q.max(2)-p.min(2)
        speed = axes[:, :, 1]
        static = abs(speed) < 1e-13
        valid = ~np.any(static & ((lo > 1e-12) | (hi < -1e-12)), axis=1)
        t0 = np.divide(np.where(speed > 0, lo, hi), speed, where=~static,
                       out=np.full_like(lo, -np.inf)).max(1)
        t1 = np.divide(np.where(speed > 0, hi, lo), speed, where=~static,
                       out=np.full_like(hi, np.inf)).min(1)
        hit = valid & (t0 <= t1+1e-12) & (t1 >= 0)
        if hit.any():
            best = min(best, float(t0[hit].min()))
    if not .039 <= best <= .041:
        raise ValueError(f"Unexpected right bridge contact at {best} m")
    return best


def roll_flange_mounts(urdf, side):
    """Roll registered CAD mounts about link7 +Z, keeping joint axes child-local."""
    rz = tool_rotation(side)
    for suffix in FLANGE_MOUNTS:
        name = f"{side}_{suffix}"
        joint = urdf.find(f"joint[@name='{name}']")
        if joint is None or joint.find("parent").get("link") != arm(side, "link7"):
            raise ValueError(f"Expected {name} directly on {side} link7")
        xyz, rotation = origin(joint)
        rpy = Rotation.from_matrix(rz @ rotation).as_euler("xyz")
        joint.find("origin").attrib.update(xyz=vector(rz @ xyz), rpy=vector(rpy))


def clean_urdf():
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    folder = PARAMETERS / "meshes"
    folder.mkdir(exist_ok=True)
    urdf = ET.parse(PRIMARY / "urdf/huaqin_20260924.urdf").getroot()
    old = ET.parse(SECONDARY / "urdf/f1l01_00000000_20260918_new.urdf").getroot()
    urdf.set("name", "F1")
    for joint in old.findall("joint"):
        if joint.find("parent").get("link") == "head_Link3" and "camera" in joint.get("name"):
            child = joint.find("child").get("link")
            urdf.append(copy.deepcopy(old.find(f"link[@name='{child}']")))
            restored = copy.deepcopy(joint)
            restored.find("parent").set("link", "Head_link")
            urdf.append(restored)
    processed = set()
    for link in urdf.findall("link"):
        name = link.get("name")
        if name in RADARS:
            for collider in link.findall("collision"):
                link.remove(collider)
        if name == "body_link_4":
            link.find("inertial/inertia").set("ixy", "-0.012662")
        for mesh in link.findall(".//mesh"):
            filename = Path(mesh.get("filename")).name
            src = PRIMARY / "meshes" / filename
            dst = folder / filename
            scale = np.fromstring(mesh.attrib.pop("scale", "1 1 1"), sep=" ")
            if not np.allclose(scale, .001 if filename.startswith("AR10") else 1.):
                raise ValueError((filename, scale))
            if filename not in processed:
                if filename.startswith("AR10"):
                    triangles = stl_triangles(src)
                    triangles["points"] = triangles["points"].astype(float)*scale
                    write_stl(dst, triangles)
                else:
                    shutil.copyfile(src, dst)
                processed.add(filename)
            mesh.set("filename", "../meshes/" + filename)
    contact = first_contact_right()
    audits = {}
    for side in "LR":
        audits[side] = register_tool(side, urdf, old, folder)
        close = CLOSE_L if side == "L" else (contact - .00005) / 2
        stroke = close + OUTER_STOP
        audits[side].update(close_shift_m=close, jaw_limit_m=stroke)
        if side == "R":
            audits[side]["first_contact_m"] = contact
        name = side + "_dh_gripper_base_link"
        base = ET.SubElement(urdf, "link", name=name)
        inertia = ET.SubElement(base, "inertial")
        ET.SubElement(inertia, "origin", xyz=vector([0, .012 if side == "L" else -.012, .179]), rpy="0 0 0")
        ET.SubElement(inertia, "mass", value="1.1")
        ET.SubElement(inertia, "inertia", ixx=".0038", iyy=".0026", izz=".0023", ixy="0", ixz="0", iyz="0")
        add_shape(base, [0]*3, [0]*3, side+"_dh_gripper_base.stl")
        mount = ET.SubElement(urdf, "joint", name=side+"_dh_gripper_base_joint", type="fixed")
        ET.SubElement(mount, "parent", link=arm(side, "link7"))
        ET.SubElement(mount, "child", link=name)
        ET.SubElement(mount, "origin", xyz="0 0 0", rpy="0 0 0")
        for jaw in "DU":
            key = side+"_"+jaw+"_Claw_"
            joint = urdf.find(f"joint[@name='{key}Joint']")
            link = urdf.find(f"link[@name='{key}Link']")
            xyz, rotation = origin(joint)
            sign = -1 if jaw == "D" else 1
            joint.set("type", "prismatic")
            joint.find("origin").set("xyz", vector(xyz - rotation[:, 1]*sign*close))
            joint.find("axis").set("xyz", vector([0, sign, 0]))
            joint.find("limit").attrib.update(lower="0", upper=str(stroke), effort="100", velocity=".075")
            if jaw == "U":
                ET.SubElement(joint, "mimic", joint=side+"_D_Claw_Joint", multiplier="1", offset="0")
            add_shape(link, -rotation.T @ xyz, [math.pi if side == "L" else 0, 0, 0],
                      f"{side}_{jaw}_slide.stl")
        # Register the camera shoe and slides in the original CAD axes first.
        roll_flange_mounts(urdf, side)
    for joint in urdf.findall("joint"):
        if joint.get("type") == "fixed":
            for item in list(joint):
                if item.tag in {"axis", "limit", "dynamics"}:
                    joint.remove(item)
    ET.indent(urdf)
    ET.ElementTree(urdf).write(LOCAL, encoding="utf-8", xml_declaration=True)
    return LOCAL, urdf, audits


BODY_DEG = [-10, -42, 35, 0, 0]
BASE_XY = [.68, -.385]
BASE_ROT = Rotation.from_euler("z", 90, degrees=True) * Rotation.from_euler("y", BASE_TILT_DEG, degrees=True)


def geometry_points(link, mesh_dir=PARAMETERS / "meshes"):
    xyz, rot = origin(link.find("visual"))
    path = mesh_dir / link.find("visual/geometry/mesh").get("filename").split("../meshes/")[-1]
    points = stl_triangles(path)["points"].reshape(-1, 3).astype(float)
    return points @ rot.T + xyz


def apply_transform(matrix, points):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def standing_base(urdf):
    fk = tree_fk(urdf)
    wheel_min = {}
    for link in urdf.findall("link"):
        name = link.get("name")
        if name.startswith("chassis_") and name.endswith("link2"):
            world = BASE_ROT.apply(apply_transform(fk[name], geometry_points(link)))
            wheel_min[name] = float(world[:, 2].min())
    floor = min(wheel_min.values())
    return np.array([*BASE_XY, -floor]), {key: value-floor for key, value in wheel_min.items()}



def jaw_geometry(urdf, side, poses):
    """Measure blade sections in tool axes and report all datum points in link7."""
    # Local D's raised contact pad and U's serrated central rail meet
    # before the curved lip and outer rail meet. Section in tool axes.
    mirror = 1 if side == "R" else -1
    rz = tool_rotation(side)
    tool = transform(np.zeros(3), rz.T) @ np.linalg.inv(poses[arm(side, "link7")])
    faces, blades, tips, sections = [], {}, {}, {}
    for jaw in "DU":
        name = f"{side}_{jaw}_Claw_Link"
        points = geometry_points(urdf.find(f"link[@name='{name}']"))
        cloud = apply_transform(tool @ poses[name], points)
        # Distal Y span over the last 1 mm of X, including chamfers.
        distal = cloud[cloud[:, 0] >= cloud[:, 0].max()-.001]
        if jaw == "U":
            reach = float(cloud[:, 0].max())
        tips[jaw] = ((distal.max(0)+distal.min(0))/2).tolist()
        blades[jaw] = float(np.ptp(distal[:, 1])*1000)
        # Intersect a Y ray with the STL at X=52 mm (D) or 75 mm (U)
        # and at each blade's centre across Z. Take D's outermost sheet.
        tri = cloud.reshape(-1, 3, 3)*1000
        xz = tri[:, :, [0, 2]] - [52 if jaw == "D" else 75, 1000*tips[jaw][2]]
        matrix = np.concatenate([xz, np.ones((*xz.shape[:2], 1))], axis=2)
        valid = abs(np.linalg.det(matrix)) > 1e-7
        weights = np.linalg.inv(matrix[valid])[:, 2, :]
        hit = weights.min(1) >= -1e-6
        ys = np.unique(np.round((weights[hit]*tri[valid][hit, :, 1]).sum(1)*mirror, 4))
        sections[jaw] = float(ys[1]-ys[0] if jaw == "D" else ys[-1]-ys[0])
        pad = cloud[(cloud[:, 0] >= .050) & (cloud[:, 0] <= .054)]
        faces.append((np.max if jaw == "D" else np.min)(mirror*pad[:, 1]))
    contact = np.array([.052, mirror*np.mean(faces), .2525])
    # The U blade is the longer blade. Its distal reach defines the datum.
    tip = contact.copy()
    tip[0] = reach
    return dict(contact_gap_mm=float((faces[1]-faces[0])*1000),
                contact_center_m=(rz @ contact).tolist(), wrist_to_tip_m=(rz @ tip).tolist(),
                distal_1mm_span_mm=blades, blade_section_mm=sections,
                individual_tip_centers_m={k: (rz @ v).tolist() for k, v in tips.items()})


def tip_geometry(urdf):
    result = {}
    for side in "LR":
        states = {}
        limit = urdf.find(f"joint[@name='{side}_D_Claw_Joint']/limit")
        for label, q in (("closed", 0.), ("open", float(limit.get("upper")))):
            poses = tree_fk(urdf, {side+"_D_Claw_Joint": q})
            states[label] = jaw_geometry(urdf, side, poses)
        result[side] = states
    return result


def arm_kinematics(urdf, body_pose, side):
    names = [arm(side, f"joint_{i}") for i in range(1, 8)]
    joints = [urdf.find(f"joint[@name='{name}']") for name in names]
    lower, upper = np.array([[float(j.find("limit").get(k)) for j in joints]
                             for k in ("lower", "upper")])
    base_xyz, _ = standing_base(urdf)
    base = transform(base_xyz, BASE_ROT.as_matrix())
    base = base @ tree_fk(urdf, body_pose)[arm(side, "base")]
    chain = []
    for joint in joints:
        trans, rot = origin(joint)
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        chain.append((transform(trans, rot), axis / np.linalg.norm(axis)))

    def forward(q):
        result = base
        frames = []
        for theta, (rest, axis) in zip(q, chain):
            result = result @ rest @ transform(np.zeros(3), Rotation.from_rotvec(axis*theta).as_matrix())
            frames.append(result)
        return frames

    return names, lower, upper, forward


def solve_arm(urdf, body_pose, side, tip_offset, target, approach, seed=None, roll=True, starts=5):
    names, lower, upper, forward = arm_kinematics(urdf, body_pose, side)
    spacing = np.deg2rad(6.2)
    lo, hi = lower + spacing, upper - spacing
    approach = np.array(approach)/np.linalg.norm(approach)
    z_up = np.array([0., 0., 1.])
    wrist_z = z_up - np.dot(z_up, approach)*approach
    wrist_z /= np.linalg.norm(wrist_z)
    reference = np.zeros(7) if seed is None else seed

    def residual(q):
        frames = forward(q)
        wrist = frames[-1]
        tip = apply_transform(wrist, tip_offset)
        position = (tip - target)*12
        aim = (wrist[:3, 2]-approach)*2
        upright = (wrist[:3, 0]+wrist_z)*1.2 if roll else []
        # Favor the work pose, with elbow room at the sides of the torso.
        return np.r_[position, aim, upright, .016*(q-reference)]

    rng = np.random.default_rng(17)
    seeds = [reference, (lo + hi)/2, *rng.uniform(lo, hi, (starts, 7))]
    fits = [least_squares(residual, np.clip(q, lo, hi), bounds=(lo, hi), max_nfev=70) for q in seeds]
    fit = min(fits, key=lambda f: np.linalg.norm(f.fun))
    wrist = forward(fit.x)[-1]
    margin = np.rad2deg(np.minimum(fit.x-lower, upper-fit.x).min())
    error = np.linalg.norm(apply_transform(wrist, tip_offset)-target)
    aim_deg = np.rad2deg(np.arccos(np.clip(wrist[:3, 2] @ approach, -1, 1)))
    return dict(zip(names, fit.x.tolist())), float(error), float(margin), float(aim_deg)


def ready_pose(urdf, geometry):
    pose = dict(zip([f"body_joint_{i}" for i in range(1, 6)], np.deg2rad(BODY_DEG).tolist()))
    pose.update(head_joint_1=0., head_joint_2=0., head_joint_3=0.)
    base_xyz, _ = standing_base(urdf)
    head = transform(base_xyz, BASE_ROT.as_matrix()) @ tree_fk(urdf, pose)["forehead_camera_Link"]
    direction = CENTER + [0, 0, .25] - head[:3, 3]
    desired_down = math.atan2(-direction[2], direction[1])
    current_down = math.atan2(-head[2, 0], head[1, 0])
    pose["head_joint_2"] = current_down - desired_down
    for side, x, sign in (("L", .37, 1), ("R", .99, -1)):
        offset = geometry[side]["closed"]["wrist_to_tip_m"]
        names, lower, upper, forward = arm_kinematics(urdf, pose, side)
        xyz, rot = origin(urdf.find(f"joint[@name='{side}_arm_camera_joint']"))
        seed = np.deg2rad([-10*sign, 5, 20*sign, 128, -25*sign, 6, 63*sign])

        def residual(q):
            wrist = forward(q)[-1]
            tip = apply_transform(wrist, offset)
            cam = apply_transform(wrist, xyz)
            view = CENTER + [0., -.025, .28] - cam
            return np.r_[12*(tip-[x, .14, 1.16]),
                         2*(wrist[:3, :3] @ rot[:, 0] - view/np.linalg.norm(view)),
                         .22*(wrist[:3, 2]-[0, .8, -.6]), .05*(q-seed)]
        margin = np.deg2rad(10.1)
        fit = least_squares(residual, seed, bounds=(lower+margin, upper-margin))
        pose.update(zip(names, fit.x.tolist()))
    return pose


def usd_matrix(matrix):
    from pxr import Gf
    return Gf.Matrix4d(*np.asarray(matrix).T.ravel().tolist())


def usd_quaternion(rotation):
    from pxr import Gf
    x, y, z, w = rotation.as_quat()
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


def appearance(stage, name, color, metallic, roughness):
    from pxr import Gf, Sdf, UsdShade
    material = UsdShade.Material.Define(stage, f"/F1/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material



def finish_mesh(mesh, name, palette):
    from pxr import UsdGeom, UsdShade, Vt
    dark = any(k in name.lower() for k in ("camera", "wheel", "radar", "claw", "gripper"))
    api = UsdShade.MaterialBindingAPI.Apply(mesh)
    api.Bind(palette["black" if dark else "shell"])
    if not ("gripper" in name or "_Claw" in name or "AR10" in name or "arm_camera" in name):
        return
    geom = UsdGeom.Mesh(mesh)
    points = np.asarray(geom.GetPointsAttr().Get())
    indices = np.asarray(geom.GetFaceVertexIndicesAttr().Get())
    if not np.all(np.asarray(geom.GetFaceVertexCountsAttr().Get()) == 3):
        return
    x, y, z = points[indices.reshape(-1, 3)].mean(axis=1).T
    def subset(label, test):
        selected = np.flatnonzero(test).astype(np.int32)
        if len(selected):
            sub = api.CreateMaterialBindSubset(label, Vt.IntArray.FromNumpy(selected))
            UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(palette[label])
    if "gripper" in name:
        cylinder = np.hypot(x, y) < .046
        subset("gunmetal", cylinder & (z > .122) & (z < .2116))
        subset("metal", cylinder & (z < .1156))
    elif "_Claw" in name:
        # Slide meshes use wrist coordinates. On the jaws leave the bridge
        # and mounting blocks black, with metal tooling and recessed screws.
        if np.min(z) > .20:
            subset("gunmetal", np.ones_like(x, dtype=bool))
        else:
            holes = (abs(abs(x)-.01635) < .0042) & (abs(y) < .038) & (abs(z) > .139) & (abs(z) < .146)
            subset("metal", (x > .029) | holes)
    elif "arm_camera" in name:
        subset("metal", (x >= -.0002) & (np.maximum(abs(y), abs(z)) > .016))
    elif name.endswith("link7"):
        subset("metal", (points[indices.reshape(-1, 3), 2].min(1) > .0989) | (abs(x) > .070))
    elif name.endswith(("link2", "link4", "link6")):
        subset("metal", abs(y) > .94*np.max(abs(y)))


def lens_details(stage, body, palette):
    # The camera STL has a flat cover. Reproduce the two visible optical
    # apertures as cosmetic inserts. No collision or mass on these primitives.
    from pxr import Gf, UsdGeom, UsdShade
    for i, y in enumerate((-.008, .008)):
        for layer, (radius, color) in enumerate(((.0038, "gunmetal"), (.0029, "metal"), (.0024, "glass"))):
            lens = UsdGeom.Cylinder.Define(stage, body.GetPath().AppendChild(f"Lens_{i}_{layer}"))
            lens.CreateAxisAttr("X")
            lens.CreateRadiusAttr(radius)
            lens.CreateHeightAttr(.0004)
            lens.AddTranslateOp().Set(Gf.Vec3d(.0001+layer*.0003, y, 0))
            UsdShade.MaterialBindingAPI.Apply(lens.GetPrim()).Bind(palette[color])


def optics(label):
    head = label == "head_front_rgb"
    w, h = (640, 400) if head else (1280, 720)
    return dict(model="Intel RealSense D455" if head else "Intel RealSense D405",
                imageSize=[w, h], fov_deg=[87., 58.], cx=w/2, cy=h/2,
                fx=w/2/math.tan(math.radians(43.5)), fy=h/2/math.tan(math.radians(29.)),
                distortion=[0.]*5, clipping_range_m=[.012 if head else .03, 10.],
                depth_range_m=[.6, 6.] if head else [.07, .50])


def author_cameras(stage, urdf, pose):
    from pxr import Gf, Sdf, UsdGeom
    for label, parent in CAMERAS.items():
        camera = UsdGeom.Camera.Define(stage, f"/F1/Bodies/{parent}/{label}")
        dest = camera.GetPrim()
        spec = optics(label)
        w, h = spec["imageSize"]
        dest.AddAppliedSchema("OmniLensDistortionOpenCvPinholeAPI")
        dest.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token, False).Set("opencvPinhole")
        ns = "omni:lensdistortion:opencvPinhole:"
        dest.CreateAttribute(ns+"imageSize", Sdf.ValueTypeNames.Int2, False).Set(Gf.Vec2i(w, h))
        for key in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"):
            dest.CreateAttribute(ns+key, Sdf.ValueTypeNames.Float, False).Set(spec.get(key, 0.))
        focal = 10.
        camera.CreateFocalLengthAttr(focal)
        camera.CreateHorizontalApertureAttr(focal*w/spec["fx"])
        camera.CreateVerticalApertureAttr(focal*h/spec["fy"])
        camera.CreateClippingRangeAttr(Gf.Vec2f(*spec["clipping_range_m"]))
        if label == "head_front_rgb":
            eye = np.array([.004, 0., 0.])
            aim = np.array([1., 0., 0.])
            up = np.array([0., 0., 1.])
        else:
            world = transform(standing_base(urdf)[0], BASE_ROT.as_matrix()) @ tree_fk(urdf, pose)[parent]
            eye = np.array([.001, 0., 0.])
            aim = np.array([1., 0., 0.])
            up = world[2, :3]
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*(eye+aim)), Gf.Vec3d(*up)).GetInverse()
        camera.AddTransformOp().Set(matrix)


def convert_asset(filename, destination, urdf, pose):
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    converted = Usd.Stage.Open(str(filename))
    converted.SetEditTarget(converted.GetSessionLayer())
    converted.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("physx")
    instances = [prim for prim in converted.Traverse() if prim.IsInstance()]
    while instances:
        for prim in instances:
            prim.SetInstanceable(False)
        instances = [prim for prim in converted.Traverse() if prim.IsInstance()]
    names = {usd_name(link.get("name")): link.get("name") for link in urdf.findall("link")
             if not link.get("name").endswith("_flan_link")}
    source_bodies = {p.GetName(): p.GetPath() for p in converted.Traverse()
                     if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    if set(source_bodies) != set(names):
        raise RuntimeError(f"Importer rigid body mismatch {set(source_bodies) ^ set(names)}")
    flat = converted.Flatten(False)
    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/F1").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    layer = stage.GetRootLayer()
    stage.DefinePrim("/F1/Bodies", "Scope")
    for source, dest in (("/F1/Physics", "/F1/Joints"), ("/F1/Materials", "/F1/Materials"),
                         ("/F1/VisualMaterials", "/F1/VisualMaterials")):
        if flat.GetPrimAtPath(source):
            Sdf.CopySpec(flat, source, layer, dest)
    # Copy only each rigid body's own geometry. Flat sibling rigid bodies avoid
    # nested rigid-body transforms when the asset is referenced into a scene.
    for name, path in source_bodies.items():
        dst = Sdf.Path(f"/F1/Bodies/{name}")
        Sdf.CopySpec(flat, path, layer, dst)
        for p in source_bodies.values():
            if p.GetParentPath() == path:
                stage.RemovePrim(dst.AppendChild(p.name))
    palette = {
        "shell": appearance(stage, "PorcelainWhite", (.78, .82, .86), .08, .23),
        "metal": appearance(stage, "Silver", (.48, .51, .55), .78, .29),
        "gunmetal": appearance(stage, "Gunmetal", (.14, .16, .17), .55, .37),
        "black": appearance(stage, "MatteBlack", (.016, .018, .022), .10, .46),
        "glass": appearance(stage, "Lens", (.005, .009, .018), .36, .08),
    }
    fk = tree_fk(urdf)
    for name in names:
        body = stage.GetPrimAtPath(f"/F1/Bodies/{name}")
        body.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        xf = UsdGeom.Xformable(body)
        xf.ClearXformOpOrder()
        xf.AddTransformOp(opSuffix="linkFrame").Set(usd_matrix(fk[names[name]]))
        PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateDisableGravityAttr(True)
        for mesh in Usd.PrimRange(body):
            if mesh.IsA(UsdGeom.Mesh) and not mesh.HasAPI(UsdPhysics.CollisionAPI):
                finish_mesh(mesh, name, palette)
        if name.endswith("_arm_camera_Link"):
            lens_details(stage, body, palette)
    # Empty zero-mass flange links are frames, omitted by the importer.
    for side in "LR":
        frame = UsdGeom.Xform.Define(stage, "/F1/Bodies/" + usd_name(arm(side,"link7")) +
                                    "/" + usd_name(arm(side,"flan_link")))
        frame.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(0, 0, FLANGE))
    source_joints = {usd_name(joint.get("name")): joint for joint in urdf.findall("joint")}
    for prim in stage.GetPrimAtPath("/F1/Joints").GetChildren():
        if prim.GetName() not in source_joints:
            continue
        node = source_joints[prim.GetName()]
        joint = UsdPhysics.Joint(prim)
        for rel, key in ((joint.GetBody0Rel(), "parent"), (joint.GetBody1Rel(), "child")):
            rel.SetTargets([f"/F1/Bodies/{usd_name(node.find(key).get('link'))}"])
        joint.CreateCollisionEnabledAttr(False)
        location, rotation = origin(node)
        alignment = Rotation.identity()
        linear = prim.IsA(UsdPhysics.PrismaticJoint)
        angular = prim.IsA(UsdPhysics.RevoluteJoint)
        if linear or angular:
            axis_vec = np.fromstring(node.find("axis").get("xyz"), sep=" ")
            axis_vec /= np.linalg.norm(axis_vec)
            helper = np.eye(3)[np.argmin(np.abs(axis_vec))]
            second = np.cross(helper, axis_vec)
            second /= np.linalg.norm(second)
            third = np.cross(axis_vec, second)
            alignment = Rotation.from_matrix(np.column_stack((axis_vec, second, third)))
            schema = UsdPhysics.PrismaticJoint if linear else UsdPhysics.RevoluteJoint
            schema(prim).GetAxisAttr().Set("X")
            unit = 1. if linear else 180/math.pi
            schema(prim).CreateLowerLimitAttr(float(node.find("limit").get("lower"))*unit)
            schema(prim).CreateUpperLimitAttr(float(node.find("limit").get("upper"))*unit)
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(*location))
        joint.GetLocalPos1Attr().Set(Gf.Vec3f(0.))
        joint.GetLocalRot0Attr().Set(usd_quaternion(Rotation.from_matrix(rotation) * alignment))
        joint.GetLocalRot1Attr().Set(usd_quaternion(alignment))
        if not (linear or angular):
            continue
        px = PhysxSchema.PhysxJointAPI.Apply(prim)
        px.CreateArmatureAttr(.005 if linear else .003)
        px.CreateMaxJointVelocityAttr(unit*float(node.find("limit").get("velocity")))
        mimic = node.find("mimic")
        if mimic is not None:
            prim.RemoveAPI(UsdPhysics.DriveAPI, "linear")
            for token in ("transX", "transY", "transZ"):
                if prim.HasAPI(PhysxSchema.PhysxMimicJointAPI, token):
                    prim.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, token)
            for prop in list(prim.GetAuthoredProperties()):
                if prop.GetName().startswith(("drive:", "physxMimicJoint:")):
                    prim.RemoveProperty(prop.GetName())
            api = PhysxSchema.PhysxMimicJointAPI.Apply(prim, "transX")
            api.CreateReferenceJointRel().SetTargets(["/F1/Joints/" + mimic.get("joint")])
            api.CreateReferenceJointAxisAttr("transX")
            api.CreateGearingAttr(-1.)
            api.CreateOffsetAttr(0.)
            continue
        drive = UsdPhysics.DriveAPI.Apply(prim, "linear" if linear else "angular")
        stiffness, damping = ((6400., 160.) if linear else
                              (45., 1.65) if prim.GetName().startswith(("body", "head")) else
                              (28., 1.1))
        drive.CreateTypeAttr("acceleration")
        drive.CreateStiffnessAttr(stiffness)
        drive.CreateDampingAttr(damping)
        drive.CreateMaxForceAttr(float(node.find("limit").get("effort")))
        drive.CreateTargetPositionAttr(0.)
        drive.CreateTargetVelocityAttr(0.)
    anchor = UsdPhysics.FixedJoint.Define(stage, "/F1/Joints/ChassisAnchor")
    anchor.CreateBody1Rel().SetTargets(["/F1/Bodies/base_link"])
    anchor.CreateCollisionEnabledAttr(False)
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    articulation = PhysxSchema.PhysxArticulationAPI.Apply(anchor.GetPrim())
    articulation.CreateEnabledSelfCollisionsAttr(False)
    articulation.CreateSolverPositionIterationCountAttr(32)
    articulation.CreateSolverVelocityIterationCountAttr(4)
    author_cameras(stage, urdf, pose)
    if stage.GetCompositionErrors():
        raise RuntimeError("\n".join(map(str, stage.GetCompositionErrors()[:3])))
    layer.Export(str(destination), args={"format": "usdc"})


def add_worktable_variants(stage):
    """Wrap the source table verbatim when building without an F1 scene."""
    from pxr import Gf, Sdf, UsdGeom
    table = stage.GetPrimAtPath(WORKCELL + "/Workcell/Worktable")
    variants = table.GetVariantSet("worktableModel")
    if variants.GetVariantNames():
        return
    layer = stage.GetRootLayer()
    spec = layer.GetPrimAtPath(table.GetPath())
    children = list(spec.nameChildren)
    variants = table.GetVariantSets().AddVariantSet("worktableModel")
    variants.AddVariant("legacy")
    legacy = table.GetPath().AppendVariantSelection("worktableModel", "legacy")
    for child in children:
        if not Sdf.CopySpec(layer, child.path, layer, legacy.AppendChild(child.name)):
            raise RuntimeError(f"Cannot preserve table child {child.path}")
        del spec.nameChildren[child.name]
    for name, asset in (("crank_605", "table.usd"), ("crank_722", "table_722mm.usd")):
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            table.GetReferences().AddReference("../asset/table/" + asset)
            UsdGeom.Xformable(table).AddTranslateOp().Set(Gf.Vec3d(.6, .3, 0.))
            top = stage.OverridePrim(table.GetPath().AppendPath("Colliders/Tabletop"))
            for key, value in (("contactOffset", .00065), ("restOffset", 0.)):
                top.CreateAttribute("physxCollision:" + key, Sdf.ValueTypeNames.Float,
                                    custom=False).Set(value)
    variants.SetVariantSelection("legacy")


def assemble_scene(source, destination, urdf, pose):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    reference = Sdf.Layer.FindOrOpen(str(source))
    content = reference.ExportToString().replace("UnboxingWorkcellG2", "UnboxingWorkcellF1")
    # Copy the workcell's root opinions, stripping the branch for the G2 robot
    # before opening the new layer. References remain relative to env/.
    content = re.sub(r'(?ms)^    def Xform "Robot" .*?(?=^    def Xform "ReferencePoints")', "", content)
    content = re.sub(r'(?ms)^    def Xform "ReferencePoints" .*?(?=^    def PhysicsScene)', "", content)
    layer = Sdf.Layer.CreateAnonymous(".usda")
    if not layer.ImportFromString(content):
        raise RuntimeError("Could not copy the G2 workcell root layer")
    # Keep F1-specific table, carton and environment opinions verbatim.
    if destination.exists():
        existing = Sdf.Layer.OpenAsAnonymous(str(destination))
        workcell = Sdf.Path(WORKCELL + "/Workcell")
        if not Sdf.CopySpec(existing, workcell, layer, workcell):
            raise RuntimeError("Cannot preserve the F1 workcell")
    layer.Export(str(destination), args={"format": "usdc"})
    stage = Usd.Stage.Open(str(destination))
    add_worktable_variants(stage)
    robot = UsdGeom.Xform.Define(stage, ROBOT)
    robot.GetPrim().GetReferences().AddReference("../asset/f1/f1.usd", "/F1")
    translation, _ = standing_base(urdf)
    parent = UsdGeom.Xform.Define(stage, ROBOT.rsplit("/", 1)[0])
    parent.AddTransformOp().Set(usd_matrix(transform(translation, BASE_ROT.as_matrix())))
    parent.GetPrim().SetCustomDataByKey("initialJointDegrees", {k: math.degrees(v) for k, v in pose.items()})
    anchor = UsdPhysics.FixedJoint.Get(stage, ROBOT + "/Joints/ChassisAnchor")
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*translation))
    anchor.CreateLocalRot0Attr(usd_quaternion(BASE_ROT))
    anchor.CreateLocalPos1Attr(Gf.Vec3f(0))
    anchor.CreateLocalRot1Attr(Gf.Quatf(1))
    for name, frame in tree_fk(urdf, pose).items():
        if name.endswith("_flan_link"):
            continue
        body = stage.GetPrimAtPath(ROBOT + "/Bodies/" + usd_name(name))
        body.GetAttribute("xformOp:transform:linkFrame").Set(usd_matrix(frame))
        if name.startswith("chassis_"):
            UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel().SetTargets(
                [WORKCELL + "/Workcell/Environment/Floor"])
    for name, radians in pose.items():
        prim = stage.GetPrimAtPath(ROBOT + "/Joints/" + usd_name(name))
        UsdPhysics.DriveAPI(prim, "angular").GetTargetPositionAttr().Set(math.degrees(radians))
        for key, value in (("position", math.degrees(radians)), ("velocity", 0.)):
            prim.CreateAttribute("state:angular:physics:" + key, Sdf.ValueTypeNames.Float,
                                 custom=False).Set(value)
    box = stage.GetPrimAtPath(WORKCELL + "/Workcell/Box")
    variants = box.GetVariantSet("cartonModel")
    for variant in variants.GetVariantNames():
        variants.SetVariantSelection(variant)
        with variants.GetVariantEditContext():
            # Carton assets use the front-left corner as their model origin.
            half = (.1, .1) if variant.startswith("f2s_") else (.2, .15)
            corner = (CENTER[0] - half[0], CENTER[1] - half[1], CENTER[2])
            box.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*corner))
            UsdPhysics.FixedJoint.Get(stage, box.GetPath().AppendChild("CartonAnchor")).GetLocalPos0Attr().Set(
                Gf.Vec3f(*corner))
        if stage.GetCompositionErrors():
            raise RuntimeError("\n".join(map(str, stage.GetCompositionErrors()[:3])))
    variants.SetVariantSelection("f5_rebound")
    stage.GetRootLayer().Save()


def write_mapping(urdf, geometry, audits, pose):
    translation, wheels = standing_base(urdf)
    rotations = {s: tool_rotation(s).tolist() for s in FLANGE_ROLL_DEG}
    camera_bounds = {}
    for side in "LR":
        name = side + "_arm_camera"
        points = geometry_points(urdf.find(f"link[@name='{name}_Link']"))
        mount = transform(*origin(urdf.find(f"joint[@name='{name}_joint']")))
        cloud = apply_transform(mount, points) @ tool_rotation(side)
        camera_bounds[side] = np.column_stack((cloud.min(0), cloud.max(0))).tolist()
    joints = {}
    for j in urdf.findall("joint"):
        name = j.get("name")
        if j.get("type") == "fixed":
            continue
        info = dict(type=j.get("type"), usd_name=usd_name(name),
                    axis=list(map(float, j.find("axis").get("xyz").split())),
                    limits={k: float(v) for k, v in j.find("limit").attrib.items()})
        if j.find("mimic") is not None:
            info["mimic"] = j.find("mimic").attrib
        joints[name] = info
    data = {
        "arms": "ROKAE AR10-10/0.8L + AR10-10/0.8R", "payload_kg": 10, "reach_mm": 815,
        "gripper": "DH-Robotics PGC-300-80-W-S", "nominal_rail_stroke_m": 2*STROKE_L,
        "gripper_strokes_m": {s: 2*audits[s]["jaw_limit_m"] for s in "LR"},
        "gripper_min_pad_gap_mm": {s: geometry[s]["closed"]["contact_gap_mm"] for s in "LR"},
        "right_gripper_hardware_stop": "Option B: flush mount, R_U bolt block stops on R_D bridge at ~26.7 mm pad gap",
        "right_bridge_clearance_m": .00005,
        "gripper_stroke_convention": "Relative stroke is twice the upper limit of the primary D jaw in metres",
        "tool_frame": "Closed distal datum. +X insertion, +Y jaw stroke, +Z flange. L +90 deg, R -90 deg about link7 +Z.",
        "flange_roll_deg": FLANGE_ROLL_DEG,
        "camera_bounds_in_tool_axes_from_wrist_m": camera_bounds,
        "tool_rotation_in_wrist_by_side": rotations,
        "tool_rotation_in_wrist": rotations,
        "primary_joints": ["L_D_Claw_Joint", "R_D_Claw_Joint"],
        "right_lower_simulated_spacer_m": RIGHT_STANDOFF,
        "units": "SI (rad, m, s, N, Nm) unless named otherwise",
        "joints": joints, "hardware_signs_and_zero_offsets_validated": False,
        "wrist_to_tip": geometry, "wrist_mesh_audit": audits,
        "wrist_frame": "AR10 link7. L +90 deg (+Y blades), R -90 deg (-Y blades) about flange +Z, +/-X stroke.",
        "body_link_4_inertia_repair_kg_m2": {"ixy_source": -.12662, "ixy_simulation": -.012662},
        "standing_base": {"translation_m": translation.tolist(), "pitch_deg": BASE_TILT_DEG,
                          "yaw_deg": 90, "wheel_clearance_m": wheels},
        "ready_pose_degrees": {usd_name(k): math.degrees(v) for k, v in pose.items()},
        "intrinsics_source": "Intel RealSense nominal depth FOV, aligned stereo RGB-D pinholes",
        "depth_range_convention": "Optimal hardware range, distinct from simulated near and far clipping",
        "cameras": {name: {**optics(name), "asset": f"/F1/Bodies/{parent}/{name}",
                           "workcell": f"{ROBOT}/Bodies/{parent}/{name}",
                           "mount": urdf.find(f"joint[@name='{parent.replace('_Link', '_joint')}']/origin").attrib}
                    for name, parent in CAMERAS.items()}
    }
    (F1 / "joint_mapping.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    path, urdf, audits = clean_urdf()
    geometry = tip_geometry(urdf)
    pose = ready_pose(urdf, geometry)
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "disable_viewport_updates": True, "multi_gpu": False})
    try:
        from isaacsim.asset.importer.urdf.impl import URDFImporter, URDFImporterConfig
        with tempfile.TemporaryDirectory(prefix="isaac-import-", dir=F1) as folder:
            config = URDFImporterConfig()
            # Normalize identifiers only in the importer input. USD cannot
            # represent a hyphen in a prim name. Preserve factory names in XML.
            prepared = copy.deepcopy(urdf)
            for element in prepared.iter():
                for key in ("name", "link", "joint"):
                    if key in element.attrib:
                        element.set(key, usd_name(element.get(key)))
                if element.tag == "mesh":
                    element.set("filename", (path.parent / element.get("filename")).resolve().as_posix())
            source = Path(folder) / "F1.urdf"
            ET.ElementTree(prepared).write(source, encoding="utf-8", xml_declaration=True)
            config.urdf_path = str(source)
            config.usd_path = folder
            config.merge_fixed_joints = False
            config.merge_mesh = False
            config.fix_base = False
            imported = URDFImporter(config).import_urdf()
            if not imported:
                raise RuntimeError(f"Isaac import failed for {path}")
            convert_asset(imported, F1 / "f1.usd", urdf, pose)
            if __package__:
                from .f1.build_f1_materials import build as build_f1_materials
                from .f1.build_f1_cameras import SNAPSHOT, author
            else:
                from f1.build_f1_materials import build as build_f1_materials
                from f1.build_f1_cameras import SNAPSHOT, author
            build_f1_materials()
            # The material pass atomically replaces the file. Read the new
            # layer from disk before adding the nominal and calibrated rigs.
            from pxr import Sdf, Usd
            asset = str(F1 / "f1.usd")
            layer = Sdf.Layer.OpenAsAnonymous(asset)
            author(Usd.Stage.Open(layer), json.loads(SNAPSHOT.read_text(encoding="utf-8"))["cameras"])
            if not layer.Export(asset, args={"format": "usdc"}):
                raise RuntimeError(f"Cannot export camera rig to {asset}")
        assemble_scene(SCENE.with_name("unboxing_workcell_g2_isaac.usd"), SCENE, urdf, pose)
        write_mapping(urdf, geometry, audits, pose)
        print(f"Built {F1 / 'f1.usd'} and {SCENE}", flush=True)
    except Exception:
        import sys
        import traceback
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        app.close(exit_code=1)
        raise
    else:
        app.close()


if __name__ == "__main__":
    main()
