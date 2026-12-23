"""Align arm installation transforms to the model used by the real API."""
import numpy as np
from scipy.spatial.transform import Rotation


def align_arm_mounts(stage, model, profile):
    from pxr import Gf, UsdGeom, UsdPhysics

    root = profile.robot_root
    joints = [UsdPhysics.Joint(p) for p in stage.Traverse()
              if str(p.GetPath()).startswith(root+"/Joints/") and p.IsA(UsdPhysics.Joint)]
    mounts = {str(stage.GetPrimAtPath(root+"/Joints/"+name).GetPath()) for name in ("left_fixed", "right_fixed")}
    graph = {}
    for joint in joints:
        a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not a or not b or str(joint.GetPath()) in mounts:
            continue
        graph.setdefault(str(a[0]), set()).add(str(b[0]))
        graph.setdefault(str(b[0]), set()).add(str(a[0]))
    result = {}
    for name, group in (("left_fixed", "left"), ("right_fixed", "right")):
        joint = UsdPhysics.Joint.Get(stage, root+"/Joints/"+name)
        parent, child = joint.GetBody0Rel().GetTargets()[0], joint.GetBody1Rel().GetTargets()[0]
        urdf = model.joints[model.groups[group]["local_base_frame"]]
        origin = urdf.find("origin")
        target = np.eye(4)
        target[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
        target[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        cache = UsdGeom.XformCache()
        world_parent = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))).T
        world_child = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(child))).T
        correction = world_parent @ target @ np.linalg.inv(world_child)
        component, pending = set(), [str(child)]
        while pending:
            path = pending.pop()
            if path in component:
                continue
            component.add(path)
            pending.extend(graph.get(path, ()))
        if str(parent) in component:
            raise ValueError("安装关节之外仍存在通往躯干的约束，禁止移动手臂装配")
        edits = []
        for path in component:
            prim = stage.GetPrimAtPath(path)
            world = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            parent_world = np.asarray(cache.GetLocalToWorldTransform(prim.GetParent())).T
            edits.append((prim, np.linalg.inv(parent_world) @ correction @ world))
        for prim, local in edits:
            UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
        local1 = np.eye(4)
        quat = joint.GetLocalRot1Attr().Get()
        local1[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
        local1[:3, 3] = joint.GetLocalPos1Attr().Get()
        anchor = target @ local1
        x, y, z, w = Rotation.from_matrix(anchor[:3, :3]).as_quat()
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(*anchor[:3, 3]))
        joint.GetLocalRot0Attr().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
        result[name] = dict(translation_world_mm=(correction[:3, 3]*1000).tolist(),
                           rigid_bodies=len(component), source="real_api_urdf")
    return result
