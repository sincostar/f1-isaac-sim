"""Author and verify F1's cameraRig with Isaac Sim 6.2 standalone python.bat."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

# Standalone Isaac Python does not activate Kit's USD extension.
_USD_DLL_FOLDER = None
try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
except ModuleNotFoundError as exc:
    if exc.name != "pxr":
        raise
    sdk = Path(os.environ.get("ISAAC_PATH", Path(sys.executable).parents[2]))
    for extension in sorted((sdk / "extscache").glob("omni.usd.libs-*"), reverse=True):
        if (extension / "pxr").is_dir():
            sys.path.insert(0, str(extension))
            if os.name == "nt":
                _USD_DLL_FOLDER = os.add_dll_directory(str(extension / "bin"))
            break
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


HERE = Path(__file__).resolve().parent
ASSET = HERE / "f1.usd"
SNAPSHOT = HERE / "camera_rig_calibrated_real.json"
ROOT = Sdf.Path("/F1")
LENS = "omni:lensdistortion:opencvPinhole:"
OPTICAL_TO_USD = np.diag([1., -1., -1., 1.])
INTRINSICS = ("fx", "fy", "cx", "cy")
BROWN = ("k1", "k2", "p1", "p2", "k3")
VARIED_PROPERTIES = (
    "xformOp:transform", "focalLength", "horizontalAperture", "verticalAperture", "clippingRange",
    *(LENS + key for key in ("imageSize", *INTRINSICS, *BROWN)),
)
# Real calibrated head optical center sits ~10 mm behind the CAD forehead bezel;
# 35 mm near clip clears the visor cross-section at extreme corners while staying
# well below the Gemini 335Lg physical min range (0.45 m) and nearest arm links (>0.11 m).
# Wrists preserve their 30 mm near clip (moving clippingRange into the variant
# requires authoring it explicitly on every camera inside calibrated_real).
CALIBRATED_CLIP_RANGE_M = {
    "head": (0.035, 10.0),
    "left": (0.03, 10.0),
    "right": (0.03, 10.0),
}
# Ready-pose RTX depth ablation isolated the left housing as the occluder.
OCCLUDING_VISUALS = ("Bodies/L_arm_camera_Link/L_arm_camera_Link/L_arm_camera_Link",)


def usd_path(root, relative):
    return root.AppendPath(relative)


def world_matrix(cache, prim):
    if not prim:
        raise ValueError(f"Missing transform prim: {prim}")
    return np.asarray(cache.GetLocalToWorldTransform(prim)).T


def camera_values(entry):
    info = entry["camera_info"]
    k = info["k"]
    return (info["width"], info["height"]), (k[0], k[4], k[2], k[5]), info["d"]


def verify(stage, cameras, root=ROOT):
    """Verify calibrated transforms against source frames on an open composed stage."""
    if stage.GetCompositionErrors():
        raise RuntimeError(stage.GetCompositionErrors())
    cache = UsdGeom.XformCache()
    errors = {}
    for name, entry in cameras.items():
        prim = stage.GetPrimAtPath(usd_path(root, entry["usd_camera"]))
        parent = stage.GetPrimAtPath(usd_path(root, entry["usd_calibration_parent"]))
        actual = np.linalg.solve(world_matrix(cache, parent), world_matrix(cache, prim)) @ OPTICAL_TO_USD
        expected = np.asarray(entry["G_T_C"])
        delta = expected[:3, :3].T @ actual[:3, :3]
        skew = delta - delta.T
        angle = np.degrees(np.arctan2(np.linalg.norm(skew) / np.sqrt(8), (np.trace(delta) - 1) / 2))
        distance = np.linalg.norm(actual[:3, 3] - expected[:3, 3])
        if distance >= 1e-6 or angle >= 1e-5:
            raise RuntimeError(f"{name} source pose error: {distance:.3g} m, {angle:.3g} deg")
        size, intr, distortion = camera_values(entry)
        if tuple(prim.GetAttribute(LENS + "imageSize").Get()) != size:
            raise RuntimeError(f"{name} native image size does not match the snapshot")
        actual_lens = [prim.GetAttribute(LENS + key).Get() for key in (*INTRINSICS, *BROWN)]
        np.testing.assert_array_equal(actual_lens, np.float32([*intr, *distortion]).astype(float))
        clip = tuple(float(v) for v in UsdGeom.Camera(prim).GetClippingRangeAttr().Get())
        np.testing.assert_allclose(clip, CALIBRATED_CLIP_RANGE_M[name], rtol=0, atol=1e-6)
        errors[name] = dict(translation_m=float(distance), rotation_deg=float(angle))
    return errors


def rig_specs(layer):
    """Compare just the authored camera variants, independent of crate serialization."""
    spec = layer.GetPrimAtPath(ROOT)
    if "cameraRig" not in spec.variantSets:
        return None
    copy = Sdf.Layer.CreateAnonymous()
    Sdf.CreatePrimInLayer(copy, ROOT)
    path = ROOT.AppendVariantSelection("cameraRig", "")
    if not Sdf.CopySpec(layer, path, copy, path):
        raise RuntimeError("Cannot copy cameraRig specs for comparison")
    return spec.variantSelections.get("cameraRig"), copy.ExportToString()


def author(stage, cameras):
    layer = stage.GetRootLayer()
    rig = stage.GetPrimAtPath(ROOT).GetVariantSets().AddVariantSet("cameraRig")
    for name in ("nominal", "calibrated_real"):
        rig.AddVariant(name)
    rig.SetVariantSelection("nominal")
    nominal = ROOT.AppendVariantSelection("cameraRig", "nominal")
    cache = UsdGeom.XformCache()
    transforms = {}
    for name, entry in cameras.items():
        path = usd_path(ROOT, entry["usd_camera"])
        camera = stage.GetPrimAtPath(path)
        parent = stage.GetPrimAtPath(usd_path(ROOT, entry["usd_calibration_parent"]))
        joint = UsdPhysics.FixedJoint.Get(stage, usd_path(ROOT, entry["usd_mount_joint"]))
        if (not joint or joint.GetBody1Rel().GetTargets() != [path.GetParentPath()]
                or not parent.GetPath().HasPrefix(joint.GetBody0Rel().GetTargets()[0])):
            raise ValueError(f"Unexpected fixed mount for {path}")
        # Both mount and calibration frames belong to the same fixed assembly.
        # The world-frame solve gives mount-from-head or mount-from-flange,
        # including the link7-to-flange offset on the wrists.
        transforms[name] = (
            np.linalg.solve(world_matrix(cache, camera.GetParent()), world_matrix(cache, parent))
            @ np.asarray(entry["G_T_C"]) @ OPTICAL_TO_USD
        )
        # Local opinions outrank variants. Move only the attributes the rig varies,
        # using Sdf to preserve all nominal authored values and property metadata.
        destination = path.ReplacePrefix(ROOT, nominal)
        Sdf.CreatePrimInLayer(layer, destination)
        for key in VARIED_PROPERTIES:
            source = layer.GetPropertyAtPath(path.AppendProperty(key))
            if source:
                target = destination.AppendProperty(key)
                if layer.GetPropertyAtPath(target) or not Sdf.CopySpec(layer, source.path, layer, target):
                    raise RuntimeError(f"Cannot move nominal camera property {source.path}")
                layer.GetPrimAtPath(path).RemoveProperty(source)
            elif not layer.GetPropertyAtPath(destination.AppendProperty(key)):
                raise RuntimeError(f"Missing nominal camera property {path}.{key}")

    rig.SetVariantSelection("calibrated_real")
    with rig.GetVariantEditContext():
        for name, entry in cameras.items():
            prim = stage.GetPrimAtPath(usd_path(ROOT, entry["usd_camera"]))
            camera = UsdGeom.Camera(prim)
            transform = Gf.Matrix4d(*transforms[name].T.ravel().tolist())
            prim.CreateAttribute("xformOp:transform", Sdf.ValueTypeNames.Matrix4d).Set(transform)
            size, intr, distortion = camera_values(entry)
            fx, fy, _, _ = intr
            focal = 10.0  # USD camera units; aperture follows the native pixel focal lengths.
            camera.CreateFocalLengthAttr(focal)
            camera.CreateHorizontalApertureAttr(focal * size[0] / fx)
            camera.CreateVerticalApertureAttr(focal * size[1] / fy)
            camera.CreateClippingRangeAttr(Gf.Vec2f(*CALIBRATED_CLIP_RANGE_M[name]))
            # RTX gets the principal point from the lens schema; aperture offsets
            # would shift the frustum.
            prim.CreateAttribute(LENS + "imageSize", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(*size))
            for key, value in zip((*INTRINSICS, *BROWN), (*intr, *distortion)):
                prim.CreateAttribute(LENS + key, Sdf.ValueTypeNames.Float).Set(value)
        for path in OCCLUDING_VISUALS:
            prim = stage.GetPrimAtPath(usd_path(ROOT, path))
            if not prim.IsA(UsdGeom.Mesh) or prim.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f"Expected a visual-only mesh at {path}")
            UsdGeom.Imageable(prim).MakeInvisible()
    errors = verify(stage, cameras)
    rig.SetVariantSelection("nominal")
    if stage.GetCompositionErrors():
        raise RuntimeError(stage.GetCompositionErrors())
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without saving the asset")
    args = parser.parse_args()
    cameras = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["cameras"]
    stage = Usd.Stage.Open(ASSET.as_posix())
    if args.check:
        rig = stage.GetPrimAtPath(ROOT).GetVariantSet("cameraRig")
        if rig.GetVariantSelection() != "nominal" or set(rig.GetVariantNames()) != {"nominal", "calibrated_real"}:
            raise RuntimeError("Expected nominal as the default camera rig")
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            rig.SetVariantSelection("calibrated_real")
            errors = verify(stage, cameras)
    else:
        before = rig_specs(stage.GetRootLayer())
        errors = author(stage, cameras)
        layer = stage.GetRootLayer()
        if rig_specs(layer) != before and not layer.Save():
            raise RuntimeError(f"Cannot save {ASSET}")
    print(json.dumps(errors, indent=2))


if __name__ == "__main__":
    main()
