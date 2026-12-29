"""Open the Isaac stage and apply the selected carton to the session layer."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .cartons import is_rebound_carton
from .feedback import FLAPS

from ..robot.profiles import get_profile

_G2 = get_profile("g2")
ROOT, BOX, STAGE = _G2.workcell_root, _G2.box_path, _G2.stage_path
REBOUND_CONFIG = Path(__file__).with_name("rebound.json")
TABLE_MODELS = ("legacy", "crank_605", "crank_722")
CAMERA_RIGS = ("nominal", "calibrated_real")


def active_tabletop_prim(stage, profile):
    table_path = profile.workcell_root + "/Workcell/Worktable"
    for path in ("TableTop", "Colliders/Tabletop"):
        prim = stage.GetPrimAtPath(f"{table_path}/{path}")
        if prim and prim.IsActive():
            return prim
    raise RuntimeError(f"No active tabletop collider under {table_path}")


def tabletop_bounds(stage, profile):
    from pxr import Usd, UsdGeom

    top = active_tabletop_prim(stage, profile)
    # The crank desktop collider is invisible and authored with guide purpose.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"],
                             False, True)
    bounds = cache.ComputeWorldBound(top).ComputeAlignedRange()
    if bounds.IsEmpty():
        raise RuntimeError(f"No tabletop bounds for {top.GetPath()}")
    return bounds


def tabletop_surface_z(stage, profile):
    return float(tabletop_bounds(stage, profile).GetMax()[2])


VISUAL_STRESS = {
    "white_carton_brown_table": ((.86, .86, .85), (.56, .34, .16)),
    "blue_carton_wood_table": ((.14, .30, .58), (.48, .31, .17)),
}


def set_appearance(stage, profile, carton_rgb, table_rgb):
    """Edit only the two bound preview shaders, preserving physical materials."""
    from pxr import Gf, Usd

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for path, rgb in (("Box/Looks/Cardboard", carton_rgb), ("Looks/TableTop", table_rgb)):
            shader = stage.GetPrimAtPath(profile.workcell_root + "/Workcell/" + path + "/Surface")
            shader.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(*rgb))


LIGHTING = ("legacy", "lab_overhead", "grazing_glare", "low_light_shadow", "random")
CARTON_CONTENTS = ("empty", "foam_and_wrap", "kraft_insert")


def lighting_parameters(mode, seed):
    if mode == "legacy":
        return dict(dome=380, key=1650, rotate_xyz=[25, -29, 32], angle=16)
    if mode == "random":
        rng = random.Random(f"lighting/{seed}")
        return dict(dome=rng.uniform(160, 650), key=rng.uniform(800, 2600),
                    elevation=rng.uniform(20, 84), azimuth=rng.uniform(-180, 180),
                    kelvin=rng.uniform(3800, 6500), angle=rng.uniform(5, 22))
    dome, key, elevation, azimuth, angle, tint = {
        "lab_overhead": (485, 1400, 73, 112, 14, (.96, .98, 1.)),
        "grazing_glare": (310, 2400, 24, 24, 8, (1., .98, .94)),
        "low_light_shadow": (140, 750, 52, -45, 7, (1., .89, .78)),
    }[mode]
    params = dict(dome=dome, key=key, elevation=elevation, azimuth=azimuth,
                  angle=angle, tint=tint, bounce=220 if mode == "lab_overhead" else 0)
    if mode == "grazing_glare":
        # Narrow sources reflected in the seam from the three camera directions.
        params.update(target_m=(.68, .24, 1.04), strips=[
            ((.68, .53, 1.52), .55, .11, 3200),
            ((.24, .44, 1.21), .30, .11, 3000),
            ((1.12, .44, 1.21), .30, .11, 3000),
        ])
    return params


def apply_lighting(stage, profile, mode, seed):
    from pxr import Gf, UsdLux
    params = lighting_parameters(mode, seed)
    if mode == "legacy":
        return params
    path = profile.workcell_root + "/Workcell/Lighting"
    dome = UsdLux.DomeLight.Get(stage, path + "/Ambient")
    key = UsdLux.DistantLight.Get(stage, path + "/Key")
    for light, intensity in ((dome, params["dome"]), (key, params["key"])):
        light.GetIntensityAttr().Set(intensity)
        if "kelvin" in params:
            light.CreateEnableColorTemperatureAttr(True)
            light.CreateColorTemperatureAttr(params["kelvin"])
        else:
            light.CreateColorAttr(params["tint"])
    # Distant lights emit along local -Z. Azimuth locates the source from +X.
    key.GetPrim().GetAttribute("xformOp:rotateXYZ").Set(
        (0., 90 - params["elevation"], params["azimuth"]))
    key.GetAngleAttr().Set(params["angle"])
    for i, (eye, width, height, power) in enumerate(params.get("strips", ())):
        strip = UsdLux.RectLight.Define(stage, path + f"/Strip{i}")
        strip.CreateWidthAttr(width)
        strip.CreateHeightAttr(height)
        strip.CreateIntensityAttr(power)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*params["target_m"]),
                                       Gf.Vec3d.ZAxis())
        strip.AddTransformOp().Set(view.GetInverse())
    if params.get("bounce"):
        fill = UsdLux.RectLight.Define(stage, path + "/CeilingBounce")
        fill.CreateWidthAttr(1.2)
        fill.CreateHeightAttr(.55)
        fill.CreateIntensityAttr(params["bounce"])
        fill.AddTranslateOp().Set((.68, -.1, 2.25))
    return params


def load_scene(ctx, carton, config_path=REBOUND_CONFIG, box_offset=(0.0, 0.0, 0.0), profile=None,
               visual_stress="none", carton_physics="fixed", table_friction=.35,
               carton_mass_scale=1., box_yaw_deg=0., carton_appearance=None,
               carton_contact=None, carton_contents=None, lighting="legacy",
               lighting_seed=0, custom_carton: Path | None = None, table_model="legacy",
               camera_rig="nominal"):
    if visual_stress != "none" and carton_appearance not in (None, "legacy_plain"):
        raise ValueError("--visual-stress requires --carton-appearance legacy_plain")
    profile = profile or _G2
    profile.camera_specs_for_rig(camera_rig)
    if table_model not in TABLE_MODELS:
        raise ValueError(f"Unknown table model: {table_model!r}")
    if table_model != "legacy" and profile.name != "f1":
        raise ValueError(f"Table model {table_model!r} requires the F1 workcell")
    if not ctx.open_stage(profile.stage_path.as_posix()):
        raise RuntimeError(f"Cannot open {profile.stage_path}")
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if profile.name == "f1":
        sets = stage.GetPrimAtPath(profile.robot_root).GetVariantSets()
        if camera_rig != "nominal" or sets.HasVariantSet("cameraRig"):
            rig = sets.GetVariantSet("cameraRig")
            if camera_rig not in rig.GetVariantNames() or not rig.SetVariantSelection(camera_rig):
                raise ValueError(f"Camera rig {camera_rig!r} is unavailable in {profile.stage_path}")
    worktable = stage.GetPrimAtPath(profile.workcell_root + "/Workcell/Worktable")
    tables = worktable.GetVariantSet("worktableModel")
    if table_model != "legacy" or worktable.GetVariantSets().HasVariantSet("worktableModel"):
        if table_model not in tables.GetVariantNames() or not tables.SetVariantSelection(table_model):
            raise ValueError(f"Table model {table_model!r} is unavailable in {profile.stage_path}")
    box_prim = stage.GetPrimAtPath(profile.box_path)
    variant = box_prim.GetVariantSet("cartonModel")
    if custom_carton is not None:
        load_custom_carton(box_prim, custom_carton)
    elif carton not in variant.GetVariantNames() or not variant.SetVariantSelection(carton):
        raise ValueError(f"Unknown carton variant: {carton}")
    if visual_stress != "none":
        carton_appearance = "legacy_plain"
    sets = box_prim.GetVariantSets()
    for key, value, default in (("cartonAppearance", carton_appearance, "legacy_plain"),
                                ("cartonContact", carton_contact, "legacy_contact"),
                                ("cartonContents", carton_contents, "empty")):
        if value is None and custom_carton is not None:
            continue
        value = default if value is None else value
        if not sets.HasVariantSet(key) and value == default:
            continue  # Also accept older workcell references.
        choices = sets.GetVariantSet(key)
        names = choices.GetVariantNames()
        if value not in names or not choices.SetVariantSelection(value):
            raise ValueError(f"Unknown {key} {value!r} for {carton}. Available choices: {names}")
    if lighting != "legacy":
        apply_lighting(stage, profile, lighting, lighting_seed)
    if carton_uses_rebound(box_prim, carton, custom_carton):
        # The standalone loop drives the same behavior at its explicit physics tick.
        scripts = box_prim.GetAttribute("omni:scripting:scripts")
        if scripts:
            scripts.Set([])
        configure_hinges(box_prim, config_path)
    apply_box_offset(box_prim, box_offset, box_yaw_deg,
                     surface_z=tabletop_surface_z(stage, profile))
    if carton_physics == "free":
        configure_free(stage, profile, box_prim, table_friction, carton_mass_scale)
    elif carton_physics != "fixed":
        raise ValueError(carton_physics)
    if visual_stress != "none":
        set_appearance(stage, profile, *VISUAL_STRESS[visual_stress])
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    return stage


def load_custom_carton(box, path):
    from pxr import Sdf, UsdGeom

    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    layer = Sdf.Layer.FindOrOpen(path.as_posix())
    if not layer or not layer.defaultPrim:
        raise ValueError(f"Expected a carton USD with a default prim: {path}")
    # Read the workcell datum while its built-in carton is still composed.
    cache = UsdGeom.XformCache()
    nominal = cache.GetLocalToWorldTransform(box).Transform(footprint_center(box))
    parent_from_world = cache.GetLocalToWorldTransform(box.GetParent()).GetInverse()
    box.GetVariantSet("cartonModel").BlockVariantSelection()
    box.GetPayloads().SetPayloads([])
    box.GetReferences().SetReferences([Sdf.Reference(layer.identifier)])
    if not box.GetChild("CartonBody") or not box.GetChild("Hinges"):
        raise ValueError(f"Missing carton articulation in {path}")
    xform = UsdGeom.Xformable(box)
    # The workcell owns the placement, including the root transform order.
    translation = UsdGeom.XformOp(box.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3))
    xform.SetXformOpOrder([translation])
    translation.Set(parent_from_world.Transform(nominal) - footprint_center(box))
    align_box_anchor(box)


def _bottom_bounds(box):
    from pxr import Gf, UsdGeom

    bottom = box.GetChild("CartonBody").GetChild("BottomPanel")
    bounds = UsdGeom.Mesh(bottom).GetExtentAttr().Get() if bottom else None
    if not bounds or len(bounds) != 2:
        raise ValueError(f"Missing BottomPanel mesh extent in {box.GetPath()}")
    transform = UsdGeom.Xformable(bottom).GetLocalTransformation()
    return Gf.Range3d(Gf.Vec3d(bounds[0]), Gf.Vec3d(bounds[1])), transform


def footprint_center(box, *, body_frame=False):
    """Bottom-face center in the box frame, or in the rigid CartonBody frame."""
    from pxr import Gf, UsdGeom

    bounds, transform = _bottom_bounds(box)
    center = bounds.GetMidpoint()
    if not body_frame:
        transform *= UsdGeom.Xformable(box.GetChild("CartonBody")).GetLocalTransformation()
    return transform.Transform(Gf.Vec3d(center[0], center[1], bounds.GetMin()[2]))


def carton_dimensions(box):
    dimensions = box.GetCustomDataByKey("dimensionsM")
    if dimensions is not None:
        return tuple(float(v) for v in dimensions)
    length, width = footprint(box)
    joint = box.GetChild("Hinges").GetChild(FLAPS[2])
    height = joint.GetAttribute("physics:localPos0").Get()[2]
    return length, width, float(height)


def carton_uses_rebound(box, carton, custom_carton=None):
    if custom_carton is None:
        return is_rebound_carton(carton)
    hinges = box.GetChild("Hinges")
    return box.GetAttribute("carton:holdDeg").HasAuthoredValueOpinion() or any(
        hinges.GetChild(name).GetAttribute("carton:fastBelowDeg").HasAuthoredValueOpinion()
        for name in FLAPS if hinges.GetChild(name))


def footprint(box):
    # Wall and hinge offsets differ. Use the bottom mesh for the footprint.
    bounds, _ = _bottom_bounds(box)
    return tuple(float(v) for v in bounds.GetSize()[:2])


def configure_free(stage, profile, box, friction, mass_scale):
    from pxr import PhysxSchema, UsdPhysics, UsdShade
    if not all(math.isfinite(x) and x > 0 for x in (friction, mass_scale)):
        raise ValueError("Expected finite positive friction and mass scale")
    anchor = box.GetChild("CartonAnchor") or box.GetParent().GetChild("CartonAnchor")
    if not anchor:
        raise RuntimeError(f"Missing CartonAnchor for {box.GetPath()}")
    anchor.SetActive(False)
    if mass_scale != 1.:
        mass = UsdPhysics.MassAPI(box.GetChild("CartonBody")).GetMassAttr()
        mass.Set(mass.Get() * mass_scale)
    table = active_tabletop_prim(stage, profile)
    material = UsdShade.Material.Define(stage, table.GetPath().AppendChild("SlidingContact"))
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction * .85)
    api.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("min")
    UsdShade.MaterialBindingAPI.Apply(table).Bind(
        material, UsdShade.Tokens.strongerThanDescendants, "physics")


def apply_box_offset(box, offset, yaw_deg=0., *, surface_z=None):
    """Place the footprint center in the session layer, preserving fixed joint alignment."""
    from pxr import Gf, Usd, UsdGeom

    dx, dy, dz = offset
    if not all(math.isfinite(v) for v in (dx, dy, yaw_deg)) or dz != 0:
        raise ValueError("Expected a finite horizontal carton pose")
    lift = 0.
    if surface_z is not None:
        cache = UsdGeom.XformCache()
        bottom = cache.GetLocalToWorldTransform(box).Transform(footprint_center(box))
        lift = surface_z - bottom[2]
        # Preserve the authored placement within mesh extent quantization.
        if abs(lift) < 1e-7:
            lift = 0.
    if dx == dy == yaw_deg == lift == 0.:
        return
    stage = box.GetStage()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        delta = Gf.Vec3d(dx, dy, 0)
        if lift:
            world_to_parent = cache.GetLocalToWorldTransform(box.GetParent()).GetInverse()
            delta += world_to_parent.TransformDir(Gf.Vec3d(0., 0., lift))
        if yaw_deg:
            center = footprint_center(box)
            rotation = Gf.Rotation(Gf.Vec3d.ZAxis(), yaw_deg)
            delta += center - rotation.TransformDir(center)
            UsdGeom.Xformable(box).AddRotateZOp(opSuffix="placement").Set(yaw_deg)
        translation = box.GetAttribute("xformOp:translate")
        translation.Set(translation.Get() + delta)
        align_box_anchor(box)


def align_box_anchor(box):
    from pxr import Gf, UsdGeom, UsdPhysics

    anchor = box.GetChild("CartonAnchor") or box.GetParent().GetChild("CartonAnchor")
    if anchor and anchor.IsActive():
        joint = UsdPhysics.FixedJoint(anchor)
        world = UsdGeom.XformCache().GetLocalToWorldTransform(box.GetChild("CartonBody"))
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(world.ExtractTranslation()))
        joint.GetLocalRot0Attr().Set(Gf.Quatf(world.ExtractRotationQuat()))


def configure_hinges(box, config_path):
    from pxr import Sdf

    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    low, high, hold = (cfg[k] for k in ("fastBelowDeg", "slowBelowDeg", "holdDeg"))
    if not (0 < low < high < hold <= 180
            and 0 < cfg["slowDegPerSec"] <= cfg["fastDegPerSec"]
            and math.isfinite(cfg["fastDegPerSec"])
            and 0 <= cfg["holdProbability"] <= 1):
        raise ValueError(f"Invalid rebound thresholds, rates or probability in {config_path}")
    for key in ("holdDeg", "holdProbability"):
        box.CreateAttribute("carton:" + key, Sdf.ValueTypeNames.Float).Set(float(cfg[key]))
    damping = box.CreateAttribute("carton:velocityDamping", Sdf.ValueTypeNames.Float)
    if not damping.HasAuthoredValueOpinion():
        damping.Set(.032)
    for name in FLAPS:
        joint = box.GetChild("Hinges").GetChild(name)
        if not joint or joint.GetAttribute("carton:restDeg").Get() is None:
            raise ValueError(f"Missing rebound joint or rest position for {name} in {box.GetPath()}")
        for key in ("fastBelowDeg", "slowBelowDeg", "fastDegPerSec", "slowDegPerSec"):
            joint.CreateAttribute("carton:" + key, Sdf.ValueTypeNames.Float).Set(float(cfg[key]))
