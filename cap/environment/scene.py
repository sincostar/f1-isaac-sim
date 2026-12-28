"""Open the Isaac stage and apply the selected carton to the session layer."""
import json
import math
from pathlib import Path

from .cartons import is_rebound_carton
from .feedback import FLAPS

from ..robot.profiles import get_profile

_G2 = get_profile("g2")
ROOT, BOX, STAGE = _G2.workcell_root, _G2.box_path, _G2.stage_path
REBOUND_CONFIG = Path(__file__).with_name("rebound.json")


CARTON_APPEARANCES = (
    "legacy_plain", "kraft_clean", "kraft_tape_slit", "clear_tape_glare",
    "heavy_stickers", "dusty_worn", "stress_adversarial",
)
CARTON_CONTACTS = ("legacy_contact", "tape_tabs", "warped_flaps", "tabs_and_warp")
CARTON_CONTENTS = ("empty", "foam_and_wrap", "kraft_insert")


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


def load_scene(ctx, carton, config_path=REBOUND_CONFIG, box_offset=(0.0, 0.0, 0.0), profile=None,
               visual_stress="none", carton_physics="fixed", table_friction=.35,
               carton_mass_scale=1., box_yaw_deg=0., carton_appearance="legacy_plain",
               carton_contact="legacy_contact", carton_contents="empty"):
    if visual_stress != "none" and carton_appearance != "legacy_plain":
        raise ValueError("--visual-stress requires --carton-appearance legacy_plain")
    profile = profile or _G2
    if not ctx.open_stage(profile.stage_path.as_posix()):
        raise RuntimeError(f"Cannot open {profile.stage_path}")
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    box_prim = stage.GetPrimAtPath(profile.box_path)
    variant = box_prim.GetVariantSet("cartonModel")
    if carton not in variant.GetVariantNames() or not variant.SetVariantSelection(
        carton
    ):
        raise ValueError(f"Unknown carton variant: {carton}")
    for key, value in (("cartonAppearance", carton_appearance),
                       ("cartonContact", carton_contact),
                       ("cartonContents", carton_contents)):
        choices = box_prim.GetVariantSet(key)
        if value not in choices.GetVariantNames() or not choices.SetVariantSelection(value):
            raise ValueError(f"Unknown {key} {value!r} for {carton}")
    if is_rebound_carton(carton):
        # The standalone loop drives the same behavior at its explicit physics tick.
        box_prim.GetAttribute("omni:scripting:scripts").Set([])
        configure_hinges(box_prim, config_path)
    if carton_physics == "free":
        configure_free(stage, profile, box_prim, table_friction, carton_mass_scale)
    elif carton_physics != "fixed":
        raise ValueError(carton_physics)
    apply_box_offset(box_prim, box_offset, box_yaw_deg)
    if visual_stress != "none":
        set_appearance(stage, profile, *VISUAL_STRESS[visual_stress])
    if stage.GetCompositionErrors():
        raise RuntimeError(str(stage.GetCompositionErrors()))
    return stage


def footprint(box):
    # Wall and hinge offsets differ. Use the bottom mesh for the footprint.
    from pxr import UsdGeom
    bottom = box.GetChild("CartonBody").GetChild("BottomPanel")
    bounds = UsdGeom.Mesh(bottom).GetExtentAttr().Get()
    return tuple(float(v) for v in (bounds[1] - bounds[0])[:2])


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
    table = stage.GetPrimAtPath(profile.workcell_root + "/Workcell/Worktable/TableTop")
    material = UsdShade.Material.Define(stage, table.GetPath().AppendChild("SlidingContact"))
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction * .85)
    api.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("min")
    UsdShade.MaterialBindingAPI.Apply(table).Bind(
        material, UsdShade.Tokens.strongerThanDescendants, "physics")


def apply_box_offset(box, offset, yaw_deg=0.):
    """Place the footprint center in the session layer, preserving fixed joint alignment."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    dx, dy, dz = offset
    if not all(math.isfinite(v) for v in (dx, dy, yaw_deg)) or dz != 0:
        raise ValueError("Expected a finite horizontal carton pose")
    if dx == dy == yaw_deg == 0:
        return
    stage = box.GetStage()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        delta = Gf.Vec3d(dx, dy, 0)
        if yaw_deg:
            center = Gf.Vec3d(*footprint(box), 0) * .5
            rotation = Gf.Rotation(Gf.Vec3d.ZAxis(), yaw_deg)
            delta += center - rotation.TransformDir(center)
            UsdGeom.Xformable(box).AddRotateZOp(opSuffix="placement").Set(yaw_deg)
        translation = box.GetAttribute("xformOp:translate")
        translation.Set(translation.Get() + delta)
        anchor = box.GetChild("CartonAnchor")
        if not anchor:
            anchor = box.GetParent().GetChild("CartonAnchor")
        if anchor and anchor.IsActive():
            joint = UsdPhysics.FixedJoint(anchor)
            world = UsdGeom.XformCache().GetLocalToWorldTransform(box)
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(world.ExtractTranslation()))
            joint.GetLocalRot0Attr().Set(Gf.Quatf(world.ExtractRotationQuat()))


def configure_hinges(box, config_path):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    low, high, hold = (cfg[k] for k in ("fastBelowDeg", "slowBelowDeg", "holdDeg"))
    if not (0 < low < high < hold <= 180
            and 0 < cfg["slowDegPerSec"] <= cfg["fastDegPerSec"]
            and math.isfinite(cfg["fastDegPerSec"])
            and 0 <= cfg["holdProbability"] <= 1):
        raise ValueError(f"Invalid rebound thresholds, rates or probability in {config_path}")
    for key in ("holdDeg", "holdProbability"):
        box.GetAttribute("carton:" + key).Set(float(cfg[key]))
    for name in FLAPS:
        joint = box.GetChild("Hinges").GetChild(name)
        for key in ("fastBelowDeg", "slowBelowDeg", "fastDegPerSec", "slowDegPerSec"):
            joint.GetAttribute("carton:" + key).Set(float(cfg[key]))
