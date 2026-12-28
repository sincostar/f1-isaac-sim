"""Generate the F4 and F2S cartons from the checked-in F5 USD layers."""

import math
import os
from pathlib import Path
import sys


ASSETS = Path(__file__).resolve().parent
THICKNESS = 0.006
MODELS = {
    "F4": ((0.400, 0.300, 0.200), 0.150, 0.150),
    "F2S": ((0.200, 0.200, 0.150), 0.100, 0.098),
}


def resize_mesh(prim, lower, upper):
    from pxr import Gf, UsdGeom

    x0, y0, z0 = lower
    x1, y1, z1 = upper
    mesh = UsdGeom.Mesh(prim)
    mesh.GetPointsAttr().Set([
        Gf.Vec3f(x, y, z)
        for z in (z0, z1)
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    ])
    mesh.GetExtentAttr().Set([Gf.Vec3f(*lower), Gf.Vec3f(*upper)])


def legacy_layer(source):
    """All generated geometry and materials live inside these three variant sets."""
    from pxr import Sdf
    layer = Sdf.Layer.CreateAnonymous("carton.usda")
    layer.TransferContent(source)
    root = layer.GetPrimAtPath("/Carton")
    for key in ("cartonAppearance", "cartonContact", "cartonContents"):
        if key in root.variantSets:
            del root.variantSets[key]
            del root.variantSelections[key]
            root.variantSetNameList.RemoveItemEdits(key)
    return layer


def build_base(source, destination, code, dimensions, outer, inner, thickness=THICKNESS):
    from pxr import Gf, Usd

    layer = legacy_layer(source)
    stage = Usd.Stage.Open(layer)
    carton = stage.GetDefaultPrim()
    carton.SetCustomData({
        "cartonCode": code,
        "dimensionsM": Gf.Vec3d(*dimensions),
        "thicknessM": thickness,
    })

    length, width, height = dimensions
    x, y, z, t = length / 2, width / 2, height / 2, thickness / 2
    body = carton.GetChild("CartonBody")
    body_area = length * width + 2 * (length + width) * height
    body.GetAttribute("physics:mass").Set(round(0.35 * body_area / 0.54, 4))
    panels = {
        "FrontWall": ((x, t, z), (x, t, z)),
        "BackWall": ((x, t, z), (x, width - t, z)),
        "LeftWall": ((t, y, z), (t, y, z)),
        "RightWall": ((t, y, z), (length - t, y, z)),
    }
    bottom = body.GetChild("BottomPanel")
    # Anchor BottomPanel at the carton corner instead of its XY centre so F5/F4/F2S
    # have distinct world matrices and never hit Isaac Sim Fabric's variant-switch cache.
    resize_mesh(bottom, (0.0, 0.0, -t), (length, width, t))
    bottom.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.0, 0.0, t))
    for name, (half_size, center) in panels.items():
        panel = body.GetChild(name)
        resize_mesh(panel, tuple(-v for v in half_size), half_size)
        panel.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*center))

    rim = height + (thickness + 0.0015)
    flaps = {
        "OuterFrontFlap": ((x, -0.0018, rim), (-x, 0), (x, outer), outer, length),
        "OuterBackFlap": ((x, width + 0.0018, rim), (-x, -outer), (x, 0), outer, length),
        "InnerLeftFlap": ((0, y, height), (0, -y), (inner, y), inner, width),
        "InnerRightFlap": ((length, y, height), (-inner, -y), (0, y), inner, width),
    }
    for name, (hinge, lower, upper, depth, span) in flaps.items():
        flap = carton.GetChild(name)
        mass_attr = flap.GetAttribute("physics:mass")
        mass = 0.5 * span * depth
        inertia_ratio = (mass / mass_attr.Get()) * (depth / 0.150) ** 2
        mass_attr.Set(mass)
        flap.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*hinge))
        resize_mesh(flap.GetChild(name + "Panel"), (*lower, 0), (*upper, thickness))

        joint = carton.GetChild("Hinges").GetChild(name)
        joint.GetAttribute("physics:localPos0").Set(Gf.Vec3f(*hinge))
        if name in ("InnerLeftFlap", "InnerRightFlap"):
            joint.GetAttribute("physics:lowerLimit").Set(-25.0)
        drive = "drive:angular:physics:"
        stiffness_attr = joint.GetAttribute(drive + "stiffness")
        damping_attr = joint.GetAttribute(drive + "damping")
        reference_stiffness = stiffness_attr.Get()
        rest = joint.GetAttribute("carton:restDeg").Get()
        stiffness = reference_stiffness * inertia_ratio
        if rest:
            # Balance the panel's gravity moment at 10° with the F5 target of 29°.
            target = joint.GetAttribute(drive + "targetPosition").Get()
            angle = math.radians(rest)
            arm = (depth * math.cos(angle) - thickness * math.sin(angle)) / 2
            stiffness = 9.81 * mass * arm / (target - rest)
        elif code == "custom":
            # The inner hinge can swing below horizontal. Preload only the
            # custom spring to support the panel at zero degrees under gravity.
            joint.GetAttribute(drive + "targetPosition").Set(9.81 * mass * depth / (2 * stiffness))
        stiffness_attr.Set(stiffness)
        damping_attr.Set(
            damping_attr.Get() * math.sqrt(stiffness / reference_stiffness * inertia_ratio)
        )

    if destination is None:
        return layer
    if not layer.Export(str(destination), args={"format": "usdc"}):
        raise RuntimeError(f"Cannot write {destination}")


def build_rebound(source, destination, base_directory):
    from pxr import Sdf

    layer = Sdf.Layer.CreateAnonymous("carton.usda")
    layer.TransferContent(source)
    carton = layer.GetPrimAtPath("/Carton")
    carton.referenceList.prependedItems = [
        Sdf.Reference(f"../{base_directory}/carton.usd", Sdf.Path("/Carton"))
    ]
    carton.attributes["omni:scripting:scripts"].default = [
        Sdf.AssetPath("../carton_rebound/behavior.py")
    ]
    if not layer.Export(str(destination)):
        raise RuntimeError(f"Cannot write {destination}")


def main():
    # The Windows Isaac Sim launcher sets ISAAC_PATH. Use its USD extension
    # without starting Kit when pxr is not already available.
    usd_dlls = None
    if os.name == "nt" and "ISAAC_PATH" in os.environ:
        extensions = Path(os.environ["ISAAC_PATH"]) / "extscache"
        usd = max(extensions.glob("omni.usd.libs-*.cp312"), default=None)
        if usd is not None:
            sys.path.insert(0, str(usd))
            usd_dlls = os.add_dll_directory(str(usd / "bin"))
    try:
        from pxr import Sdf
        if __package__:
            from .build_carton_materials import upgrade_carton
        else:
            from build_carton_materials import upgrade_carton

        source_base = Sdf.Layer.FindOrOpen(str(ASSETS / "carton/carton.usd"))
        source_rebound = Sdf.Layer.FindOrOpen(str(ASSETS / "carton_rebound/carton.usda"))
        for code, (dimensions, outer, inner) in MODELS.items():
            base = ASSETS / ("carton_" + code.lower())
            rebound = base.with_name(base.name + "_rebound")
            base.mkdir(exist_ok=True)
            rebound.mkdir(exist_ok=True)
            layer = build_base(source_base, None, code, dimensions, outer, inner)
            upgrade_carton(base / "carton.usd", layer)
            build_rebound(source_rebound, rebound / "carton.usda", base.name)
    finally:
        if usd_dlls is not None:
            usd_dlls.close()


if __name__ == "__main__":
    main()
