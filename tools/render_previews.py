"""Render the repository's USD assets with Isaac Sim 6.2, without moving the robot."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cap.robot.profiles import PROFILES

OUTPUT = ROOT / "docs/previews"
CARTONS = ("f5", "f4", "f2s")


def studio(stage):
    from pxr import Gf, UsdGeom, UsdLux

    floor = UsdGeom.Cube.Define(stage, "/Studio/Floor")
    floor.CreateSizeAttr(1)
    floor.AddTranslateOp().Set((0, 0, -.051))
    floor.AddScaleOp().Set((320, 320, .1))
    floor.CreateDisplayColorAttr([(0.145, 0.205, 0.27)])
    sky = UsdLux.DomeLight.Define(stage, "/Studio/Sky")
    sky.CreateIntensityAttr(255)
    sky.CreateColorAttr((.88, .93, 1.))
    for name, eye, power, size, color in [
        ("Key", (3.5, 3.2, 5), 1700, 3.5, (1., .94, .86)),
        ("Fill", (-3, 1, 3), 850, 3, (.78, .88, 1.)),
        ("Rim", (0, -3, 4), 1350, 2, (.9, .95, 1.)),
    ]:
        lamp = UsdLux.RectLight.Define(stage, "/Studio/" + name)
        lamp.CreateWidthAttr(size)
        lamp.CreateHeightAttr(size)
        lamp.CreateColorAttr(color)
        lamp.CreateIntensityAttr(power)
        lamp.AddTransformOp().Set(look_at(eye, (.68, 0, .6)))


def look_at(eye, target):
    from pxr import Gf
    return Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d.ZAxis()).GetInverse()


def capture(stage, name, eye, target, width, draft):
    import numpy as np
    import omni.replicator.core as rep
    from PIL import Image
    from pxr import Gf, UsdGeom

    camera = UsdGeom.Camera.Define(stage, "/Studio/View")
    camera.MakeMatrixXform().Set(look_at(eye, target))
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100))
    camera.CreateHorizontalApertureAttr(36)
    camera.CreateFocalLengthAttr(36 * (Gf.Vec3d(*eye) - Gf.Vec3d(*target)).GetLength() / width)
    size = (720, 576) if draft else (1800, 1440)
    product = rep.create.render_product(str(camera.GetPath()), size)
    reader = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    reader.attach(product)
    try:
        for frames in (4, 6 if draft else 32):
            rep.orchestrator.step(rt_subframes=frames, delta_time=0., wait_for_render=True)
        image = np.asarray(reader.get_data())[..., :3].copy()
        if image.shape[:2] != size[::-1] or image.std() < 5:
            raise ValueError(f"Bad render for {name}")
        out = Image.fromarray(image)
        if not draft:
            out = out.resize((1500, 1200), Image.Resampling.LANCZOS)
        out.save(OUTPUT / f"{name}.jpg", quality=94, subsampling=0, optimize=True)
        print("Rendered", name, flush=True)
    finally:
        reader.detach(product)
        product.destroy()


def render(app, args):
    import omni.usd
    from pxr import UsdGeom

    ctx = omni.usd.get_context()
    for robot, profile in PROFILES.items():
        if not ctx.open_stage(profile.stage_path.as_posix()):
            raise RuntimeError(profile.stage_path)
        stage = ctx.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        root = profile.workcell_root
        box = stage.GetPrimAtPath(profile.box_path)
        variants = box.GetVariantSet("cartonModel")
        stage.GetPrimAtPath(root + "/Workcell/Environment").SetActive(False)
        studio(stage)
        for name in (robot, *(f"{robot}_{c}" for c in CARTONS), *(CARTONS if robot == "f1" else ())):
            if args.only and name not in args.only:
                continue
            carton = name.split("_")[-1] if name != robot else "f5"
            if not variants.SetVariantSelection(carton + "_rebound"):
                raise ValueError(carton)
            box.GetAttribute("omni:scripting:scripts").Set([])
            for path, show in [
                (root + "/Robot", name not in CARTONS),
                (root + "/Workcell/Worktable", "_" in name),
                (profile.box_path, name != robot),
            ]:
                prim = UsdGeom.Imageable(stage.GetPrimAtPath(path))
                prim.CreateVisibilityAttr().Set("inherited" if show else "invisible")
            floor = stage.GetPrimAtPath("/Studio/Floor").GetAttribute("xformOp:translate")
            floor.Set((0, 0, .6719 if name in CARTONS else -.051))
            if name in CARTONS:
                center = (.68, .24, {"f5": .865, "f4": .821, "f2s": .796}[name])
                eye = (1.82, -1.49, 1.96)
                width = .76
            elif name == robot:
                center = (.68, -.37, .79 if robot == "f1" else .90)
                eye = (2.67, 4.55, 2.5)
                width = 2.38 if robot == "f1" else 2.65
            else:
                center = (.64, -.03, .68 if robot == "f1" else .715)
                eye = (5.25, 2.68, 2.90)
                width = 3.05
            for _ in range(6):
                app.update()
            capture(stage, name, eye, center, width, args.draft)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    names = [*PROFILES, *CARTONS, *(f"{r}_{c}" for r in PROFILES for c in CARTONS)]
    parser.add_argument("--only", nargs="+", choices=names)
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    from isaacsim import SimulationApp

    if args.draft:
        OUTPUT = ROOT / "runs/preview-drafts"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    app = SimulationApp({"headless": True, "disable_viewport_updates": True,
                         "multi_gpu": False, "renderer": "PathTracing",
                         "samples_per_pixel_per_frame": 2, "max_bounces": 4})
    code = 1
    try:
        render(app, args)
        code = 0
    finally:
        app.close(exit_code=code)
