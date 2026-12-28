"""Check the published asset and policy snapshot without starting Kit."""

import argparse
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "policies/SHA256SUMS"


def verify_files():
    errors = []
    entries = MANIFEST.read_text(encoding="utf-8").splitlines()
    for entry in entries:
        digest, name = entry.split("  ", 1)
        path = ROOT / name
        sha = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(chunk)
        except OSError as exc:
            errors.append(str(exc))
            continue
        if sha.hexdigest() != digest:
            errors.append(f"SHA-256 mismatch: {name}")
    if not entries or errors:
        raise SystemExit("\n".join(errors) or "Empty manifest")
    print(f"Verified {len(entries)} files.")


def verify_cartons():
    """Check all authored variant combinations without starting PhysX."""
    from itertools import product
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

    variants = {
        "cartonAppearance": ("legacy_plain", "kraft_clean", "kraft_tape_slit",
                             "clear_tape_glare", "heavy_stickers", "dusty_worn",
                             "stress_adversarial"),
        "cartonContact": ("legacy_contact", "tape_tabs", "warped_flaps", "tabs_and_warp"),
        "cartonContents": ("empty", "foam_and_wrap", "kraft_insert"),
    }
    for folder, dimensions in (("carton", (400, 300, 300)), ("carton_f4", (400, 300, 200)),
                               ("carton_f2s", (200, 200, 150))):
        base = ROOT / "asset" / folder
        files = set((base / "textures").rglob("*.png"))
        for path in (base / "carton.usd", base.with_name(folder + "_rebound") / "carton.usda"):
            _, deps, missing = UsdUtils.ComputeAllDependencies(str(path))
            textures = {Path(p).resolve() for p in deps if p.endswith(".png")}
            if missing or textures != files or len(files) != 28:
                raise SystemExit(f"{path}: missing {missing}, unexpected textures {files ^ textures}")
            stage = Usd.Stage.Open(str(path))
            stage.SetEditTarget(stage.GetSessionLayer())
            root = stage.GetDefaultPrim()
            if str(root.GetPath()) != "/Carton" or UsdGeom.GetStageMetersPerUnit(stage) != 1:
                raise SystemExit(f"{path}: expected metre-scale /Carton")
            body = root.GetChild("CartonBody")
            extent = UsdGeom.Mesh(body.GetChild("BottomPanel")).GetExtentAttr().Get()
            size = tuple(round(v * 1000) for v in (extent[1] - extent[0]))
            wall = UsdGeom.Mesh(body.GetChild("FrontWall")).GetExtentAttr().Get()
            if size != (*dimensions[:2], 6) or round((wall[1] - wall[0])[2] * 1000) != dimensions[2]:
                raise SystemExit(f"{path}: panel dimensions changed")
            joints = [p for p in root.GetChild("Hinges").GetChildren()
                      if p.IsA(UsdPhysics.RevoluteJoint)]
            if len(joints) != 4:
                raise SystemExit(f"{path}: expected four revolute hinges")
            for key, options in variants.items():
                group = root.GetVariantSet(key)
                if set(group.GetVariantNames()) != set(options) or group.GetVariantSelection() != options[0]:
                    raise SystemExit(f"{path}: {key} options or default changed")
            count = 0
            for selection in product(*variants.values()):
                for key, value in zip(variants, selection):
                    group = root.GetVariantSet(key)
                    if group.GetVariantSelection() != value:
                        group.SetVariantSelection(value)
                    if group.GetVariantSelection() != value:
                        raise SystemExit(f"{path}: could not select {key}={value}")
                packed = bool(body.GetChild("Contents"))
                if packed != (selection[-1] != "empty") or stage.GetCompositionErrors():
                    raise SystemExit(f"{path}: failed to compose {selection}")
                count += 1
            print(f"{path.relative_to(ROOT)}: {count} combinations, {len(textures)} textures.")


def verify_usd():
    """Resolve references in all variants using the Isaac Sim USD libraries."""
    sys.path.insert(0, str(ROOT))
    from cap.environment.cartons import DEFAULT_CARTON, MODELS
    from cap.robot.profiles import PROFILES

    dlls = None
    if os.name == "nt" and "ISAAC_PATH" in os.environ:
        cache = Path(os.environ["ISAAC_PATH"]) / "extscache"
        libs = max(cache.glob("omni.usd.libs-*.cp312"), default=None)
        if libs:
            sys.path.insert(0, str(libs))
            dlls = os.add_dll_directory(str(libs / "bin"))
    try:
        from pxr import Usd, UsdUtils

        verify_cartons()
        for profile in PROFILES.values():
            path = str(profile.stage_path)
            layers, assets, missing = UsdUtils.ComputeAllDependencies(path)
            if missing:
                raise SystemExit(f"{path}: unresolved dependencies {missing}")
            stage = Usd.Stage.Open(path)
            stage.SetEditTarget(stage.GetSessionLayer())
            variants = stage.GetPrimAtPath(profile.box_path).GetVariantSet("cartonModel")
            if set(variants.GetVariantNames()) != set(MODELS):
                raise SystemExit(f"{path}: carton variants do not match launcher")
            if variants.GetVariantSelection() != DEFAULT_CARTON:
                raise SystemExit(f"{path}: unexpected default carton")
            for name in MODELS:
                if not variants.SetVariantSelection(name):
                    raise SystemExit(f"{path}: failed to select {name}")
                for prim in (profile.robot_root, profile.box_path + "/CartonBody"):
                    if not stage.GetPrimAtPath(prim):
                        raise SystemExit(f"{path}: {name} missing {prim}")
            print(f"{profile.display_name}: {len(layers)} layers, "
                  f"{len(assets)} assets, {len(MODELS)} variants.")
    finally:
        if dlls:
            dlls.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", action="store_true", help="Also open both workcells with OpenUSD")
    if parser.parse_args().usd:
        verify_usd()
    verify_files()
