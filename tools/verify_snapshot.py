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
