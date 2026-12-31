"""Optional ONNX integration using locally supplied F5 RGB-D frames."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .conftest import serve
from sim2real.config import CAMERAS
from sim2real.model import DATA, Kinematics
from sim2real.perception import Cameras
from sim2real.projection import R_OPTICAL_TO_USD
from sim2real.policy import run_policy
from sim2real.robot import Robot
from sim2real.rpc_client import RPCClient


def recording_files(folder=None):
    local = DATA / "replay/f5"
    meta = json.loads((local / "replay.json").read_text(encoding="utf8"))
    images = meta["obs"]
    names = [obs[key] for obs in images.values() for key in ("rgb", "depth")]
    if folder is None:
        # Older lab machines may already have the six frames in this directory.
        legacy = DATA.parents[1] / "f1_ros2_deploy/tests/replay/f5"
        folder = local
        if not all((local / n).is_file() for n in names) and legacy.is_dir():
            folder = legacy
    missing = [name for name in names if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing local F5 RGB-D frames for run {meta['run']} in {folder}: "
            + ", ".join(missing)
            + ". Git includes replay.json only. Supply the recording with --frames-dir DIR "
            "or run pytest sim2real/tests without recorded frames."
        )
    return folder, images


def recording(site, folder, images):
    sim = Kinematics()
    simulated = sim.fk(sim.q)
    actual = site.model.fk(site.model.q, camera=True)
    buffers = {}
    for name, short in CAMERAS.items():
        cal = site.cal["cameras"][name]
        sensor = sim.data["cameras"][short]
        optical = simulated[sensor["parent"]] @ sensor["local"] @ R_OPTICAL_TO_USD
        cal["T_mount_from_color"] = (np.linalg.inv(actual[cal["mount_frame"]]) @ optical).tolist()
        fx, fy, cx, cy = sensor["intr"]
        rgbd = images[short]
        z = np.load(folder / rgbd["depth"], allow_pickle=False).astype("<f4")
        valid = np.isfinite(z) & (z > 0)
        z[~valid] = np.nan
        for k in ("color", "depth"):
            cal[k].update(
                width=z.shape[1],
                height=z.shape[0],
                intrinsics=dict(fx=fx, fy=fy, cx=cx - 0.5, cy=cy - 0.5),
            )
        buffers[name] = dict(
            color=(folder / rgbd["rgb"]).read_bytes(),
            depth=z.tobytes(),
            valid_mask=valid.astype("u1").tobytes(),
        )

    def replace(meta, chunks):
        for i, buf in enumerate(meta["buffers"]):
            name, kind = buf["camera"], buf["kind"]
            raw = chunks[i] = buffers[name][kind]
            cam = meta["cameras"][name]
            geometry = cam["calibration"]["color"]
            w, h = geometry["width"], geometry["height"]
            buf.update(
                width=w, height=h, byte_length=len(raw), sha256=hashlib.sha256(raw).hexdigest()
            )
            if kind == "valid_mask":
                valid = raw.count(1)
                info = cam["depth_info"]
                info.update(width=w, height=h, step=2 * w)
                info["pixel_counts"].update(total=w * h, valid=valid, zero=w * h - valid)
            else:
                cam[kind].update(width=w, height=h)

    site.picture = replace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", nargs="?", choices=("standard", "stabilized"))
    parser.add_argument("--frames-dir", type=Path, help="Directory with the six F5 RGB-D files")
    args = parser.parse_args(argv)
    try:
        folder, images = recording_files(args.frames_dir)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    with serve() as site, RPCClient(site.url) as client:
        recording(site, folder, images)
        events = []
        robot = Robot(client, site.cfg, emit=events.append)
        robot.verify()
        visual = Cameras(robot).localize()
        print("F5", visual.dimensions, visual.center, visual.table_z, flush=True)
        np.testing.assert_allclose(visual.dimensions, [0.4, 0.3, 0.3], atol=0.02)
        if args.policy:
            policy = args.policy
            result = run_policy(robot, visual, policy)
            print(
                policy,
                "policy result",
                result,
                "waypoints",
                sum(e.get("event") == "shadow" for e in events),
            )
            print("Last attempt", str([e for e in events if "action" in e][-1])[:400])
            assert result and any(e.get("event") == "shadow" for e in events)
        assert all(p == "observations/snapshot" for m, p, _ in site.log if m == "POST")


if __name__ == "__main__":
    main()
