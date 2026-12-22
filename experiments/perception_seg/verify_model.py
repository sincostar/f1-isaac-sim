"""Verify the deployed ONNX with Isaac python.bat and its bundled ORT."""

from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
# Isaac Sim binary distribution uses <root>/kit/python/python.exe.
sim_root = Path(sys.executable).resolve().parents[2]
sys.path.append(str(sim_root / "exts/isaacsim.pip.onnx/pip_prebundle"))
import onnxruntime as ort
from cap.robot.carton_seg import MODEL, features, fit_table, sample_grid, session, unproject


def accuracy():
    totals = defaultdict(lambda: np.zeros((2, 2), np.int64))
    ablations = defaultdict(lambda: np.zeros((2, 2), np.int64))
    counts = defaultdict(int)
    heights = []
    for path in sorted((HERE / "raw").glob("*-head.npz")):
        name, robot, *_ = path.stem.split("-")
        for view in ("head", "left", "right"):
            with np.load(path.with_name(path.name.replace("head", view))) as a:
                limit = 0.07 if robot == "f1" and view != "head" else 0.02
                xyz, z = unproject(a["depth"], a["intr"], a["distortion"], a["tf"], limit)
                if view == "head":
                    plane = fit_table(xyz)
                    heights.append((plane.table_z, plane.support))
                    if name == "train":
                        break
                x = features(a["rgb"], xyz, z, plane.height(xyz))
                pred = session().run(None, {"rgbd": x[None]})[0][0, 0] >= 0
                gt = a["label"][sample_grid(z.shape)]
                counts[name] += 1
                for field, mask in (("all", np.ones_like(gt)), ("valid_depth", x[3] > 0)):
                    hist = np.bincount((2 * gt + pred)[mask], minlength=4)
                    totals[name, field] += hist.reshape(2, 2)
                # Keep depth fixed and perturb the entire held-out RGB image.
                for key, rgb in (
                    ("channel_swap", x[[2, 0, 1]]),
                    ("grayscale", x[:3].mean(0)),
                    ("constant_gray", 0.5),
                ):
                    x[:3] = rgb
                    pred = session().run(None, {"rgbd": x[None]})[0][0, 0] >= 0
                    ablations[key] += np.bincount((2 * gt + pred).ravel(), minlength=4).reshape(2, 2)

    def score(mat):
        diag = np.diag(mat)
        bg, fg = diag / (mat.sum(0) + mat.sum(1) - diag)
        return dict(foreground_iou=fg, background_iou=bg, miou=(fg + bg) / 2)

    result = {k: dict(frames=v) for k, v in counts.items()}
    for (name, field), mat in totals.items():
        result[name][field] = score(mat)
    ablation = {key: score(mat) for key, mat in ablations.items()}
    dz = 1000 * abs(np.array(heights)[:, 0] - 0.722)
    return (
        result,
        ablation,
        dict(
            scenes=len(dz),
            fallbacks=sum(not n for _, n in heights),
            median_error_mm=float(np.median(dz)),
            max_error_mm=float(dz.max()),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parity-only", action="store_true", help="Use retained PyTorch references without raw scenes"
    )
    parser.add_argument(
        "--check-only", action="store_true", help="Do not update the deployment metadata"
    )
    args = parser.parse_args()
    meta_path = MODEL.with_name("carton_seg_meta.json")
    meta = json.loads(meta_path.read_text())
    sess = session()
    with np.load(HERE / "reference.npz") as a:
        examples, reference = a["x"], a["logits"]

    def run(x):
        return sess.run(None, {"rgbd": x[None]})[0]

    diff = float(abs(np.concatenate([run(x) for x in examples]) - reference).max())
    timings = []
    for i in range(250):
        start = time.perf_counter_ns()
        run(examples[i % len(examples)])
        timings.append((time.perf_counter_ns() - start) * 1e-6)
    timing = dict(
        mean_ms=np.mean(timings),
        median_ms=np.median(timings),
        p95_ms=np.percentile(timings, 95),
        frames=len(timings),
    )
    print("ORT", diff, timing, flush=True)
    assert diff < 1e-4 and timing["mean_ms"] < 15
    if args.parity_only:
        return
    metrics, ablation, plane = accuracy()
    print(metrics, plane, flush=True)
    meta.update(
        sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        onnxruntime=ort.__version__,
        provider=sess.get_providers()[0],
        inference=timing,
        max_logit_error=diff,
        comparison_frames=len(examples),
        validation_onnx=metrics,
        ransac=plane,
        rgb_ablation=ablation,
        ablation_frames=sum(m["frames"] for m in metrics.values()),
    )
    assert plane["fallbacks"] == 0 and plane["max_error_mm"] < 1.5
    assert len(metrics) == 3 and sum(m["frames"] for m in metrics.values()) == 297
    assert all(m[key]["miou"] >= 0.94 for m in metrics.values() for key in ("all", "valid_depth"))

    if args.check_only:
        saved = json.loads(meta_path.read_text())
        for field in ("sha256", "validation_onnx", "rgb_ablation", "ransac"):
            assert meta[field] == saved[field], field
    else:
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
