"""Collect Isaac Sim 6.2 RGB-D scenes and train CartonSegNet.

Run `python.bat tools/train_carton_seg.py collect --report <scratch>` with
Isaac Sim. Run `montage` and inspect the labels, then run `prepare` and `train`.
For training, use Python 3.12 with CUDA PyTorch, ONNX and ONNX Runtime. Isaac
Sim's python.bat can select that interpreter through PYTHONEXE. Run collection
separately so Kit releases its GPU memory before training.

To reproduce the expanded dataset, collect with the default poses and
--arm-samples experiments/perception_seg/arm_samples.json, then repeat with
--recipes 0 7 8 1 3 2 9 --extra-poses 20 and the same arm library. Existing
scenes are retained. Run prepare again after appending any new scenes.

Run train with --cache <prepared directory> to train both branches and
export the selected model. To resume after the base fit, use --base-checkpoint
<best.pt>. The export stage needs only the cache and the saved weights
(--checkpoint <ft24.pt> --gate-checkpoint <aux_28.pt>).
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cap.environment.sensor_noise import SENSOR_PROFILES, SensorModel
from cap.robot.carton_seg import H, W, features, fit_table, sample_grid, unproject
from cap.robot.flap_vision import FLAPS

VIEWS = ("head", "left", "right")
CARTONS = ("f5_rebound", "f4_rebound", "f2s_rebound")
RECIPES = (
    ("legacy_plain", "legacy_contact", "empty", "legacy", "none"),
    ("kraft_clean", "legacy_contact", "foam_and_wrap", "random", "none"),
    ("kraft_tape_slit", "tabs_and_warp", "kraft_insert", "lab_overhead", "none"),
    ("clear_tape_glare", "tabs_and_warp", "foam_and_wrap", "grazing_glare", "none"),
    ("heavy_stickers", "tabs_and_warp", "kraft_insert", "low_light_shadow", "none"),
    ("dusty_worn", "legacy_contact", "foam_and_wrap", "low_light_shadow", "none"),
    ("stress_adversarial", "tabs_and_warp", "kraft_insert", "grazing_glare", "none"),
    ("legacy_plain", "legacy_contact", "empty", "legacy", "white_carton_brown_table"),
    ("legacy_plain", "legacy_contact", "empty", "legacy", "blue_carton_wood_table"),
    ("clear_tape_glare", "tabs_and_warp", "kraft_insert", "random", "none"),
    ("stress_adversarial", "tabs_and_warp", "empty", "lab_overhead", "none"),
    ("heavy_stickers", "legacy_contact", "foam_and_wrap", "random", "none"),
)
# Measured arm joint positions from the repository's perception experiment.
# Each pair is left/right in radians, in the profile's joint order.
ARM_POSES = {
    "f1": (
        ((-1.4608, .6523, .9614, 2.3540, -.6145, -.6332, -1.1289),
         (1.4213, .8436, -.8956, 2.1484, -.0357, -.8730, 1.3980)),
        ((-1.8533, .5979, 1.4163, 2.3211, -.5253, -.3436, -1.1772),
         (.3873, 1.2234, -.5892, .8591, .5488, -.3638, .6279)),
        ((-1.3800, .3682, 1.6027, 2.0675, 1.2495, -.5976, -.2465),
         (.4371, 1.2229, -.5918, .8637, .5487, -.3615, .7208)),
        ((-1.4315, .4578, 1.6151, 2.0610, 1.2146, -.5470, -.2139),
         (.3347, .3144, -.5816, 1.4429, -.5562, -.0931, -.9688)),
        ((-1.4020, 1.1915, 1.5483, 2.0595, -1.2117, -.1790, -1.1541),
         (.2859, 1.1169, -.6851, .8507, .5740, -.2241, .4788)),
    ),
    "g2": (
        ((2.5316, -.5637, -2.7489, -2.3903, -1.0228, -.6921, -.9503),
         (-2.3777, -1.2309, 2.4640, -2.4086, .6397, -.0130, .5493)),
        ((2.5318, -.5637, -2.7487, -2.3903, -1.0221, -.6914, -.9507),
         (-2.8035, 1.2624, 2.8231, -.1202, 1.6780, -.7249, 1.0799)),
        ((1.3226, 1.2589, -1.4998, -1.9251, -1.7333, .4459, -.6029),
         (-1.1110, 1.2998, 1.5729, -1.8181, 1.6349, .5969, .9365)),
        ((1.3043, -1.1611, -1.6383, -1.9941, -.2652, -.3843, -1.2205),
         (-.4905, -1.3501, 1.4429, -.9243, .0026, -.5849, 1.3145)),
        ((1.3039, -1.1619, -1.6366, -1.9934, -.2643, -.3828, -1.2211),
         (-.0015, -1.2453, .5278, -1.0186, 2.7486, .5103, -1.1963)),
    ),
}


def label_ids(mapping, box_path):
    structure = tuple(f"{box_path}/{part}/" for part in ("CartonBody", *FLAPS))
    prefix = box_path + "/"
    packing = [int(key) for key, path in mapping.items()
               if path.startswith(prefix) and "Contents" in path[len(prefix):].split("/")]
    carton = [int(key) for key, path in mapping.items()
              if path.startswith(structure) and int(key) not in packing]
    return carton, packing


def render_group(app, args, robot_name, carton, recipe_index, group_seed):
    import carb
    import omni.replicator.core as rep
    from scipy.spatial.transform import Rotation

    from cap.environment.cameras import CameraRecorder
    from cap.environment.runtime import Workcell
    from cap.environment.scene import apply_lighting
    from cap.robot.profiles import get_profile

    appearance, contact, contents, light, stress = RECIPES[recipe_index]
    domain = "standard" if recipe_index == 0 else stress if stress != "none" else "realistic"
    scenes = []
    for split, count in (("val", args.val_poses), ("train", args.train_poses + args.extra_poses)):
        directory = args.data / "raw" / f"{split}-{robot_name}-{carton}-{recipe_index:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        frame_seed = group_seed + 100_000 * (split == "val")
        for i in range(count):
            path = directory / f"{i:03d}.npz"
            if not path.is_file():
                scenes.append((split, frame_seed, i, path))
    if not scenes:
        return
    profile = get_profile(robot_name)
    workcell = Workcell(app, lambda state: None, 85, profile=profile)
    workcell.reset(carton, carton_seed=f"{args.seed}/{group_seed}",
                   carton_appearance=appearance, carton_contact=contact,
                   carton_contents=contents, lighting=light, lighting_seed=group_seed,
                   visual_stress=stress)
    recorder = CameraRecorder(workcell.ctx.get_stage(), args.data, group_seed, profile)
    robot = workcell.robot
    carton_view = workcell.carton.box
    ready = robot.robot.get_dof_positions().copy()
    root = carton_view.get_root_transforms().copy()
    rows = np.array([0], dtype=np.uint32)
    samples = args.arm_samples
    settings = carb.settings.get_settings()
    play = "/app/player/playSimulations"
    previous = settings.get_as_bool(play)
    annotators = {}
    try:
        for name in VIEWS:
            annotator = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation", device="cpu")
            annotator.attach(recorder.streams[name][0])
            annotators[name] = annotator
        settings.set_bool(play, False)
        print("Collecting", robot_name, carton, recipe_index, len(scenes), flush=True)
        active_split = None
        for split, frame_seed, i, path in scenes:
            first = active_split != split
            if first and light != "legacy":
                stage = workcell.ctx.get_stage()
                lights = stage.GetPrimAtPath(profile.workcell_root + "/Workcell/Lighting")
                for child in list(lights.GetChildren()):
                    if child.GetName().startswith("Strip") or child.GetName() == "CeilingBounce":
                        stage.RemovePrim(child.GetPath())
                apply_lighting(stage, profile, light, frame_seed)
            active_split = split
            # Give each pose an independent seed so interrupted runs can resume.
            pose_rng = np.random.default_rng([frame_seed, i])
            nominal = split == "val" and i == 0
            pose = root.copy()
            yaw = 0. if nominal else pose_rng.uniform(-20, 20)
            if not nominal:
                pose[0, :2] += pose_rng.uniform(-.055, .055, 2)
            pose[0, 3:] = (Rotation.from_rotvec([0, 0, np.deg2rad(yaw)])
                           * Rotation.from_quat(root[0, 3:])).as_quat()
            carton_view.set_root_transforms(pose, rows)

            closed = i % (2 if domain != "realistic" else 5) == 0
            q = carton_view.get_dof_positions().copy()
            angles = np.r_[pose_rng.uniform(7, 12, 2), 0., 0.]
            if closed and nominal:
                angles[:2] = 10.
            if not closed:
                angles[:2] = pose_rng.uniform(30, 160, 2)
                if i % 4 != 1:
                    angles[:2] = pose_rng.uniform(100, 160, 2)
                    angles[2:] = pose_rng.uniform(10, 150, 2)
            extra = split == "train" and i >= args.train_poses
            if extra:
                # Extra arm-close views deliberately expose both the interior
                # and the thin rear panel behind nearly horizontal inner flaps.
                closed = False
                angles[:2] = pose_rng.uniform(85, 160, 2)
                angles[2:] = pose_rng.uniform(60, 150, 2)
                if i % 3 == 0:
                    angles[:2] = pose_rng.uniform(35, 90, 2)
                    angles[2:] = 0.
            q[0, workcell.carton.flap_idx] = np.deg2rad(angles)
            carton_view.set_dof_positions(q, rows)

            joints = ready.copy()
            if extra or (not nominal and i % 5 != 0):
                measured = samples[robot_name][pose_rng.integers(len(samples[robot_name]))]
                for side, indices in robot.arm.items():
                    joints[0, indices] = np.clip(measured[side] + pose_rng.normal(0, .05, len(indices)),
                                                 *robot.limits[indices].T)
            robot.robot.set_dof_positions(joints, rows)
            workcell.view.update_articulations_kinematic()
            workcell.physx.update_transformations(True, True, False)
            rep.orchestrator.step(rt_subframes=8 if first else 3, delta_time=0.,
                                  pause_timeline=False, wait_for_render=True)
            links = robot.robot.get_link_transforms()[0]
            frame = dict(domain=domain, split=split, contents=contents, closed=closed,
                         robot=robot_name, carton=carton, appearance=appearance, lighting=light,
                         contact=contact, yaw=yaw, angles=angles, frame_seed=frame_seed, tick=i)
            for name, annotator in annotators.items():
                _, rgb_reader, depth_reader, _ = recorder.streams[name]
                data = annotator.get_data()
                structure, packing = label_ids(data["info"]["idToLabels"], profile.box_path)
                ids = np.asarray(data["data"]).squeeze()
                rgb = rgb_reader.get_data()[..., :3]
                depth = depth_reader.get_data().squeeze()
                if ids.shape != depth.shape or depth.shape != rgb.shape[:2] or not ids.size:
                    raise RuntimeError(f"Unsynchronized annotations for {path.name}/{name}")
                mask = np.isin(ids, structure)
                if name == "head" and not mask.any():
                    raise RuntimeError(f"Head annotation contains no carton at {path}")
                intr, distortion, tf = recorder.calibration(name, robot, links)
                frame.update({name + key: value for key, value in dict(
                    rgb=rgb, z=depth, mask=mask, packing=np.isin(ids, packing),
                    intr=intr, dist=distortion, tf=tf,
                    limit=.02 if name == "head" else profile.wrist_min_depth_m,
                ).items()})
            temporary = path.with_suffix(".tmp.npz")
            np.savez(temporary, **frame)
            temporary.replace(path)
    finally:
        for name, annotator in annotators.items():
            annotator.detach(recorder.streams[name][0])
        settings.set_bool(play, previous)
        recorder.close(app)
        workcell.close()


def collect(args):
    from isaacsim import SimulationApp

    args.arm_samples = (json.loads(args.arm_samples.read_text(encoding="utf-8")) if args.arm_samples
                        else {robot: [dict(zip("lr", pose)) for pose in poses]
                              for robot, poses in ARM_POSES.items()})
    app = SimulationApp(dict(headless=True, width=800, height=540, multi_gpu=False, sync_loads=False))
    try:
        for j, carton in enumerate(CARTONS):
            for k, robot in enumerate(("f1", "g2")):
                for recipe in args.recipes:
                    if robot in args.robots:
                        seed = args.seed + 1000*j + 100*k + recipe
                        render_group(app, args, robot, carton, recipe, seed)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


def montage(args):
    from PIL import Image, ImageDraw

    samples = {}
    for path in sorted((args.data / "raw").glob("val-*/*.npz")):
        with np.load(path) as frame:
            robot = str(frame["robot"])
            contents = str(frame["contents"])
            if bool(frame["closed"]):
                if contents != "empty" or str(frame["domain"]) != "standard":
                    continue
                contents = "closed"
            elif contents == "empty":
                continue
            group = robot, contents
            if group in samples:
                continue
            for name in VIEWS:
                packing = frame[name+"packing"]
                if contents != "closed" and packing.sum() < 150:
                    continue
                rgb, z, gt = (frame[name+key] for key in ("rgb", "z", "mask"))
                if (packing & gt).any():
                    raise ValueError(f"Carton and packing overlap in {path}/{name}")
                finite = np.isfinite(z) & (z > 0) & (z < 2.)
                depth = np.where(finite, 255 * (1 - np.clip(z, 0, 2.) / 2), 0).astype(np.uint8)
                overlay = rgb.copy()
                overlay[gt] = .45*rgb[gt] + .55*np.array([0, 240, 160])
                overlay[packing] = .45*rgb[packing] + .55*np.array([255, 140, 0])
                panels = [Image.fromarray(a).convert("RGB").resize((384, 240))
                          for a in (rgb, depth, overlay)]
                samples[group] = name, str(frame["carton"]), panels
                break
    expected = {(robot, packing) for robot in args.robots
                for packing in ("closed", "foam_and_wrap", "kraft_insert")}
    if not expected.issubset(samples):
        raise ValueError(f"Missing visible ground-truth samples: {sorted(expected - samples.keys())}")
    output = Image.new("RGB", (1152, len(samples)*266+32), "#131c25")
    draw = ImageDraw.Draw(output)
    for i, caption in enumerate(("RGB", "Optical Z (near is bright)",
                                 "Carton in green, excluded packing in orange")):
        draw.text((10+i*384, 9), caption, fill="white")
    for idx, ((robot, packing), (view, carton, panels)) in enumerate(sorted(samples.items())):
        y = 32 + idx*266
        draw.text((10, y+5), f"{robot.upper()}   {carton}   {view}   {packing}", fill="white")
        for i, panel in enumerate(panels):
            output.paste(panel, (i*384, y+26))
    output.save(args.report / "gt_mask_samples.png")


def _training_dropout(rgb, z, rng):
    """Apply a bright rectangular dropout at native resolution."""
    h, w = z.shape
    dh, dw = max(1, h//14), max(1, w//10)
    v, u = rng.integers(h-dh), rng.integers(w-dw)
    area = np.s_[v:v+dh, u:u+dw]
    rgb, z = rgb.copy(), z.copy()
    rgb[area] = rng.integers(210, 256)
    z[area] = 0
    return rgb, z


def _prepare_scene(path, cache, preprocessing_hash, seed):
    destination = cache / f"{path.parent.name}-{path.stem}.npy"
    if destination.exists():
        return
    with np.load(path) as frame:
        tick, episode = int(frame["tick"]), int(frame["frame_seed"])
        train = str(frame["split"]) == "train"
        rng = np.random.default_rng([seed, episode, tick])
        inputs = []
        for sensor_name in SENSOR_PROFILES:
            sensor = SensorModel(sensor_name, seed, episode)
            for name in VIEWS:
                rgb, depth, intr, dist, tf, gt, packing, limit = (
                    frame[name+k] for k in ("rgb", "z", "intr", "dist", "tf", "mask", "packing", "limit")
                )
                rgb, depth = sensor.apply(name, rgb, depth, tick)
                if train and sensor_name != "none" and rng.random() < .10:
                    rgb, depth = _training_dropout(rgb, depth, rng)
                xyz, z = unproject(depth, intr, dist, tf, float(limit))
                if name == "head":
                    plane = fit_table(xyz)
                height = plane.height(xyz)
                grid = sample_grid(z.shape)
                inputs.append(np.concatenate((features(rgb, xyz, z, height),
                                              gt[grid][None], packing[grid][None])))
        meta = dict(profiles=SENSOR_PROFILES, domain=str(frame["domain"]), closed=bool(frame["closed"]),
                    contents=str(frame["contents"]), preprocessing_sha256=preprocessing_hash)
    temporary = destination.with_suffix(".tmp.npy")
    np.save(temporary, np.stack(inputs))
    destination.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    temporary.replace(destination)


def prepare(args):
    import cv2

    cv2.setNumThreads(1)
    signature = hashlib.sha256()
    for path in (ROOT / "cap/robot/carton_seg.py",
                 ROOT / "cap/environment/sensor_noise.py",
                 ROOT / "cap/environment/sensor_calibration_real.json"):
        signature.update(path.read_bytes())
    for function in (_training_dropout, _prepare_scene):
        signature.update(inspect.getsource(function).encode())
    digest = signature.hexdigest()
    cache = args.data / f"features-{args.seed}-{digest[:12]}"
    cache.mkdir(parents=True, exist_ok=True)
    paths = sorted((args.data / "raw").glob("*/*.npz"))
    if not paths or not any(p.parent.name.startswith("train-") for p in paths):
        raise RuntimeError(f"No training captures found in {args.data / 'raw'}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(lambda p: _prepare_scene(p, cache, digest, args.seed), paths), 1):
            if i % 100 == 0:
                print("Prepared", i, "/", len(paths), flush=True)
    return cache


def _descriptor(x):
    """Sparse colour, depth and local contrast for frame-level packing evidence."""
    import torch

    sample = x[:, :, ::6, ::6]
    neighbour = x[:, :, 1::6, 1::6]
    delta = ((neighbour-sample).abs()*50).clamp(max=1.)
    return torch.cat((sample, delta, (delta[:, :3]*5).clamp(0, 1),
                      (sample[:, 4:5]*120).clamp(0, 1)), dim=1)


def _presence_model():
    import torch
    from torch import nn

    def layer(a, b, k=1, stride=1):
        return nn.Sequential(nn.Conv2d(a, b, k, stride, k//2, bias=False),
                             nn.BatchNorm2d(b), nn.ReLU())

    class PackingPresence(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(layer(16, 24), layer(24, 16))
            self.pool = nn.Sequential(layer(16, 32, 3, 2), layer(32, 32, 3, 2), layer(32, 48, 3, 2))
            self.fc = nn.Sequential(nn.Conv2d(64, 48, 1), nn.ReLU(), nn.Dropout(.15),
                                    nn.Conv2d(48, 1, 1))

        def forward(self, x):
            a = self.stem(x)
            b = self.pool(a)
            return self.fc(torch.cat([t.mean((2, 3), keepdim=True) for t in (a, b)], 1))

    return PackingPresence()


def _build_model():
    import torch
    from torch import nn
    from torch.nn import functional as F

    def conv(a, b, kernel=3, stride=1, groups=1, dilation=1):
        padding = dilation * (kernel//2)
        return nn.Sequential(
            nn.Conv2d(a, b, kernel, stride, padding, dilation=dilation, groups=groups, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
        )

    def separable(a, b, stride=1, dilation=1):
        return nn.Sequential(conv(a, a, 3, stride, a, dilation), conv(a, b, 1))

    def down(a, b):
        return nn.Sequential(separable(a, b, 2), separable(b, b))

    class CartonSegNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.detail = conv(8, 8)
            self.stem = nn.Sequential(conv(8, 24, stride=2), separable(24, 32))
            self.e2 = down(32, 48)
            self.e3 = down(48, 80)
            self.e4 = nn.Sequential(down(80, 128), separable(128, 160))
            self.context = nn.ModuleList(separable(160, 48, dilation=d) for d in (1, 2, 4))
            self.dropout = nn.Dropout2d(.1)
            self.d3 = nn.Sequential(separable(80+144, 96), separable(96, 80))
            self.d2 = nn.Sequential(separable(48+80, 48), separable(48, 48))
            self.d1 = nn.Sequential(separable(32+48, 32), conv(32, 32, 1), nn.PixelShuffle(2))
            # Direct full-resolution RGB-D skip for thin gaps and depth edges.
            self.out = nn.Sequential(conv(8+8+8, 16, 1), nn.Conv2d(16, 2, 1))
            self.presence = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(144, 1, 1))
            self.gate = None

        @staticmethod
        def merge(skip, low):
            return torch.cat((skip, F.interpolate(low, scale_factor=2., mode="nearest")), 1)

        def forward(self, x):
            evidence = self.gate(_descriptor(x)) if self.gate is not None else None
            # Resolve the few millimetres between table and carton floor,
            # while retaining the original continuous depth and height.
            z, h = x[:, 3:4], x[:, 4:5]
            x = torch.cat((x, (h*150.).clamp(0, 1), (z*100.).clamp(0, 1)), 1)
            detail = self.detail(x)
            a = self.stem(detail)
            b = self.e2(a)
            c = self.e3(b)
            d = self.e4(c)
            context = self.dropout(torch.cat([branch(d) for branch in self.context], 1))
            c = self.d3(self.merge(c, context))
            b = self.d2(self.merge(b, c))
            a = self.d1(self.merge(a, b))
            region, packing = self.out(torch.cat((x, detail, a), 1)).split(1, 1)
            presence = self.presence(context)
            packing = packing + presence.clamp(-4, 2)
            if self.training:
                return region, packing, presence
            if evidence is not None:
                # Require independent global evidence before removing interior
                # pixels. A dark close-up of a wall can fool the local decoder.
                packing = torch.minimum(packing, evidence + 1.5)
            # A positive logit requires support for the carton region AND
            # rejection of packing. Only this intersection is exported.
            return torch.minimum(region, -packing)

    return CartonSegNet()


def _augment(batch, legacy, head, rng):
    """Mirror the complete observation, labels and packing together."""
    import torch
    from torch.nn import functional as F

    def rand(channels=1):
        return torch.rand(len(batch), channels, 1, 1, device=batch.device)

    batch = torch.where(rand() < .5, batch.flip(-1), batch)
    far = head & (rand() < .35)
    # Nearest-neighbour resampling preserves holes, object edges and binary
    # masks. Zoom out and vary the principal point for distant head views.
    dh = int(rng.integers(24, 76))
    dw = int(round(dh*W/H))
    top = int(rng.integers(dh//2, dh+1))
    small = F.interpolate(batch, (H-dh, W-dw), mode="nearest")
    small = F.pad(small, (dw//2, dw-dw//2, top, dh-top), mode="replicate")
    batch = torch.where(far, small, batch)
    x, gt, pack = batch.split((6, 1, 1), 1)
    rgb, z, height, normal = x.split((3, 1, 1, 1), 1)
    # Preserve material cues on packing examples. Colour ablation has
    # a higher probability on empty, single-colour scenes.
    jitter = rgb * (.45 + .85 * rand()) + .09 * (rand() - .5)
    jitter = (jitter * (.84 + .32 * rand(3))).clamp(0, 1)
    rgb = torch.where(rand() < .55, jitter, rgb)
    prob = rand()
    rgb = torch.where(prob < .12, rgb[:, [2, 0, 1]], rgb)
    rgb = torch.where((prob >= .12) & (prob < .23), rgb.mean(1, keepdim=True), rgb)
    rgb = torch.where((prob > .83) & legacy, .5, rgb)
    # Vary optical standoff independently of table-relative coordinates.
    # A distant head camera sees a smaller carton lower in the field of view.
    z = torch.where(far & (z > 0), (z + dh/H*.5).clamp(max=1), z)
    # Model small variations in the estimated table datum on valid depths.
    height = torch.where(z > 0, height + .003*(rand()-.5), height)
    return torch.cat((rgb, z, height, normal), 1), gt, pack


def _load_training(cache, refine=False):
    """Stream the bank once. Boundary refinement keeps one draw per camera."""
    import torch

    paths = sorted(cache.glob("train-*.npy"))
    if not paths:
        raise ValueError("No training features")
    # Keep RGB and two binary targets lossless in four bytes per pixel.
    # Geometry is stored in half precision and promoted before augmentation.
    draws = 3 if refine else 12
    color = torch.empty((len(paths), draws, 4, H, W), device="cuda", dtype=torch.uint8)
    geometry = torch.empty((len(paths), draws, 3, H, W), device="cuda", dtype=torch.float16)
    legacy = []
    for i, path in enumerate(paths):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if tuple(meta["profiles"]) != SENSOR_PROFILES:
            raise ValueError("Re-run prepare to generate all four training profiles")
        legacy.append(meta["domain"] != "realistic")
        start = 3*(1+i%3) if refine and not legacy[-1] and i % 2 else 0
        frame = torch.from_numpy(np.load(path, mmap_mode="c")[start:start+draws]).to("cuda")
        color[i, :, :3] = (frame[:, :3]*255).round()
        color[i, :, 3] = frame[:, 6] + 2*frame[:, 7]
        geometry[i].copy_(frame[:, 3:6])
    return (color.flatten(0, 1), geometry.flatten(0, 1)), np.repeat(legacy, 3)


def _batch(data, indices):
    import torch

    color, geometry = (bank.index_select(0, indices) for bank in data)
    target = color[:, 3:]
    return torch.cat((color[:, :3].float()/255, geometry.float(), target == 1, target == 2), 1)


def _epoch_indices(legacy, epoch, rng):
    # Rotate through every sensor. Every other pass uses clean frames to
    # balance near-field material recognition against noisy observations.
    views = np.arange(len(legacy))
    scene, camera = divmod(views, 3)
    profile = np.where((scene + epoch) % 2, 0, 1 + ((scene + epoch)//2) % 3)
    clean = 12*scene + camera
    return rng.permutation(clean + 3*profile)


def _selection_set(cache):
    """Fixed validation subset for checkpoint ranking. Score full splits at export."""
    import torch

    paths = sorted(cache.glob("val-*.npy"))
    samples = np.empty((len(paths)*12, 8, H, W), dtype=np.float16)
    groups = []

    def add(key, views):
        samples[len(groups):len(groups)+3] = views
        groups.extend([key]*3)

    for i, path in enumerate(paths):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        data = np.load(path, mmap_mode="c")
        if meta["domain"] != "realistic":
            clean = data[:3].copy()
            add(meta["domain"], clean)
            clean[:, :3] = .5
            add("gray", clean)
        if not meta["closed"] and meta["contents"] != "empty":
            for start in range(0, 12, 3):
                add(meta["contents"], data[start:start+3])
        elif not meta["closed"]:
            sensor = (i + i//4) % len(SENSOR_PROFILES)
            add(meta["contents"], data[sensor*3:sensor*3+3])
    return torch.from_numpy(samples[:len(groups)]), np.asarray(groups)


def _rank(model, validation, batch_size):
    import torch

    model.eval()
    samples, groups = validation
    with torch.inference_mode():
        predictions = []
        for batch in samples.split(batch_size):
            x = batch[:, :6].to("cuda", dtype=torch.float32, memory_format=torch.channels_last)
            predictions.append((model(x)[:, 0] >= 0).cpu().numpy())
    pred = np.concatenate(predictions)
    gt, pack = samples[:, 6].numpy() > 0, samples[:, 7].numpy() > 0
    metrics = {}
    for key in np.unique(groups).tolist():
        keep = groups == key
        hits = (pred[keep] & gt[keep]).sum()
        metrics[key] = float(hits / max(1, (pred[keep] | gt[keep]).sum()))
        if pack[keep].any():
            metrics[key+"_fp"] = float(pred[keep][pack[keep]].mean())
    model.train()
    score = np.mean([metrics[k] for k in ("standard", "white_carton_brown_table",
                                         "blue_carton_wood_table", "gray",
                                         "foam_and_wrap", "kraft_insert", "empty")])
    for key, limit in (("foam_and_wrap", .05), ("kraft_insert", .10)):
        score -= .5*max(0., metrics[key+"_fp"]-limit)
    for key, limit in (("standard", .985), ("white_carton_brown_table", .97),
                       ("blue_carton_wood_table", .97), ("gray", .95)):
        score -= .3*max(0., limit-metrics[key])
    return float(score), metrics


def _validation(cache, predict, ablate=True):
    totals = defaultdict(lambda: np.zeros(7, np.int64))

    def accumulate(group, predicted, batch):
        gt, packing, valid = batch[:, 6] > 0, batch[:, 7] > 0, batch[:, 3] > 0
        predicted = predicted[:, 0] >= 0
        union, hit = predicted | gt, predicted & gt
        totals[group] += [len(batch), hit.sum(), union.sum(), (hit & valid).sum(),
                          (union & valid).sum(), (predicted & packing).sum(), packing.sum()]

    for path in sorted(cache.glob("val-*.npy")):
        data = np.load(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        raw = data[:, :6].copy()
        predictions = predict(raw)
        pose = "closed" if meta["closed"] else "open"
        for i, sensor in enumerate(meta["profiles"]):
            views = slice(3*i, 3*i+3)
            for group in (f"{pose}/{sensor}", f"{pose}/{sensor}/{meta['contents']}"):
                accumulate(group, predictions[views], data[views])
        if meta["domain"] == "realistic":
            continue
        accumulate(meta["domain"], predictions[:3], data[:3])
        if ablate:
            for key, rgb in (("channel_swap", data[:3, [2, 0, 1]]),
                             ("grayscale", data[:3, :3].mean(axis=1, keepdims=True)),
                             ("constant_gray", .5)):
                raw[:3, :3] = rgb
                accumulate("rgb_ablation/"+key, predict(raw[:3]), data[:3])
    return {
        group: dict(frames=int(n), foreground_iou=float(h/u) if u else None,
                    valid_depth_iou=float(vh/vu) if vu else None, packing_pixels=int(p),
                    packing_false_positive_rate=float(fp/p) if p else None)
        for group, (n, h, u, vh, vu, fp, p) in sorted(totals.items())
    }


def _export(args, cache, model, details):
    import onnx
    import onnxruntime as ort
    import torch

    model.cpu().eval()
    torch.set_num_threads(4)
    paths = sorted(cache.glob("val-*.npy"))
    if not paths:
        raise ValueError("No held-out captures")
    examples = np.stack([np.load(path)[i % 12, :6]
                         for i, path in enumerate(paths[::max(1, len(paths)//48)])])
    sample = torch.from_numpy(examples[:1])
    destination = args.report / "carton_seg_candidate.onnx"
    torch.onnx.export(model, sample, destination, input_names=["rgbd"], output_names=["logits"],
                      dynamo=False, opset_version=17)
    onnx.checker.check_model(onnx.load(destination))

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(destination), options, providers=["CPUExecutionProvider"])
    arg, = session.get_inputs()
    result, = session.get_outputs()
    if (arg.name, arg.shape, result.name, result.shape) != (
        "rgbd", [1, 6, H, W], "logits", [1, 1, H, W]
    ):
        raise ValueError("Unexpected ONNX inference contract")

    def predict(batch):
        return np.concatenate([session.run(["logits"], {"rgbd": row[None]})[0] for row in batch])

    with torch.inference_mode():
        reference = np.concatenate([model(torch.from_numpy(row[None])).numpy() for row in examples])
    max_error = float(np.max(abs(reference - predict(examples))))
    times = []
    for step in range(250):
        start = time.perf_counter()
        predict(examples[step % len(examples):step % len(examples)+1])
        times.append(1000*(time.perf_counter()-start))

    validation = _validation(cache, predict)
    metadata = dict(
        model="CartonSegNet", shape=arg.shape, output_shape=result.shape,
        output="foreground logits", output_name=result.name, input_name=arg.name, opset=17,
        channels=["R/255", "G/255", "B/255", "depth_m/2", "clip(height_m*2,-0.5,1.5)", "abs(n_z)"],
        invalid_geometry=0, threshold_probability=.5,
        parameters=sum(p.numel() for p in model.parameters()), bytes=destination.stat().st_size,
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        onnxruntime=ort.__version__, provider=session.get_providers()[0],
        inference=dict(mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
                       p95_ms=float(np.percentile(times, 95)), frames=len(times)),
        max_logit_error=max_error, comparison_frames=len(examples), validation=validation, **details,
    )
    meta = args.report / "carton_seg_candidate_meta.json"
    meta.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if max_error >= 1e-4 or metadata["inference"]["mean_ms"] > 6 or metadata["parameters"] > 250_000:
        raise RuntimeError(f"Candidate failed ONNX checks: {meta}")


def _loss(predictions, y, packing, packing_weight):
    """Supervise the occupied region and contents separately at every pixel."""
    from torch.nn import functional as F

    region, contents, presence = (t.float() for t in predictions)
    occupied = y + packing
    axes = (1, 2, 3)
    area = packing.sum(axes, keepdim=True)
    visible = (area > 128).float()
    bce = F.binary_cross_entropy_with_logits
    loss = bce(region, occupied) + bce(contents, packing, weight=1+(packing_weight-1)*packing)
    loss = loss + .02*bce(presence, visible)

    def dice(prob, target):
        hits = (prob*target).sum(axes)
        size = (prob+target).sum(axes)
        return 1-((2*hits+64)/(size+64)).mean()

    support, interior = region.sigmoid(), contents.sigmoid()
    return (loss + .5*dice(support, occupied) + .5*dice(support*(1-interior), y)
            + .25*dice(interior, packing))


def _train_base(args, cache):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(4)
    model = _build_model().to(device="cuda", memory_format=torch.channels_last)
    data, legacy = _load_training(cache)
    validation = _selection_set(cache)
    legacy_flag = torch.as_tensor(np.repeat(legacy.reshape(-1, 3), 4, axis=0).reshape(-1, 1, 1, 1),
                                  device="cuda")
    print("Training", len(data[0]), "draws on", torch.cuda.get_device_name(), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=.15, total_iters=3)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 61, eta_min=args.lr/40)
    schedule = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[3])
    scaler = torch.amp.GradScaler("cuda")
    start = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    best_score = -np.inf
    best_path = args.report / "best.pt"
    history = []
    for epoch in range(1, args.epochs+1):
        losses = []
        indices = torch.as_tensor(_epoch_indices(legacy, epoch, rng), device="cuda")
        for selected in indices.split(args.batch):
            batch = _batch(data, selected)
            head = (selected % 3 == 0).view(-1, 1, 1, 1)
            x, y, packing = _augment(batch, legacy_flag.index_select(0, selected), head, rng)
            # Translate without wrapping pixels from the opposite edge.
            dy, dx = rng.integers(-3, 4, size=2)
            if dx or dy:
                crop = np.s_[:, :, 3+dy:3+dy+H, 3+dx:3+dx+W]
                x, y, packing = [F.pad(t, (3, 3, 3, 3), mode="replicate")[crop]
                                 for t in (x, y, packing)]
            x = x.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                predictions = model(x)
            loss = _loss(predictions, y, packing, args.packing_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
        schedule.step()
        average = float(torch.stack(losses).mean())
        record = dict(epoch=epoch, loss=average, seconds=time.perf_counter()-start)
        if epoch == 1 or epoch % 4 == 0 or epoch == args.epochs:
            score, metrics = _rank(model, validation, args.batch)
            record.update(score=score, metrics=metrics)
            if score > best_score:
                best_score = score
                torch.save(dict(model=model.state_dict(), record=record), best_path)
        print(json.dumps(record), flush=True)
        history.append(record)
        (args.report / "learning_curve.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return best_path


def _fit_presence(args, cache):
    """Independent image-level evidence from clean and degraded training views."""
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    paths = sorted(cache.glob("train-*.npy"))
    samples = torch.empty(len(paths)*6, 16, (H+5)//6, (W+5)//6, dtype=torch.float16)
    labels = torch.empty(len(samples))
    for i, path in enumerate(paths):
        data = torch.from_numpy(np.load(path, mmap_mode="c"))
        start = 3*(1+i%3)
        views = torch.cat((data[:3], data[start:start+3]))
        rows = slice(6*i, 6*i+6)
        samples[rows] = _descriptor(views[:, :6])
        labels[rows] = (views[:, 7].sum((1, 2))/128).clamp(0, 1)
    gate = _presence_model().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 40, eta_min=.00008)
    for epoch in range(1, 29):
        for rows in torch.randperm(len(samples)).split(64):
            x = samples.index_select(0, rows).float().contiguous(memory_format=torch.channels_last)
            if torch.rand(()) < .5:
                x = x.flip(-1)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(gate(x).flatten(), labels[rows],
                                                       weight=1+3*labels[rows])
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch % 4 == 0:
            path = args.report / f"aux_{epoch}.pt"
            torch.save(gate.state_dict(), path)
    return path


def _refine_boundaries(args, cache, base):
    """Rebalance clean boundaries against packing after the multi-sensor fit."""
    import torch
    from torch.nn import functional as F

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = _build_model()
    checkpoint = torch.load(base, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.to("cuda", memory_format=torch.channels_last)
    bank, legacy = _load_training(cache, refine=True)
    clean = np.flatnonzero(legacy)
    realistic = np.flatnonzero(~legacy)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00075, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 24, eta_min=.000035)
    scaler = torch.amp.GradScaler("cuda")
    start = time.perf_counter()
    for epoch in range(1, 25):
        mixed = rng.choice(realistic, min(900, len(realistic)), replace=False)
        indices = rng.permutation(np.r_[clean, mixed])
        losses = []
        for selected in torch.as_tensor(indices, device="cuda").split(args.batch):
            batch = _batch(bank, selected)
            flip = torch.rand(len(batch), 1, 1, 1, device="cuda") < .5
            x, y, pack = torch.where(flip, batch.flip(-1), batch).split((6, 1, 1), 1)
            p = torch.rand(len(batch), 1, 1, 1, device="cuda")
            rgb = torch.where(p < .12, x[:, [2, 0, 1]], x[:, :3])
            rgb = torch.where((p >= .12) & (p < .24), rgb.mean(1, keepdim=True), rgb)
            rgb = torch.where((p > .86) & (pack.sum((1, 2, 3), keepdim=True) == 0), .5, rgb)
            x = torch.cat((rgb, x[:, 3:]), 1).contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                pred = model(x)
            boundary = F.binary_cross_entropy_with_logits(pred[0].float(), y+pack)
            loss = _loss(pred, y, pack, 10.) + 3*boundary
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
        schedule.step()
        record = dict(epoch=epoch, loss=float(torch.stack(losses).mean()),
                      seconds=time.perf_counter()-start)
        path = args.report / f"ft{epoch}.pt"
        torch.save(dict(model=model.state_dict(), record=record,
                        base=checkpoint["record"]), path)
        print(json.dumps(record), flush=True)
    return path


def export(args):
    import torch

    if not args.cache or not args.checkpoint or not args.gate_checkpoint:
        raise ValueError("Export needs --cache, --checkpoint and --gate-checkpoint")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = _build_model()
    model.load_state_dict(checkpoint["model"])
    model.gate = _presence_model()
    model.gate.load_state_dict(torch.load(args.gate_checkpoint, map_location="cpu", weights_only=True))
    base = checkpoint.get("base", {})
    if args.base_checkpoint:
        base = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True)["record"]
    record = checkpoint["record"]
    train_files = sorted(args.cache.glob("train-*.json"))
    _export(args, args.cache, model, dict(
        seed=args.seed, epochs=base.get("epoch", args.epochs)+record["epoch"], batch=args.batch,
        train_frames=12*len(train_files), torch_version=str(torch.__version__),
        loss="Region, packing and frame presence BCE plus per-frame soft Dice",
        base_checkpoint=base, best_checkpoint=record, presence_checkpoint=args.gate_checkpoint.name,
        presence_threshold=-1.5, packing_weight=args.packing_weight, learning_rate=args.lr,
        optimizer="AdamW, 3-epoch warmup and cosine decay, then boundary refinement",
        final_loss=record["loss"], preprocessing_sha256=json.loads(
            train_files[0].read_text(encoding="utf-8"))["preprocessing_sha256"],
    ))


def train(args):
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is required")
    if not (args.report / "gt_mask_samples.png").is_file():
        raise ValueError("Run montage and inspect the ground-truth overlay before training")
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.cache = args.cache or prepare(args)
    args.base_checkpoint = args.base_checkpoint or _train_base(args, args.cache)
    torch.cuda.empty_cache()
    args.checkpoint = _refine_boundaries(args, args.cache, args.base_checkpoint)
    torch.cuda.empty_cache()
    args.gate_checkpoint = args.gate_checkpoint or _fit_presence(args, args.cache)
    export(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = dict(collect=collect, montage=montage, prepare=prepare, train=train, export=export)
    parser.add_argument("stage", choices=actions)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/phase3a_seg_data")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=127)
    parser.add_argument("--train-poses", type=int, default=10)
    parser.add_argument("--extra-poses", type=int, default=0,
                        help="Append open, arm-close poses per selected training group")
    parser.add_argument("--val-poses", type=int, default=4)
    parser.add_argument("--robots", nargs="+", default=["f1", "g2"], choices=("f1", "g2"))
    parser.add_argument("--recipes", nargs="+", type=int, default=list(range(len(RECIPES))),
                        choices=range(len(RECIPES)))
    parser.add_argument("--arm-samples", type=Path,
                        help="Optional measured pose library overriding the bundled samples")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--gate-checkpoint", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=28, help="Base epochs before 24 refinement epochs")
    parser.add_argument("--batch", type=int, default=36)
    parser.add_argument("--lr", type=float, default=.002)
    parser.add_argument("--packing-weight", type=float, default=12.,
                        help="BCE weight for visible packing pixels")
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    result = actions[args.stage](args)
    if result is not None:
        print(result, flush=True)


if __name__ == "__main__":
    main()
