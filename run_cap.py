"""Execute, tune, or evaluate the unboxing program using Isaac Sim's python.bat."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import sys
from time import sleep, time
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from cap.environment.cartons import MODELS, is_rebound_carton, selected_carton

from cap.robot.profiles import PROFILES, get_profile

DEFAULT = get_profile("g2").default_params
ATTEMPTS_TRAIN_JITTER_MM = 2.0
MIN_ARM_JOINT_MARGIN_DEG = 0.5


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    for attempt in range(12):
        try:
            os.replace(temp, path)
            break
        except PermissionError:
            if attempt == 11:
                raise
            sleep(0.015 * (attempt + 1))


def sample_wrist_drift(seed, episode, mm, degrees):
    """Independent repeatable per-axis bounds, stored in metres and degrees."""
    rng = random.Random(f"{seed}/wrist-drift/{episode}")
    return {name: tuple(rng.uniform(-limit, limit) for limit in [mm/1000]*3 + [degrees]*3)
            for name in ("left", "right")}


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    from cap.environment.scene import (
        CARTON_APPEARANCES, CARTON_CONTACTS, CARTON_CONTENTS, VISUAL_STRESS,
    )
    parser.add_argument("--carton-appearance", choices=CARTON_APPEARANCES, default="legacy_plain")
    parser.add_argument("--carton-contact", choices=CARTON_CONTACTS, default="legacy_contact")
    parser.add_argument("--carton-contents", choices=CARTON_CONTENTS, default="empty")
    parser.add_argument("--perception", choices=("seg", "color"), default="seg")
    parser.add_argument("--visual-stress", choices=("none", *VISUAL_STRESS), default="none")
    parser.add_argument("--carton-physics", choices=("fixed", "free"), default="fixed")
    parser.add_argument("--table-friction", type=float, default=.35)
    parser.add_argument("--carton-mass-scale", type=float, default=1.)
    parser.add_argument("--box-yaw-deg", type=float, default=0.)
    parser.add_argument("--f1-policy", choices=("auto", "standard", "stabilized"), default="auto")
    parser.add_argument("--robot", choices=tuple(PROFILES), default="g2")
    parser.add_argument("--wrist-cam-drift-mm", type=float, default=0.,
                        help="Maximum absolute calibration translation per wrist axis (mm)")
    parser.add_argument("--wrist-cam-drift-deg", type=float, default=0.,
                        help="Maximum absolute calibration rotation per wrist axis (XYZ degrees)")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--carton", choices=MODELS, help="Override the dashboard selection for this run"
    )
    parser.add_argument("--mode", choices=("eval", "train"), default="eval")
    parser.add_argument("--attempts", action="store_true",
                        help="Use RGB-D flap feedback, release checks and bounded arm IK")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--hinge-seed", help="Reuse the same per-flap random streams across episodes"
    )
    parser.add_argument(
        "--box-jitter-mm",
        type=float,
        help="Per-axis XY jitter in mm (eval 0, attempts training 2, baseline training 3)",
    )
    parser.add_argument("--box-offset-x-mm", type=float, help="Fixed carton X offset")
    parser.add_argument("--box-offset-y-mm", type=float, help="Fixed carton Y offset")
    parser.add_argument(
        "--positions-mm", type=Path,
        help="JSON array of [x, y] offsets in mm, one per episode",
    )
    parser.add_argument(
        "--camera-hz",
        type=int,
        choices=(0, 1, 2, 5, 10),
        default=5,
        help="Replay samples per simulated second (0 disables recording)",
    )
    parser.add_argument("--frames-root", type=Path,
                        help="Store new replay frames here, linked from each run folder")
    parser.add_argument("--policy", type=Path, help="Frozen parameter file or best.json from a previous run")
    parser.add_argument("--torso-pitches-deg", nargs="+", type=float,
                        help="One fixed reset pitch in degrees per episode")
    parser.add_argument("--torso-pitch-deg", type=float,
                        help="Torso pitch at reset, held fixed throughout each episode")
    parser.add_argument(
        "--gui", action="store_true", help="Display the Isaac Sim viewport"
    )
    parser.add_argument("--no-ros-env", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.visual_stress != "none" and args.carton_appearance != "legacy_plain":
        parser.error("--visual-stress requires --carton-appearance legacy_plain")
    carton_options = dict(carton_appearance=args.carton_appearance, carton_contact=args.carton_contact,
                          carton_contents=args.carton_contents)
    for name in ("table_friction", "carton_mass_scale"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error("--" + name.replace("_", "-") + " must be finite and positive")
    if not math.isfinite(args.box_yaw_deg):
        parser.error("--box-yaw-deg must be finite")
    stabilized = args.robot == "f1" and (args.f1_policy == "stabilized" or
                 (args.f1_policy == "auto" and args.carton_physics == "free"))
    if stabilized:
        # Never fall through to the legacy simulator-observation interface.
        args.attempts = True
    physics = dict(**carton_options, carton_physics=args.carton_physics, table_friction=args.table_friction,
                   carton_mass_scale=args.carton_mass_scale, initial_box_yaw_deg=args.box_yaw_deg,
                   f1_policy="stabilized" if stabilized else "standard" if args.robot == "f1" else None,
                   requested_f1_policy=args.f1_policy)
    if args.robot == "f1" and not args.attempts:
        parser.error("F1 requires --attempts and a rebound carton for RGB-D feedback")
    profile = get_profile(args.robot)
    defaults = profile.default_params
    low, high = profile.torso_pitch_bounds_deg
    for unit, value in (("mm", args.wrist_cam_drift_mm), ("deg", args.wrist_cam_drift_deg)):
        if not math.isfinite(value) or value < 0:
            parser.error(f"--wrist-cam-drift-{unit} must be finite and nonnegative")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.torso_pitches_deg is not None:
        if args.torso_pitch_deg is not None or len(args.torso_pitches_deg) != args.episodes:
            parser.error("provide one fixed pitch per episode, without --torso-pitch-deg")
        if any(not math.isfinite(v) or not low <= v <= high for v in args.torso_pitches_deg):
            parser.error(f"fixed pitches must be between {low} and {high} degrees")
    offsets = (args.box_offset_x_mm, args.box_offset_y_mm)
    fixed = any(v is not None for v in offsets)
    positions = None
    if args.positions_mm is not None:
        if fixed or args.box_jitter_mm is not None:
            parser.error("--positions-mm cannot be combined with other placement options")
        try:
            positions = json.loads(args.positions_mm.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            parser.error(f"cannot read --positions-mm: {exc}")
        if not isinstance(positions, list) or len(positions) != args.episodes or not all(
            isinstance(xy, list) and len(xy) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in xy)
            for xy in positions
        ):
            parser.error("provide one finite [x, y] pair per episode")
    if fixed and args.box_jitter_mm is not None:
        parser.error("choose either fixed offsets or --box-jitter-mm")
    if any(v is not None and not math.isfinite(v) for v in offsets):
        parser.error("fixed carton offsets must be finite millimetres")
    jitter = args.box_jitter_mm
    if jitter is None:
        training_jitter = ATTEMPTS_TRAIN_JITTER_MM if args.attempts else 3.0
        jitter = training_jitter if args.mode == "train" and not fixed and positions is None else 0.0
    if not math.isfinite(jitter) or jitter < 0:
        parser.error("--box-jitter-mm must be finite and nonnegative")
    params = defaults.copy()
    if args.policy:
        try:
            policy = json.loads(args.policy.read_text(encoding="utf-8-sig"))
            params = policy["params"]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(f"cannot load policy parameters from {args.policy}: {exc}")
        if policy.get("robot", args.robot) != args.robot:
            parser.error(f"{args.policy} does not match --robot {args.robot}")
        if not isinstance(params, dict) or set(params) != set(defaults) or not all(
            type(v) in (float, int) and math.isfinite(v) for v in params.values()
        ):
            parser.error("policy params must contain finite numeric lean and depth")
    if args.torso_pitch_deg is not None:
        params["lean"] = args.torso_pitch_deg
    if (
        not low <= params["lean"] <= high
        or not -0.045 <= params["depth"] <= 0.035
    ):
        parser.error(f"Invalid {profile.display_name} policy parameters, pitch must be in [{low}, {high}]")
    rng = random.Random(args.seed)
    carton = args.carton or selected_carton()
    if args.attempts and not is_rebound_carton(carton):
        parser.error("--attempts requires a segmented-rebound carton")
    folder = (
        ROOT / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])
    )
    folder.mkdir(parents=True)
    if args.frames_root is not None and args.camera_hz:
        target = args.frames_root.resolve() / folder.name
        target.mkdir(parents=True)
        frames = folder / "frames"
        if os.name == "nt":
            from _winapi import CreateJunction
            CreateJunction(str(target), str(frames))
        else:
            frames.symlink_to(target, target_is_directory=True)
    state = dict(
        run=folder.name, **physics,
        perception=args.perception,
        visual_stress=args.visual_stress,
        estimated_table_z_m=None,
        robot=args.robot,
        wrist_cam_drift_mm=args.wrist_cam_drift_mm,
        wrist_cam_drift_deg=args.wrist_cam_drift_deg,
        wrist_cam_drift=None,
        status="starting",
        mode=args.mode,
        total=args.episodes,
        episode=0,
        threshold=85.0,
        history=[],
        seed=args.seed,
        carton=carton,
        policy_observation="hinge positions, carton type, qualified/hold flags, robot pose",
        recorded_observation="head,left,right RGB-D",
        controller_mode="scripted_geometry_baseline_locked_trunk",
        joint_rule="only arm and gripper joints may move",
        oracle_state_for_evaluation=True,
        box_jitter_mm=jitter,
    )

    def publish(data):
        state.update(data, updated=time())
        save(folder / "live.json", state)

    if args.attempts:
        state.update(
            controller_mode="rgbd_attempts_locked_trunk",
            policy_observation="mounted RGB-D, robot pose, calibrated carton dimensions",
        )

    publish({})
    print("RUN", folder, flush=True)
    app, env, recorder = None, None, None
    try:
        from isaacsim import SimulationApp

        app = SimulationApp(
            {
                "headless": not args.gui,
                "width": 800,
                "height": 540,
                "multi_gpu": False,
                "sync_loads": False,
            }
        )
        from cap.environment.runtime import Workcell
        from cap.robot.flap_vision import LocalizationError
        from cap.robot.interface import ReachabilityError
        if stabilized:
            from cap.robot.policy_f1_free import main
        elif args.robot == "f1":
            from cap.robot.policy_f1 import main
        else:
            from cap.robot.policy import main

        best_rank = None
        for ep in range(1, args.episodes + 1):
            hinge_seed = args.hinge_seed if args.hinge_seed is not None else f"{args.seed}/{ep}"
            drift = sample_wrist_drift(args.seed, ep, args.wrist_cam_drift_mm, args.wrist_cam_drift_deg)
            episode_meta = dict(**physics, robot=args.robot, perception=args.perception,
                                visual_stress=args.visual_stress, estimated_table_z_m=None,
                                wrist_cam_drift_mm=args.wrist_cam_drift_mm,
                                wrist_cam_drift_deg=args.wrist_cam_drift_deg, wrist_cam_drift=drift)
            trial = params.copy()
            if args.mode == "train" and ep > 1:
                if not args.attempts:
                    trial["lean"] = round(max(low, min(high, rng.gauss(params["lean"], 4))), 2)
                trial["depth"] = round(
                    max(-0.045, min(0.035, rng.gauss(params["depth"], 0.008))), 4
                )
            if args.torso_pitches_deg is not None:
                trial["lean"] = args.torso_pitches_deg[ep - 1]
            if positions is not None:
                x, y = positions[ep - 1]
                box_offset = (x / 1000.0, y / 1000.0, 0.0)
            elif fixed:
                box_offset = (
                    (args.box_offset_x_mm or 0.0) / 1000.0,
                    (args.box_offset_y_mm or 0.0) / 1000.0,
                    0.0,
                )
            elif jitter:
                placement_rng = random.Random(f"{args.seed}/box-position/{ep}")
                box_offset = (
                    placement_rng.uniform(-jitter, jitter) / 1000.0,
                    placement_rng.uniform(-jitter, jitter) / 1000.0,
                    0.0,
                )
            else:
                box_offset = (0.0, 0.0, 0.0)
            with (folder / f"episode-{ep:04}.jsonl").open("w", encoding="utf-8") as log:

                def observe(data):
                    if (
                        recorder is not None
                        and args.camera_hz
                        and data["step"] % (120 // args.camera_hz) == 0
                    ):
                        state["frame"] = recorder.capture(app, env.physx, data)
                    log.write(json.dumps({**episode_meta, **data}) + "\n")
                    log.flush()
                    publish(data)

                publish(
                    dict(
                        **episode_meta,
                        status="running",
                        episode=ep,
                        params=trial,
                        box_offset_m=list(box_offset),
                        hinge_seed=hinge_seed,
                        phase="reset",
                        camera_hz=args.camera_hz,
                        frame=None,
                        camera_consistency=None,
                        peaks={},
                        angles={},
                        qualified={},
                        invalid=[],
                        tips={},
                        contacts={},
                        attempts=[],
                        reach_failure=None,
                        box_yaw_deg=0., box_xy_drift_mm=0., box_tilt_deg=0.,
                        max_box_yaw_deg=0., max_box_xy_drift_mm=0., max_box_tilt_deg=0.,
                        initial_root_pose=None, box_center_xy_m=None, box_world_yaw_deg=None,
                        final_box_xy_drift_mm=None, final_box_yaw_deg=None, box_on_table_ok=None,
                        step=0,
                        sim_s=0,
                    )
                )
                if env is None:
                    env = Workcell(app, observe, state["threshold"], profile=profile)
                env.emit = observe
                env.gui = args.gui
                try:
                    env.reset(
                        carton,
                        hinge_seed,
                        torso_pitch=trial["lean"],
                        box_offset=box_offset,
                        visual_stress=args.visual_stress, **carton_options,
                        carton_physics=args.carton_physics, table_friction=args.table_friction,
                        carton_mass_scale=args.carton_mass_scale, box_yaw_deg=args.box_yaw_deg,
                    )
                except RuntimeError as exc:
                    if args.torso_pitches_deg is None:
                        raise
                    record = dict(**episode_meta, episode=ep, success=False, count=None, final_phase="reset",
                                  collision_ok=None, envelope_ok=None, joint_margin_ok=None,
                                  policy_failure=str(exc), params=trial,
                                  box_offset_m=list(box_offset), hinge_seed=hinge_seed)
                    state["history"].append(record)
                    publish(dict(phase="reset", error=str(exc)))
                    print("EPISODE", json.dumps(record), flush=True)
                    continue
                pose_file = f"initial-pose-{ep:04}.json"
                save(folder / pose_file, env.robot.initial_pose(env.tick))
                if args.camera_hz or args.attempts:
                    from cap.environment.cameras import CameraRecorder

                    recorder = CameraRecorder(env.ctx.get_stage(), folder, ep, profile=profile,
                                              perception=args.perception,
                                              wrist_drift=drift if args.wrist_cam_drift_mm or args.wrist_cam_drift_deg else None)
                    initial = env.snapshot()
                    if args.camera_hz:
                        publish(
                            dict(initial, frame=recorder.capture(app, env.physx, initial))
                        )
                failure = None
                visual = None
                try:
                    if args.attempts:
                        from cap.robot.attempts import Attempts
                        from cap.robot.flap_vision import VisualCarton

                        def read_clouds():
                            return recorder.mounted_clouds(app, env.physx, env.robot)

                        def record_attempt(event):
                            contact_state = env.carton.telemetry(env.tick)
                            if event["action"] == "retrack":
                                # Attach same-tick reference only to the persisted copy.
                                event = dict(event, evaluation_xy_m=contact_state["box_center_xy_m"],
                                             evaluation_yaw_deg=contact_state["box_world_yaw_deg"])
                            measured_joints = env.robot.joint_positions()
                            state["attempts"].append(
                                dict(
                                    step=env.tick,
                                    measured_arm_joints_rad={
                                        side: measured_joints[env.robot.arm[side]].tolist()
                                        for side in ("l", "r")
                                    },
                                    physx_contact_snapshot={
                                        "valid": contact_state["contacts"],
                                        "invalid": contact_state["bad_contacts"],
                                        "carton_body": env.recent_carton_body_contacts(),
                                    },
                                    **event,
                                )
                            )
                            publish({})

                        initial_clouds = read_clouds()
                        episode_meta.update(estimated_table_z_m=recorder.estimated_table_z_m,
                                            table_plane_support=recorder.table_plane_support,
                                            initial_points={k: len(v) for k, v in initial_clouds.items()})
                        publish(episode_meta)
                        visual = VisualCarton(read_clouds, rebound=True, initial=initial_clouds,
                                              table_z=recorder.estimated_table_z_m,
                                              camera_origins=recorder.camera_origins if args.perception == "seg" else None,
                                              guard_partial_wrist_calibration=args.robot == "f1")
                        publish(dict(camera_consistency=visual.consistency))
                        env.robot.check_reach = True
                        attempts = Attempts(env.robot, visual, record_attempt)
                        completed = main(env.robot, visual, trial, attempts=attempts)
                    else:
                        completed = main(env.robot, env.carton, trial)
                except ReachabilityError as exc:
                    env.robot.reach_failure = exc.details or env.robot.reach_failure
                    failure = str(exc)
                    completed = False
                except LocalizationError as exc:
                    failure = str(exc)
                    completed = False
                except RuntimeError:
                    if not env.robot.safety_stop:
                        raise
                    completed = False
                final = env.snapshot()
                if isinstance(failure, str) and not env.robot.reach_failure:
                    final["phase"] = "perception.localization"
                if env.robot.reach_failure:
                    final["reach_failure"] = env.robot.reach_failure
                    final["phase"] = "reachability." + env.robot.reach_failure["phase"]
                elif state["attempts"] and state["attempts"][-1]["action"] == "fixed_torso_feasibility":
                    final["phase"] = "planning." + state["attempts"][-1]["flap"]
                if recorder is not None:
                    if args.camera_hz:
                        state["frame"] = recorder.capture(app, env.physx, final)
                    recorder.close(app)
                    recorder = None
                count = len(final["qualified"])
                arm_limit_margin = (
                    final["arm_limit_observation"]["margin_deg"]
                    if args.attempts and final["arm_limit_observation"] is not None
                    else None
                )
                joint_margin_ok = (
                    not args.attempts or
                    (arm_limit_margin is not None and arm_limit_margin >= MIN_ARM_JOINT_MARGIN_DEG)
                )
                envelope_ok = final["envelope_ok"] if args.attempts else None
                collision_ok = final["safety_ok"] and not final["invalid"] and (not args.attempts or envelope_ok)
                success = completed and count == 4 and collision_ok and joint_margin_ok
                if args.carton_physics == "free":
                    success = success and final["box_on_table_ok"]
                score = (
                    count
                    + sum(
                        min(a / state["threshold"], 1.0)
                        for k, a in final["peaks"].items()
                        if k not in final["invalid"]
                    )
                    / 5
                )
                record = dict(
                    episode=ep,
                    **episode_meta,
                    success=success, **env.carton.motion,
                    initial_pose=pose_file,
                    box_root_world_m=env.carton.box.get_root_transforms()[0, :3].tolist(),
                    count=count,
                    final_phase=final["phase"],
                    safety_ok=final["safety_ok"],
                    collision_ok=collision_ok,
                    envelope_ok=envelope_ok,
                    envelope_checks=final["envelope_checks"],
                    envelope_overlaps=final["envelope_overlaps"],
                    robot_collisions=final["robot_collisions"],
                    bad_contacts=final["bad_contacts"],
                    attempts=list(state["attempts"]),
                    reach_failure=final["reach_failure"],
                    arm_limit_observation=final["arm_limit_observation"],
                    min_joint_margin_deg=arm_limit_margin,
                    joint_margin_threshold_deg=MIN_ARM_JOINT_MARGIN_DEG if args.attempts else None,
                    joint_margin_ok=joint_margin_ok,
                    policy_failure=failure,
                    score=round(score, 3),
                    peaks=final["peaks"],
                    final_angles=final["angles"],
                    qualified=final["qualified"],
                    invalid=final["invalid"],
                    params=trial,
                    box_offset_m=list(box_offset),
                    hinge_seed=hinge_seed,
                )
                if visual is not None:
                    record["camera_consistency"] = visual.consistency
                    record["rgbd_localization"] = dict(
                        dimensions_m=list(visual.dimensions), center_xy_m=visual.center,
                        yaw_deg=math.degrees(getattr(visual, "yaw", 0.)),
                        hinges_world_m={name: position.tolist() for name, position in visual.hinges.items()},
                    )
                state["history"].append(record)
                rank = (success, joint_margin_ok, not final["invalid"], score)
                if final["safety_ok"] and (best_rank is None or rank > best_rank):
                    best_rank, params = rank, trial
                    save(folder / "best.json", record)
                publish(final)
                print("EPISODE", json.dumps(record), flush=True)
        publish({"status": "finished"})
    except BaseException as exc:
        publish({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        if recorder is not None:
            recorder.close(app)
        if env is not None:
            env.close()
        if app is not None:
            app.close()


if __name__ == "__main__":
    run()
