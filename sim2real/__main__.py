"""Commission and operate the F1 unboxing policies via HTTP RPC."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import sys
import time
import uuid

from .config import DEFAULT, halt_origin, load_config
from .rpc_client import RPCClient


class Events:
    def __init__(self, mode, root):
        self.mode = mode
        folder = root / (time.strftime("%Y%m%d-%H%M%S-") + mode + "-" + uuid.uuid4().hex[:8])
        folder.mkdir(parents=True)
        self.path = folder / "events.jsonl"
        print("Telemetry", self.path, flush=True)

    def __call__(self, event):
        data = dict(event="attempt", mode=self.mode, at=time.time())
        data.update(event)
        line = json.dumps(
            data, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v), allow_nan=False
        )
        with self.path.open("a", encoding="utf8") as f:
            print(line, file=f)
        if data["event"] in (
            "verified",
            "geometry",
            "localized",
            "motion_blocked",
            "shadow_warning",
            "halt",
            "recover_submit",
            "finished",
            "error",
            "recovery",
        ):
            print(line, flush=True)


def halt(client, emit):
    try:
        result = client.halt()
    except Exception as exc:
        print("STOP UNCONFIRMED. Use the physical emergency stop.", file=sys.stderr, flush=True)
        emit(dict(event="halt", confirmed=False, error=repr(exc)))
        raise
    emit(dict(event="halt", confirmed=True, response=result))


@contextmanager
def guarded_run(client, emit):
    stopped = False

    def stop_once():
        nonlocal stopped
        if not stopped:
            stopped = True
            halt(client, emit)

    def interrupted(signum, frame):
        # Unwind any active HTTP request first. The halt uses a new connection.
        if not stopped:
            raise KeyboardInterrupt(f"signal {signum}")

    signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        signals.append(signal.SIGHUP)
    old = {sig: signal.signal(sig, interrupted) for sig in signals}
    try:
        yield stop_once
    except BaseException:
        stop_once()
        raise
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def confirm_recovery(request):
    print(
        "Check the site, confirm stopped hardware and clear all old commands.",
        "Recovery permits new commands only.",
        request,
        flush=True,
    )
    return sys.stdin.isatty() and input("Type RECOVER to continue: ").strip() == "RECOVER"


def commission(args, client, cfg, emit):
    from .robot import Robot
    from .perception import Cameras
    from .policy import run_policy

    robot = Robot(
        client, cfg, execute=args.mode == "run", step_confirm=args.step_confirm, emit=emit
    )
    robot.verify()
    cameras = Cameras(robot)
    if args.mode == "check":
        cameras.capture()
        robot.joint_positions()
        return True
    return run_policy(robot, cameras.localize(), args.policy)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("check", "dry-run", "run", "halt", "recover"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--base-url")
    parser.add_argument("--policy", choices=("standard", "stabilized"), default="stabilized")
    parser.add_argument("--execute-real", action="store_true")
    parser.add_argument("--step-confirm", action="store_true")
    parser.add_argument("--speed-scale", type=float)
    parser.add_argument("--max-step-deg", type=float)
    args = parser.parse_args(argv)
    if (args.mode == "run") != args.execute_real:
        parser.error("run requires --execute-real and this flag is exclusive to run")
    emit = None
    try:
        if args.mode == "halt":
            with RPCClient(halt_origin(args.config, args.base_url)) as client:
                # Send first, even if the disk is full or the log directory is read-only.
                records = []
                try:
                    halt(client, records.append)
                finally:
                    try:
                        emit = Events(args.mode, DEFAULT.parent / "telemetry")
                        for event in records:
                            emit(event)
                    except OSError:
                        emit = None
                        print(records, file=sys.stderr)
                return 0
        cfg = load_config(
            args.config,
            speed_scale=args.speed_scale,
            max_step_deg=args.max_step_deg,
            base_url=args.base_url,
        )
        emit = Events(args.mode, DEFAULT.parent / "telemetry")
        backend = "direct" if args.mode == "recover" else cfg["client"]
        with RPCClient(
            cfg["base_url"], cfg["camera_base_url"], timeout=cfg["timeout_s"], client=backend
        ) as client:
            if args.mode == "recover":
                client.recover(
                    confirm=confirm_recovery,
                    emit=emit,
                    timeout=cfg["task_timeout_s"],
                    interval=cfg["poll_s"],
                )
                return 0
            emit(
                dict(event="start", policy=args.policy, config=cfg, step_confirm=args.step_confirm)
            )
            if args.mode == "run":
                with guarded_run(client, emit) as stop:
                    ok = commission(args, client, cfg, emit)
                    if not ok:
                        stop()
            else:
                ok = commission(args, client, cfg, emit)
            emit(dict(event="finished", success=ok))
            return 0 if ok else 1
    except (Exception, KeyboardInterrupt) as exc:
        if emit:
            emit(dict(event="error", error=repr(exc), details=getattr(exc, "details", None)))
        else:
            print(repr(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
