"""Start the compatible F1 API with Isaac Sim owned by the main thread."""
import argparse
import json
import fcntl
import os
from pathlib import Path
import secrets
import socket
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--control-workspace", type=Path)
    parser.add_argument("--token-file", type=Path, default=ROOT/"runs/isaac-api/token")
    parser.add_argument("--max-step-deg", type=float, default=10.)
    parser.add_argument("--state-hz", type=float, default=10.)
    parser.add_argument("--camera-hz", type=float, default=8.)
    parser.add_argument("--lease-seconds", type=float, default=5.)
    parser.add_argument("--carton", choices=("f5_rebound", "f4_rebound", "f2s_rebound"), default="f5_rebound")
    parser.add_argument("--carton-physics", choices=("fixed", "free"), default="fixed")
    parser.add_argument("--empty-workspace", action="store_true",
                        help="Hide and disable table/carton collisions for free-space control validation")
    args = parser.parse_args()
    from .contract import load_workspace, make_settings, fingerprint

    workspace = load_workspace(args.control_workspace)
    directory = ROOT/"runs/isaac-api"
    directory.mkdir(parents=True, exist_ok=True)
    args.token_file.parent.mkdir(parents=True, exist_ok=True)
    if not args.token_file.exists():
        fd = os.open(args.token_file, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(secrets.token_urlsafe(32)+"\n")
    settings = make_settings(workspace, args.token_file.read_text().strip(), read_only=args.read_only,
        max_step_deg=args.max_step_deg, state_hz=args.state_hz, camera_hz=args.camera_hz,
        lease_seconds=args.lease_seconds)
    (directory/"contract.json").write_text(json.dumps(fingerprint(workspace), ensure_ascii=False, indent=2)+"\n")
    # Check before spending time/GPU memory starting Kit; do not disturb the
    # real robot's existing SSH forwards on ports 8000/8001.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((args.host, args.port))
    lock = (ROOT/"runs/isaac-api/server.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)

    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=not args.gui, width=1000, height=700, multi_gpu=False))
    runtime = server = thread = None
    from .bridge import SimulationBridge
    bridge = SimulationBridge()
    try:
        from .runtime import SimulationRuntime
        from .backend import IsaacBackend
        from .app import create_app
        import uvicorn
        import copy

        runtime = SimulationRuntime(app, bridge, settings, ROOT/"runs/isaac-api",
            gui=args.gui, carton=args.carton, carton_physics=args.carton_physics,
            empty_workspace=args.empty_workspace)
        backend = IsaacBackend(settings, bridge)
        api = create_app(settings, backend)
        log_config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
        log_config["handlers"]["default"]["stream"] = "ext://sys.stdout"
        server = uvicorn.Server(uvicorn.Config(api, host=args.host, port=args.port, workers=1,
            loop="asyncio", access_log=False, timeout_graceful_shutdown=5, log_config=log_config))
        thread = threading.Thread(target=server.run, name="f1-api", daemon=True)
        thread.start()
        print(f"F1 ISAAC API http://{args.host}:{args.port}/", flush=True)
        print(f"API token file: {args.token_file.resolve()}", flush=True)
        print(f"Shared API/client: {workspace}; PhysX main thread; startup does not acquire control.", flush=True)
        next_tick = next_frame = time.monotonic()
        while app.is_running() and not server.should_exit and thread.is_alive():
            runtime.step()
            now = time.monotonic()
            if now >= next_frame:
                runtime.render()
                next_frame = time.monotonic()+1/settings.camera_hz
            next_tick = max(next_tick+1/120, time.monotonic()-1/120)
            time.sleep(max(0., next_tick-time.monotonic()))
        if not server.started:
            raise RuntimeError("FastAPI 服务未成功启动，请检查监听端口和启动日志")
    except KeyboardInterrupt:
        pass
    except BaseException as exc:
        bridge.error = str(exc)
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        if runtime:
            runtime.hold("服务关闭")
        bridge.close()
        if server:
            server.should_exit = True
        if thread:
            thread.join(timeout=10)
        if runtime:
            runtime.close()
        app.close(exit_code=1 if bridge.error else 0)
        lock.close()


if __name__ == "__main__":
    main()
