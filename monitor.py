"""Localhost dashboard for F1 and G2 CaP sessions. Requires Python 3.8+."""

import argparse
import atexit
from collections import deque
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
from threading import Event, Lock, Thread
from time import monotonic, time
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
from cap.environment.cartons import MODELS, PREFERENCE, REBOUND_MODELS, canonical_carton, selected_carton

ROOT = Path(__file__).resolve().parent
SELECTION_LOCK = Lock()
DASHBOARD_MODELS = {**MODELS, "custom": "自定义任意尺寸纸箱 (非标准尺寸)"}
RUN_METADATA = {}
METADATA_LOCK = Lock()
CAMERA_RIG_LABELS = {"calibrated_real": "实机相机", "nominal": "标称相机"}
TABLE_LABELS = {"crank_605": "605mm桌", "crank_722": "722mm桌", "legacy": "标准桌"}
APPEARANCE_LABELS = {
    "clear_tape_glare": "透明胶带",
    "heavy_stickers": "多贴纸",
    "kraft_tape_slit": "牛皮纸胶带",
    "stress_adversarial": "极端纹理",
    "legacy_plain": "原版素箱",
}
CONTENTS_LABELS = {"foam_and_wrap": "泡膜", "kraft_insert": "牛皮纸内衬"}
FRAME_ROUTE = re.compile(
    r"/frames/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})/([1-9][0-9]*)/"
    r"(index|[0-9]+-(?:overview|head|left|right)\.jpg|[0-9]+-(?:head|left|right)-depth\.npy)"
)
RUN_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")

# Keep these CLI choices in sync without importing Isaac Sim or the USD builder.
RUN_CHOICES = {
    "robot": ("f1", "g2"),
    "camera_rig": ("calibrated_real", "nominal"),
    "table_model": ("crank_605", "crank_722", "legacy"),
    "carton_physics": ("fixed", "free"),
    "carton": tuple(DASHBOARD_MODELS),
    "carton_appearance": ("legacy_plain", "kraft_clean", "kraft_tape_slit", "clear_tape_glare",
                          "heavy_stickers", "dusty_worn", "stress_adversarial", "random"),
    "carton_contact": ("legacy_contact", "tape_tabs", "warped_flaps", "tabs_and_warp"),
    "carton_contents": ("empty", "foam_and_wrap", "kraft_insert", "random"),
    "lighting": ("legacy", "lab_overhead", "grazing_glare", "low_light_shadow", "random"),
    "sensor_profile": ("none", "calibrated_real", "severe_glare", "domain_random"),
    "f1_policy": ("auto", "standard", "stabilized"),
}
CUSTOM_FIELDS = ("length_mm", "width_mm", "height_mm", "thickness_mm", "outer_flap_mm",
                 "inner_flap_mm", "warp_scale", "tab_length_mm", "tab_curl_mm", "shade", "tape")
CUSTOM_CHOICES = {"shade": ("kraft", "dark", "grey", "white"),
                  "tape": ("bopp", "kraft", "printed", "colored", "none")}
STAGES = {
    "idle": "空闲", "building_carton": "生成自定义纸箱", "starting_sim": "启动 Isaac Sim",
    "running": "推理运行中", "finished": "已完成", "stopped": "已停止", "failed": "执行失败",
}
ACTIVE_STAGES = ("building_carton", "starting_sim", "running")


def validate_run_config(payload):
    if not isinstance(payload, dict):
        raise ValueError("场景配置必须是 JSON 对象")
    allowed = set(RUN_CHOICES) | set(CUSTOM_FIELDS) | {
        "box_yaw_deg", "box_offset_x_mm", "box_offset_y_mm", "table_friction",
        "carton_mass_scale", "seed", "sensor_seed", "camera_hz", "gui", "episodes",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError("未知配置项：" + ", ".join(sorted(unknown)))

    def choice(name, choices, default):
        value = payload.get(name, default)
        if value not in choices:
            raise ValueError(f"{name} 的取值无效")
        return value

    def number(name, low, high, default=None, *, optional=False, positive=False):
        value = payload.get(name, default)
        if optional and value in (None, ""):
            return None
        if type(value) not in (int, float) or not low <= value <= high or (positive and value == 0):
            raise ValueError(f"{name} 必须在 {'(' if positive else '['}{low}, {high}] 范围内")
        return float(value) if value else 0.0

    def integer(name, default, optional=False):
        value = payload.get(name, default)
        if optional and value in (None, ""):
            return None
        if type(value) is not int:
            raise ValueError(f"{name} 必须是整数")
        return value

    g2 = payload.get("robot") == "g2"
    defaults = {
        "camera_rig": "nominal" if g2 else "calibrated_real",
        "table_model": "legacy" if g2 else "crank_605",
        "carton": "f5_rebound",
        "sensor_profile": "none" if g2 else "calibrated_real",
    }
    config = {name: choice(name, choices, defaults.get(name, choices[0]))
              for name, choices in RUN_CHOICES.items()}
    carton = config["carton"]
    if g2 and (config["camera_rig"], config["table_model"], config["carton_physics"]) != (
        "nominal", "legacy", "fixed"
    ):
        raise ValueError("G2 仅支持标称相机、标准工位桌和固定箱体")
    if not g2 and carton != "custom" and carton not in REBOUND_MODELS:
        raise ValueError("F1 需要分段回弹纸箱或自定义纸箱")
    config.update(
        box_yaw_deg=number("box_yaw_deg", -45, 45, 0),
        box_offset_x_mm=number("box_offset_x_mm", -150, 150, 0),
        box_offset_y_mm=number("box_offset_y_mm", -150, 150, 0),
        table_friction=number("table_friction", .05, 2, .35),
        carton_mass_scale=number("carton_mass_scale", .2, 5, 1),
        seed=integer("seed", 7),
        sensor_seed=integer("sensor_seed", None, optional=True),
        camera_hz=integer("camera_hz", 5),
        episodes=integer("episodes", 1),
        gui=payload.get("gui", False),
    )
    if config["camera_hz"] not in (1, 2, 5) or not 1 <= config["episodes"] <= 5:
        raise ValueError("采样频率须为 1、2 或 5 Hz，回合数须为 1–5")
    if type(config["gui"]) is not bool:
        raise ValueError("gui 必须是布尔值")

    appearance = config["carton_appearance"]
    if carton != "custom":
        if "random" in (appearance, config["carton_contents"]):
            raise ValueError("随机纹理和随机填充仅适用于自定义纸箱")
        if any(payload.get(name) not in (None, "") for name in CUSTOM_FIELDS):
            raise ValueError("自定义几何参数仅适用于自定义纸箱")
        return config

    length, width, height = (number(name, 120, 600) for name in CUSTOM_FIELDS[:3])
    thickness = number("thickness_mm", 2, 12, 6)
    if min(length, width, height) <= 3 * thickness:
        raise ValueError("纸箱各边必须大于纸板厚度的三倍")
    outer = number("outer_flap_mm", 0, width / 2 + 1.8, optional=True, positive=True)
    inner = number("inner_flap_mm", 0, length / 2, optional=True, positive=True)
    outer_depth = width / 2 if outer is None else outer
    config.update(
        length_mm=length, width_mm=width, height_mm=height, thickness_mm=thickness,
        outer_flap_mm=outer, inner_flap_mm=inner,
        warp_scale=number("warp_scale", 0, 1.5, 1, positive=True),
        tab_length_mm=number("tab_length_mm", 8, min(16, outer_depth), optional=True),
        tab_curl_mm=number("tab_curl_mm", 3, min(6, outer_depth * .48), optional=True),
    )
    for name, choices in CUSTOM_CHOICES.items():
        value = payload.get(name)
        if value in (None, ""):
            config[name] = None
        elif appearance == "random":
            config[name] = choice(name, choices, None)
        else:
            raise ValueError("纸板色调和胶带覆盖项需要随机纹理")
    return config


def cli_options(items):
    return [arg for name, value in items if value is not None
            for arg in ("--" + name.replace("_", "-"), str(value))]


def custom_options(config):
    return cli_options([(name, config[name]) for name in CUSTOM_FIELDS] + [
        ("appearance", config["carton_appearance"]), ("contact", config["carton_contact"]),
        ("contents", config["carton_contents"]), ("seed", config["seed"]),
    ])


def run_options(config, custom_path):
    names = ("robot", "camera_rig", "carton_physics", "lighting", "sensor_profile", "sensor_seed",
             "table_friction", "carton_mass_scale", "box_yaw_deg", "box_offset_x_mm", "box_offset_y_mm",
             "f1_policy", "episodes", "seed", "camera_hz")
    options = cli_options([(name, config[name]) for name in names] + [("table", config["table_model"])])
    if custom_path is None:
        options += cli_options((name, config[name]) for name in (
            "carton", "carton_appearance", "carton_contact", "carton_contents"
        ))
    else:
        # The USD already has its selected variants, including resolved random choices.
        options += ["--custom-carton", str(custom_path)]
    if config["robot"] == "f1":
        options.append("--attempts")
    if config["gui"]:
        options.append("--gui")
    return options


class RunConflict(Exception):
    pass


class JobManager:
    def __init__(self, root=ROOT, isaac_python=None, runner=subprocess.Popen):
        self.root = Path(root).resolve()
        installed = Path(r"E:\isaac-sim-6.2.0\python.bat")
        self.python = str(isaac_python or os.environ.get("ISAAC_PYTHON") or
                          (installed if installed.is_file() else sys.executable))
        self.runner = runner
        self.lock = Lock()
        self.cancel = Event()
        self.proc = self.worker = None
        self.started = self.ended = None
        self.log = deque(maxlen=80)
        self.job = self._new_job()

    @staticmethod
    def _new_job():
        return dict(job_id=None, status="idle", run_id=None, carton=None, config=None,
                    started_at=None, finished_at=None, exit_code=None, error=None,
                    cached_custom_carton=False)

    def _snapshot(self):
        if self.job["status"] == "starting_sim" and self.job["run_id"]:
            try:
                state = read_state(self._run_folder() / "live.json")
                if state.get("status") in ("running", "finished"):
                    self.job["status"] = "running"
            except (OSError, ValueError):
                pass
        return dict(self.job, stage_label=STAGES[self.job["status"]], log_tail=list(self.log),
                    elapsed_s=round((self.ended or monotonic()) - self.started, 1)
                    if self.started is not None else 0)

    def status(self):
        with self.lock:
            return self._snapshot()

    def start(self, config):
        with self.lock:
            if self.job["status"] in ACTIVE_STAGES:
                raise RunConflict("已有推理任务正在执行，请等待完成或先停止任务")
            self.cancel.clear()
            self.log.clear()
            self.started, self.ended = monotonic(), None
            self.job = self._new_job()
            self.job.update(job_id=uuid4().hex, config=config.copy(), carton=config["carton"],
                            started_at=time(),
                            status="building_carton" if config["carton"] == "custom" else "starting_sim")
            self.worker = Thread(target=self._work, args=(config.copy(),), daemon=True)
            self.worker.start()
            return self._snapshot()

    def _run_folder(self):
        return self.root / "runs" / self.job["run_id"]

    def _execute(self, script, options, *, inference=False):
        with self.lock:
            if self.cancel.is_set():
                return None
            kwargs = {"start_new_session": True} if os.name != "nt" else {}
            proc = self.runner(
                [self.python, script, *options], cwd=str(self.root),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", **kwargs,
            )
            self.proc = proc
        try:
            with proc.stdout:
                for line in proc.stdout:
                    line = line.rstrip()
                    with self.lock:
                        self.log.append(line[-4000:])
                        if inference and line.startswith("RUN "):
                            path = Path(line[4:])
                            if not self.job["run_id"] and RUN_ID.fullmatch(path.name) and (
                                path.parent == self.root / "runs"
                            ):
                                self.job["run_id"] = path.name
                                try:
                                    (path / "studio-config.json").write_text(
                                        json.dumps(self.job["config"], allow_nan=False), encoding="utf-8"
                                    )
                                except OSError as exc:
                                    self.log.append(f"无法保存场景配置：{exc}")
        finally:
            code = proc.wait()
            with self.lock:
                self.proc = None
                self.job["exit_code"] = code
        return code

    def _work(self, config):
        error = None
        try:
            custom = None
            if config["carton"] == "custom":
                options = custom_options(config)
                digest = sha256(json.dumps(options).encode()).hexdigest()[:12]
                custom = self.root / "custom" / "ui_cache" / digest / "carton.usd"
                manifest = custom.with_suffix(".manifest.json")
                cached = custom.is_file() and manifest.is_file()
                with self.lock:
                    self.job["cached_custom_carton"] = cached
                if not cached:
                    # A partial rebuild must never pair a new USD with an old manifest.
                    manifest.unlink(missing_ok=True)
                    code = self._execute("asset/build_carton_materials.py",
                                         ["--custom", *options, "--output", str(custom)])
                    if code != 0 or not (custom.is_file() and manifest.is_file()):
                        manifest.unlink(missing_ok=True)
                        if self.cancel.is_set():
                            return
                        raise RuntimeError("自定义纸箱生成失败，请查看控制台日志")
            with self.lock:
                if self.cancel.is_set():
                    return
                self.job.update(status="starting_sim", exit_code=None)
            code = self._execute("run_cap.py", run_options(config, custom), inference=True)
            if not self.cancel.is_set():
                state = read_state(self._run_folder() / "live.json") if self.job["run_id"] else {}
                if code != 0 or state.get("status") != "finished":
                    raise RuntimeError(state.get("error") or "Isaac Sim 未完成推理，请查看控制台日志")
        except Exception as exc:
            error = str(exc)
        finally:
            with self.lock:
                stopped = self.cancel.is_set()
                if stopped and self.job["run_id"]:
                    path = self._run_folder() / "live.json"
                    try:
                        state = read_state(path)
                        if state.get("status") in ("starting", "running"):
                            state.update(status="stopped", updated=time())
                            temporary = path.with_suffix(".studio.tmp")
                            temporary.write_text(json.dumps(state), encoding="utf-8")
                            temporary.replace(path)
                    except (OSError, ValueError) as exc:
                        self.log.append(f"无法更新回放状态：{exc}")
                self.ended = monotonic()
                self.job.update(status="stopped" if stopped else "failed" if error else "finished",
                                finished_at=time(), error=None if stopped else error)

    def stop(self):
        with self.lock:
            if self.job["status"] not in ACTIVE_STAGES:
                return self._snapshot()
            already_stopping = self.cancel.is_set()
            self.cancel.set()
            proc, worker = self.proc, self.worker
        if proc is not None and not already_stopping:
            self._terminate(proc)
        worker.join(timeout=15)
        return self.status()

    @staticmethod
    def _terminate(proc):
        try:
            if os.name == "nt":
                result = subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                        capture_output=True, timeout=10)
                if result.returncode == 0:
                    return
                proc.terminate()
            else:
                os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            if proc.poll() is None:
                proc.kill()

    def delete(self, run_id):
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise ValueError("运行记录编号无效")
        with self.lock:
            if self.job["status"] in ACTIVE_STAGES and self.job["run_id"] == run_id:
                raise RunConflict("无法删除正在运行的回放")
            references = self.root / "f1_ros2_deploy/tests/replay"
            for fixture in references.glob("*/replay.json"):
                try:
                    saved = read_state(fixture)
                except (OSError, ValueError) as exc:
                    raise RunConflict("无法读取部署测试回放引用，删除已取消") from exc
                if saved.get("run") == run_id:
                    raise RunConflict("此回放被部署测试引用，无法删除")
            runs = self.root / "runs"
            if runs.resolve() != runs:
                raise RunConflict("运行目录指向其他位置，删除已取消")
            path = runs / run_id
            with METADATA_LOCK:
                if not unlink_directory_link(path):
                    if not path.is_dir() or not (path / "live.json").is_file():
                        raise FileNotFoundError("找不到此回放")
                    for folder, directories, _ in os.walk(path, followlinks=False):
                        for name in directories[:]:
                            if unlink_directory_link(Path(folder) / name):
                                directories.remove(name)
                    shutil.rmtree(path)
                RUN_METADATA.pop(path / "live.json", None)


def unlink_directory_link(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        path.unlink()
    elif stat.S_ISDIR(info.st_mode) and (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        path.rmdir()
    else:
        return False
    return True


def read_state(path):
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError("Expected a run state object")
    return state


def run_label(run_id, carton, saved):
    tags = [run_id[:15], str(saved.get("robot", "g2")).upper()]
    camera_rig = saved.get("camera_rig")
    if camera_rig == "calibrated_real":
        tags.append(CAMERA_RIG_LABELS[camera_rig])
    dimensions = saved.get("carton_usd_dimensions_m")
    if carton == "custom" and isinstance(dimensions, list) and len(dimensions) == 3:
        if all(type(value) in (float, int) and isfinite(value) for value in dimensions):
            size = "×".join(str(round(value * 1000)) for value in dimensions) + "mm"
            yaw = saved.get("initial_box_yaw_deg")
            if type(yaw) in (float, int) and yaw and isfinite(yaw):
                size += f" ({yaw:g}°)"
            tags.append(size)
    table = str(saved.get("table_model") or "legacy")
    tags.append(TABLE_LABELS.get(table, table))
    appearance = str(saved.get("carton_appearance") or "legacy_plain")
    carton_tags = [APPEARANCE_LABELS.get(appearance, appearance)]
    if saved.get("carton_contact") == "tabs_and_warp":
        carton_tags.append("卷舌翘曲")
    contents = CONTENTS_LABELS.get(str(saved.get("carton_contents")))
    if contents:
        carton_tags.append(contents)
    if saved.get("lighting") == "grazing_glare":
        carton_tags.append("侧逆强反光")
    physics = saved.get("carton_physics")
    if physics == "free":
        tags.append("自由")
    elif physics == "fixed" and (
        camera_rig == "calibrated_real" or appearance != "legacy_plain" or len(carton_tags) > 1
    ):
        tags.append("固定")
    tags.append("/".join(carton_tags))

    status = saved.get("status")
    history = saved.get("history")
    if status == "finished" and isinstance(history, list) and history:
        last = history[-1]
        if isinstance(last, dict):
            tags.append(f"{last.get('count', 0)}/4成功" if last.get("success") else "未达标")
    elif status in ("starting", "running"):
        tags.append("运行中")
    elif status == "error":
        tags.append("异常")
    elif status == "stopped":
        tags.append("已停止")
    return " · ".join(tags)


def run_metadata(path):
    with METADATA_LOCK:
        info = path.stat()
        signature = info.st_mtime_ns, info.st_size
        cached = RUN_METADATA.get(path)
        if cached is not None and cached[0] == signature:
            return cached[1]
        saved = read_state(path)
        carton = saved.get("carton", "original")
        if carton == "custom" or saved.get("custom_carton"):
            carton = "custom"
        else:
            carton = canonical_carton(carton)
        metadata = carton, run_label(path.parent.name, carton, saved)
        RUN_METADATA[path] = signature, metadata
        return metadata


class Monitor(BaseHTTPRequestHandler):
    jobs = JobManager()

    def send_json(self, code, data):
        payload = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if self.path not in ("/api/carton", "/api/run/start", "/api/run/stop", "/api/run/delete"):
            return self.send_error(404)
        origin = self.headers.get("Origin")
        if origin is not None and origin != "http://" + self.headers.get("Host", ""):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if self.path == "/api/run/stop" and size == 0:
                return self.send_json(200, self.jobs.stop())
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            if not 0 < size <= (128 if self.path == "/api/carton" else 8192):
                raise ValueError("请求大小超出限制")
            data = json.loads(self.rfile.read(size))
            if self.path == "/api/run/start":
                return self.send_json(200, self.jobs.start(validate_run_config(data)))
            if not isinstance(data, dict):
                raise ValueError("请求必须是 JSON 对象")
            if self.path == "/api/run/delete":
                self.jobs.delete(data.get("run_id"))
                return self.send_json(200, {"run_id": data["run_id"], "deleted": True})
            if self.path == "/api/run/stop":
                return self.send_json(200, self.jobs.stop())
            model = data.get("carton")
            if not isinstance(model, str) or model not in DASHBOARD_MODELS:
                raise ValueError("纸箱型号无效")
        except ValueError as exc:
            return self.send_json(400, {"error": str(exc)})
        except RunConflict as exc:
            return self.send_json(409, {"error": str(exc)})
        except FileNotFoundError as exc:
            return self.send_json(404, {"error": str(exc)})
        except OSError as exc:
            return self.send_json(500, {"error": f"运行操作失败：{exc}"})
        if model in MODELS:
            with SELECTION_LOCK:
                PREFERENCE.parent.mkdir(exist_ok=True)
                temp = PREFERENCE.with_suffix(".tmp")
                temp.write_text(json.dumps(model), encoding="utf-8")
                temp.replace(PREFERENCE)
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            payload = (ROOT / "cap/dashboard.html").read_bytes()
            mime = "text/html; charset=utf-8"
        elif url.path == "/api/run/status":
            return self.send_json(200, self.jobs.status())
        elif url.path == "/api/state":
            query = parse_qs(url.query, keep_blank_values=True)
            selected = selected_carton()
            carton = canonical_carton(query.get("carton", [selected])[0])
            if carton not in DASHBOARD_MODELS:
                return self.send_error(400)
            requested = query.get("run", [""])[0]
            runs = {}
            labels = {}
            for path in sorted((ROOT / "runs").glob("*/live.json"), reverse=True):
                run_id = path.parent.name
                try:
                    category, label = run_metadata(path)
                except (OSError, ValueError):
                    if run_id == requested:
                        return self.send_error(503)
                    continue
                if category == carton:
                    runs[run_id] = path
                    labels[run_id] = label
            path = runs.get(requested) if requested else next(iter(runs.values()), None)
            if requested and path is None:
                return self.send_error(404)
            try:
                state = read_state(path) if path else None
            except (OSError, ValueError):
                return self.send_error(503)
            if state is not None:
                state["carton"] = carton
                try:
                    state["studio_config"] = read_state(path.with_name("studio-config.json"))
                except (OSError, ValueError):
                    pass
            payload = json.dumps(
                dict(
                    runs=list(runs),
                    run_labels=labels,
                    state=state,
                    carton=carton,
                    models=DASHBOARD_MODELS,
                    selected=selected,
                )
            ).encode()
            mime = "application/json"
        elif match := FRAME_ROUTE.fullmatch(url.path):
            run, episode, file = match.groups()
            folder = ROOT / "runs" / run / "frames" / episode
            try:
                if file == "index":
                    lines = (
                        (folder / "index.jsonl").read_bytes().splitlines(keepends=True)
                    )
                    frames = [
                        json.loads(line) for line in lines if line.endswith(b"\n")
                    ]
                    if any("angles" not in f for f in frames):
                        log = ROOT / "runs" / run / f"episode-{int(episode):04}.jsonl"
                        if log.is_file():
                            # Old camera indices only recorded timestamps. Use the latest
                            # telemetry at or before each image, never the end-of-run state.
                            samples = [
                                json.loads(line)
                                for line in log.read_bytes().splitlines()
                                if line
                            ]
                            i = -1
                            for frame in frames:
                                while (
                                    i + 1 < len(samples)
                                    and samples[i + 1]["step"] <= frame["step"]
                                ):
                                    i += 1
                                if i >= 0 and "angles" not in frame:
                                    for key in (
                                        "angles",
                                        "peaks",
                                        "qualified",
                                        "contacts",
                                        "invalid",
                                        "rebound",
                                    ):
                                        if key in samples[i]:
                                            frame[key] = samples[i][key]
                    payload = json.dumps(frames).encode()
                    mime = "application/json"
                else:
                    payload = (folder / file).read_bytes()
                    mime = "application/octet-stream" if file.endswith(".npy") else "image/jpeg"
            except FileNotFoundError:
                return self.send_error(404)
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header(
            "Cache-Control",
            "private, max-age=86400, immutable"
            if mime in ("image/jpeg", "application/octet-stream") else "no-store",
        )
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    port = parser.parse_args().port
    atexit.register(Monitor.jobs.stop)
    with ThreadingHTTPServer(("127.0.0.1", port), Monitor) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
