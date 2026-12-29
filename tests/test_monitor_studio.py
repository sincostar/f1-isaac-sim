import io
import json
import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Barrier, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import monitor


STANDARD = {
    "robot": "f1", "camera_rig": "calibrated_real", "table_model": "crank_605",
    "carton_physics": "fixed", "carton": "f4_rebound", "carton_appearance": "heavy_stickers",
    "carton_contact": "legacy_contact", "carton_contents": "empty", "lighting": "lab_overhead",
    "sensor_profile": "calibrated_real", "box_yaw_deg": 3, "seed": 7, "camera_hz": 5,
}
CUSTOM = dict(STANDARD, carton="custom", length_mm=320, width_mm=240, height_mm=210,
              carton_appearance="random", carton_contents="random", shade="grey", tape="bopp")
RUN = "20261229-012345-abcdef"
FIXTURE = "20261221-135523-0ef846"
OTHER = "20261229-012345-abcde0"


class FakeProcess(io.IOBase):
    def __init__(self):
        self.stdout = self
        self.lines = Queue()
        self.code = None

    def __iter__(self):
        return iter(self.lines.get, None)

    def write_line(self, line):
        self.lines.put(line + "\n")

    def finish(self, code=0):
        self.code = code
        self.lines.put(None)

    def wait(self):
        return self.code


class MonitorStudioTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.commands = Queue()
        self.jobs = monitor.JobManager(self.root, isaac_python="test-isaac", runner=self.runner)
        self.server = monitor.ThreadingHTTPServer(("127.0.0.1", 0), monitor.Monitor)
        self.addCleanup(self.server.server_close)
        for name, value, target in (
            ("ROOT", self.root, monitor), ("RUN_METADATA", {}, monitor),
            ("jobs", self.jobs, monitor.Monitor), ("_terminate", lambda proc: proc.finish(1), self.jobs),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.pump = Thread(target=self.server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        self.pump.start()
        self.addCleanup(self.pump.join)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.jobs.stop)

    def runner(self, argv, **kwargs):
        proc = FakeProcess()
        self.commands.put((argv, kwargs, proc))
        return proc

    def request(self, path, data=None, **headers):
        body = None if data is None else json.dumps(data).encode()
        url = f"http://127.0.0.1:{self.server.server_port}{path}"
        request = Request(url, data=body, headers={"Content-Type": "application/json", **headers})
        try:
            result = urlopen(request, timeout=5)
        except HTTPError as error:
            result = error
        with result:
            payload = result.read()
            if result.headers.get_content_type() == "application/json" and payload:
                payload = json.loads(payload)
            return result.code, payload

    def wait_status(self, expected, run_id=None):
        deadline = monotonic() + 5
        while monotonic() < deadline:
            code, job = self.request("/api/run/status")
            self.assertEqual(code, 200)
            if job["status"] == expected and (not run_id or job["run_id"] == run_id):
                return job
            sleep(.01)
        self.fail(f"Expected {expected}, got {job}")

    def save_run(self, run_id=RUN, **updates):
        path = self.root / "runs" / run_id
        path.mkdir(parents=True, exist_ok=True)
        live = path / "live.json"
        state = dict(run=run_id, carton="f4_rebound", robot="f1", status="finished", **updates)
        temporary = live.with_suffix(".tmp")
        temporary.write_text(json.dumps(state), encoding="utf-8")
        temporary.replace(live)
        return path

    def set_replay_status(self, path, status):
        live = path / "live.json"
        data = json.loads(live.read_text(encoding="utf-8"))
        data["status"] = status
        temporary = live.with_suffix(".tmp")
        temporary.write_text(json.dumps(data), encoding="utf-8")
        temporary.replace(live)

    def test_valid_presets_and_exact_defaults(self):
        f1 = monitor.validate_run_config(STANDARD)
        self.assertEqual(f1["table_friction"], .35)
        self.assertEqual(f1["episodes"], 1)
        self.assertIsNone(f1["sensor_seed"])
        self.assertFalse(f1["gui"])
        g2 = monitor.validate_run_config({"robot": "g2", "carton": "f2s_original"})
        self.assertEqual((g2["camera_rig"], g2["table_model"], g2["carton_physics"]),
                         ("nominal", "legacy", "fixed"))
        self.assertNotIn("--attempts", monitor.run_options(g2, None))
        custom = monitor.validate_run_config(CUSTOM)
        self.assertEqual(custom["length_mm"], 320)
        self.assertEqual(custom["thickness_mm"], 6)
        self.assertEqual(custom["warp_scale"], 1)
        self.assertIn("--gui", monitor.run_options(dict(f1, gui=True), None))
        self.assertEqual(monitor.validate_run_config(dict(STANDARD, sensor_seed=""))["sensor_seed"], None)

    def test_rejects_invalid_coupling_and_bounds_via_http(self):
        invalid = [
            dict(STANDARD, robot="g2"), dict(robot="g2", table_model="crank_722"),
            dict(robot="g2", carton_physics="free"), dict(STANDARD, carton="rebound"),
            dict(STANDARD, carton="original"), dict(STANDARD, carton_appearance="random"),
            dict(STANDARD, carton_contents="random"), dict(STANDARD, thickness_mm=6),
            dict(STANDARD, camera_hz=0), dict(STANDARD, camera_hz=True), dict(STANDARD, f1_policy="x"),
            dict(STANDARD, seed=1.5), dict(STANDARD, gui=1), dict(STANDARD, sensor_profile=[]),
            dict(STANDARD, episodes=6), dict(STANDARD, sensor_seed=True), dict(STANDARD, box_yaw_deg=46),
            dict(STANDARD, box_offset_x_mm=float("nan")), dict(STANDARD, box_offset_y_mm=151),
            dict(STANDARD, table_friction=float("inf")), dict(STANDARD, table_friction=.049),
            dict(STANDARD, carton_mass_scale=5.1), dict(STANDARD, carton_mass_scale=.19),
            dict(CUSTOM, length_mm=601), dict(CUSTOM, width_mm=119), dict(CUSTOM, height_mm="210"),
            dict(CUSTOM, thickness_mm=13), dict(CUSTOM, outer_flap_mm=122),
            dict(CUSTOM, inner_flap_mm=161), dict(CUSTOM, inner_flap_mm=0),
            dict(CUSTOM, tab_length_mm=7), dict(CUSTOM, tab_length_mm=12, outer_flap_mm=10),
            dict(CUSTOM, tab_curl_mm=5, outer_flap_mm=10), dict(CUSTOM, warp_scale=0),
            dict(CUSTOM, warp_scale=1.51), dict(CUSTOM, carton_appearance="kraft_clean"),
            dict(CUSTOM, shade="black"), dict(CUSTOM, tape="other"),
            dict(STANDARD, hinge_seed="7"), ["not", "an", "object"],
        ]
        for payload in invalid:
            with self.subTest(payload=payload):
                code, response = self.request("/api/run/start", payload)
                self.assertEqual(code, 400)
                self.assertTrue(response["error"])
        self.assertTrue(self.commands.empty())

    def test_single_gpu_concurrent_start_and_protected_active_run(self):
        barrier = Barrier(2)
        results = Queue()

        def start():
            barrier.wait()
            results.put(self.request("/api/run/start", STANDARD)[0])

        contenders = [Thread(target=start) for _ in range(2)]
        for thread in contenders:
            thread.start()
        for thread in contenders:
            thread.join(timeout=5)
        self.assertEqual(sorted(results.get(timeout=2) for _ in contenders), [200, 409])
        argv, kwargs, proc = self.commands.get(timeout=2)
        self.assertEqual(argv[:2], ["test-isaac", "run_cap.py"])
        self.assertIn("--attempts", argv)
        for absent in ("--gui", "--hinge-seed", "--frames-root", "--sensor-seed"):
            self.assertNotIn(absent, argv)
        self.assertEqual(kwargs["cwd"], str(self.root))
        self.assertEqual(kwargs["encoding"], "utf-8")
        self.assertFalse(kwargs.get("shell"))
        run = self.save_run()
        self.set_replay_status(run, "starting")
        proc.write_line(f"RUN {run}")
        self.wait_status("starting_sim", RUN)
        self.assertEqual(self.request("/api/run/delete", {"run_id": RUN})[0], 409)
        self.set_replay_status(run, "running")
        self.wait_status("running")
        self.assertEqual(self.request("/api/run/stop", {})[1]["status"], "stopped")
        replay = self.request("/api/state?carton=f4_rebound&run=" + RUN)[1]["state"]
        self.assertEqual(replay["status"], "stopped")
        self.assertEqual(replay["studio_config"]["box_yaw_deg"], 3)

    def test_custom_cache_miss_then_hit_and_finished(self):
        code, started = self.request("/api/run/start", CUSTOM)
        self.assertEqual((code, started["status"]), (200, "building_carton"))
        argv, _, builder = self.commands.get(timeout=2)
        self.assertEqual(argv[:3], ["test-isaac", "asset/build_carton_materials.py", "--custom"])
        self.assertEqual(argv[argv.index("--shade") + 1], "grey")
        self.assertEqual(argv[argv.index("--appearance") + 1], "random")
        asset = Path(argv[argv.index("--output") + 1])
        self.assertRegex(asset.parent.name, r"^[0-9a-f]{12}$")
        self.assertEqual(asset.parents[1], self.root / "custom" / "ui_cache")
        asset.parent.mkdir(parents=True)
        asset.write_bytes(b"USD")
        asset.with_suffix(".manifest.json").write_text("{}", encoding="utf-8")
        builder.finish()

        argv, _, proc = self.commands.get(timeout=2)
        self.assertEqual(argv[argv.index("--custom-carton") + 1], str(asset))
        self.assertNotIn("--carton-appearance", argv)
        self.assertNotIn("--carton-contents", argv)
        self.wait_status("starting_sim")
        run = self.save_run(custom_carton=str(asset))
        self.set_replay_status(run, "running")
        proc.write_line(f"RUN {run}")
        for i in range(90):
            proc.write_line(str(i))
        self.wait_status("running", RUN)
        self.set_replay_status(run, "finished")
        proc.finish()
        job = self.wait_status("finished")
        self.assertEqual((job["exit_code"], job["cached_custom_carton"]), (0, False))
        self.assertEqual(job["log_tail"], [str(i) for i in range(10, 90)])
        self.assertIn(RUN, self.request("/api/state?carton=custom")[1]["runs"])

        self.assertEqual(self.request("/api/run/start", dict(CUSTOM, box_yaw_deg=-4))[0], 200)
        argv, _, proc = self.commands.get(timeout=2)
        self.assertEqual(argv[1], "run_cap.py")
        self.assertEqual(argv[argv.index("--custom-carton") + 1], str(asset))
        self.assertTrue(self.wait_status("starting_sim")["cached_custom_carton"])
        self.assertEqual(self.request("/api/run/stop", {})[1]["status"], "stopped")

    def test_custom_builder_can_be_cancelled_or_fail(self):
        self.request("/api/run/start", CUSTOM)
        self.commands.get(timeout=2)
        self.wait_status("building_carton")
        self.assertEqual(self.request("/api/run/stop", {})[1]["status"], "stopped")
        self.assertTrue(self.commands.empty())
        self.request("/api/run/start", CUSTOM)
        _, _, builder = self.commands.get(timeout=2)
        builder.finish(8)
        job = self.wait_status("failed")
        self.assertEqual(job["exit_code"], 8)
        self.assertTrue(job["error"])
        self.assertTrue(self.commands.empty())

    def test_replay_deletion_and_junction_safety(self):
        fixture = self.root / "f1_ros2_deploy" / "tests" / "replay" / "f4" / "replay.json"
        fixture.parent.mkdir(parents=True)
        fixture.write_text(json.dumps({"run": FIXTURE}), encoding="utf-8")
        self.save_run(FIXTURE)
        for invalid in ("../" + RUN, RUN + "\n", "carton-selection.json", "phase3a_seg_data", "tcp", None):
            self.assertEqual(self.request("/api/run/delete", {"run_id": invalid})[0], 400)
        self.assertEqual(self.request("/api/run/delete", {"run_id": FIXTURE})[0], 409)
        self.assertTrue((self.root / "runs" / FIXTURE).is_dir())

        path = self.save_run()
        external = self.root / "external"
        external.mkdir()
        sentinel = external / "live.json"
        sentinel.write_text("keep", encoding="utf-8")
        if os.name == "nt":
            from _winapi import CreateJunction
            CreateJunction(str(external), str(path / "frames"))
            CreateJunction(str(external), str(path.parent / OTHER))
        else:
            (path / "frames").symlink_to(external, target_is_directory=True)
            (path.parent / OTHER).symlink_to(external, target_is_directory=True)
        self.assertIn(RUN, self.request("/api/state?carton=f4_rebound")[1]["runs"])
        self.assertIn(path / "live.json", monitor.RUN_METADATA)
        self.assertEqual(self.request("/api/run/delete", {"run_id": RUN})[0], 200)
        self.assertEqual(self.request("/api/run/delete", {"run_id": OTHER})[0], 200)
        self.assertFalse(path.exists())
        self.assertFalse((path.parent / OTHER).exists())
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        self.assertNotIn(path / "live.json", monitor.RUN_METADATA)
        self.assertNotIn(RUN, self.request("/api/state?carton=f4_rebound")[1]["runs"])
        self.assertEqual(self.request("/api/run/delete", {"run_id": RUN})[0], 404)

    def test_foreign_origin_rejected_on_every_post(self):
        for endpoint in ("/api/carton", "/api/run/start", "/api/run/stop", "/api/run/delete"):
            with self.subTest(endpoint=endpoint):
                self.assertEqual(self.request(endpoint, {}, Origin="https://foreign.example")[0], 403)
        self.assertTrue(self.commands.empty())

    def test_frame_index_rgb_and_mounted_depth(self):
        folder = self.save_run() / "frames" / "1"
        folder.mkdir(parents=True)
        index = {"episode": 1, "step": 24, "angles": {}, "observation": {
            "head": {"rgb": "24-head.jpg", "depth": "24-head-depth.npy", "shape": [1, 1]}
        }}
        (folder / "index.jsonl").write_text(json.dumps(index) + "\n", encoding="utf-8")
        (folder / "24-head.jpg").write_bytes(b"jpeg")
        (folder / "24-head-depth.npy").write_bytes(b"depth")
        base = f"/frames/{RUN}/1/"
        self.assertEqual(self.request(base + "index"), (200, [index]))
        self.assertEqual(self.request(base + "24-head.jpg"), (200, b"jpeg"))
        self.assertEqual(self.request(base + "24-head-depth.npy"), (200, b"depth"))
        self.assertEqual(self.request(base + "24-overview-depth.npy")[0], 404)


if __name__ == "__main__":
    unittest.main()
