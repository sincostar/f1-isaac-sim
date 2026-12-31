from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim2real.config import load_config
from sim2real.model import Kinematics
from sim2real.rpc_client import RPCClient
from sim2real.robot import Robot
from .packets import calibration, images, snapshot, point_cloud

API = dict(api_version="1.0")
IDENTITY = dict(**API, instance_id="ipc", control_epoch=7)
SIDES = ("left", "right")


def obs(stamp, **value):
    return dict(
        source=dict(quality="VALID", provenance="valid", age_ms=1, stamp_ns=stamp), value=value
    )


class Server:
    def __init__(self):
        self.cfg = load_config(poll_s=0.001)
        self.model = Kinematics(self.cfg, live=True)
        self.cal = calibration(self.model, self.cfg)
        self.stamp = 100
        self.mode = "control"
        self.log = []
        self.errors = []
        self.active = None
        self.phase = "SUCCEEDED"
        self.last_sample = {}
        self.fault = {}
        self.change = lambda path, response: None
        self.picture = None
        self.opening = dict(left=0.0, right=0.0)
        self.recovering = False

    def state(self):
        self.stamp += 1
        k, stamp = self.model, self.stamp
        frames = k.fk(k.q, base=True)
        devices = {}
        for key, size in (("head", 3), ("body", 5)):
            joints = [k.q[k.names.index(f"{key}_joint_{i+1}")] for i in range(size)]
            devices[key] = dict(joints=obs(stamp, position=joints))
        for side in SIDES:
            s, part = side[0], side + "_arm"
            tf = frames[f"AR10_10_08{s.upper()}_W4C1C15_flan_link"]
            quat = Rotation.from_matrix(tf[:3, :3]).as_quat()
            pose = [*tf[:3, 3], quat[3], *quat[:3]]
            joints = k.q[k.arm[s]].tolist()
            devices[part] = dict(
                joints=obs(stamp, position=joints), pose=obs(stamp, values=pose, frame="base_link")
            )
            devices[side + "_gripper"] = dict(
                gripper_state=obs(
                    stamp, side=side, initialized=True, opening=self.opening[side], motion="arrived"
                )
            )
            base = dict(
                part=part, axis_order=list(range(7)), joints=joints, pose=pose, frame="base_link"
            )
            self.last_sample[part] = dict(
                instance_id="ipc",
                sample_id=part + str(stamp),
                control_epoch=7,
                policy_version="p1",
                valid_for_ms=149.0,
                baseline=base,
            )
        ready = self.mode == "control" and not self.recovering
        return dict(
            **API,
            service=dict(
                instance_id="ipc",
                mode=self.mode,
                backend="hardware",
                stage="CONTROL_READY" if self.mode == "control" else "STOP_VERIFICATION",
                observation_ready=True,
                generated_at="2026-12-30T12:00:00Z",
            ),
            powered=True,
            devices=devices,
            control_samples=self.last_sample.copy() if ready else {},
            execution=obs(stamp, command="IDLE", stop="OPEN" if ready else "HALTED"),
            features=dict(
                control=ready, task_management=True, independent_halt=True, manual_recovery=True
            ),
            recovery=dict(
                supported=True,
                halt_id="h1",
                eligible=self.recovering,
                stop="HALTED",
                command="IDLE",
                old_work_drained=True,
                blockers=[],
            ),
            control=dict(available=ready, lifecycle_ready=ready, control_epoch=7),
        )

    def limits(self):
        def policy(**rules):
            return dict(version="p1", source="site_policy", evidence="fixture", rules=rules)

        parts = {}
        for side in SIDES:
            part = side + "_arm"
            ctrl = dict(status="VALID", part=part, joint_bounds=[[-7, 7]] * 7, age_ms=5)
            rules = policy(
                part=part,
                allowed_axes=list(range(7)),
                path_bounds_source="controller",
                max_speed_scale=0.02,
                max_joint_step=0.1,
                max_joint_delta=0.12,
                joint_bounds=None,
                joint_tolerance=0.001,
                max_ik_joint_jump=0.1,
                max_translation_delta=0.02,
                max_translation_step=0.01,
                max_rotation_delta=0.2,
                max_rotation_step=0.1,
                position_tolerance=0.001,
                orientation_tolerance=0.01,
                fk_position_tolerance=0.001,
                fk_orientation_tolerance=0.01,
            )
            parts[part] = dict(quality="VALID", controller=ctrl, policy=rules)
            parts[side + "_gripper"] = dict(
                quality="UNKNOWN",
                controller=None,
                policy=policy(sides=list(SIDES), opening_bounds=[0, 100], max_opening_delta=25),
            )
        return dict(**API, parts=parts)

    def tcp(self, part):
        frame = dict(translation_m=[0.0, 0.0, 0.0], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
        presets = [
            dict(name=p, label=p, calibrated=False, source="fixture", **frame)
            for p in ("factory", "gripper_center")
        ]
        return dict(
            **IDENTITY,
            current_preset="factory",
            preset_revision="rev",
            part=part,
            current=obs(self.stamp, part=part, configured=False, tcp=frame),
            writable=False,
            presets=presets,
        )

    def submit(self, path, body):
        assert self.active is None and body["control_epoch"] == 7
        if path == "motion":
            action = body["action"]
            part = action["part"]
            assert action["kind"] == "joint_target" and set(action) == {"kind", "part", "values"}
            sample = self.last_sample[part]
            assert self.log[-2][1] == "state"
            assert body == dict(
                action=action,
                speed_scale=0.02,
                **{
                    key: sample[key]
                    for key in ("instance_id", "sample_id", "baseline", "control_epoch")
                },
            )
            delta = np.abs(np.array(action["values"]) - sample["baseline"]["joints"])
            assert delta.max() <= min(0.1, np.radians(self.cfg["max_step_deg"])) + 1e-12
        else:
            side = path.split("/")[1]
            assert path == f"grippers/{side}/opening" and side in SIDES
            assert set(body) == {"control_epoch", "opening_percent"}
            assert abs(body["opening_percent"] - self.opening[side]) <= 25
            part = side + "_gripper"
        self.active = dict(**IDENTITY, task_id="ipc." + str(len(self.log)))
        self.part, self.body, self.polled = part, body, False
        return self.active

    def task(self, path):
        assert path == "tasks/" + self.active["task_id"]
        phase = self.phase if self.polled else "EXECUTING"
        self.polled = True
        task = dict(
            **self.active,
            phase=phase,
            dispatch_committed=True,
            dispatch_decision="COMMITTED",
            sdk_job_id="job",
            cancel_requested=False,
            policy_version="p1",
            execution=None,
        )
        if phase == "SUCCEEDED":
            seg = dict(index=0, part=self.part, write_status="ACCEPTED", completed=True)
            task["execution"] = dict(
                segments=[seg],
                completed_segments=[0],
                has_unknown_result=False,
                current_segment=None,
                not_started_segments=[],
            )
            if "action" in self.body:
                self.model.q[self.model.arm[self.part[0]]] = self.body["action"]["values"]
            else:
                self.opening[self.part.split("_")[0]] = self.body["opening_percent"]
            self.active = None
        return task

    def handle(self, method, url, body):
        assert url.startswith("/api/v1/")
        path = url[len("/api/v1/") :]
        self.log.append((method, path, body))
        status, media = 200, "application/json"
        assert (method == "POST") == (body is not None)
        if path in self.fault:
            status = self.fault[path]
            if status == "timeout":
                time.sleep(0.35)
                status = 500
            return status, media, b'{"api_version":"1.0","code":"TEST","message":"test"}'
        if path == "state":
            data = self.state()
        elif path == "limits":
            data = self.limits()
        elif path.startswith("tools/"):
            assert path.endswith("/tcp") and method == "GET"
            data = self.tcp(path.split("/")[1])
        elif path == "motion" or path.startswith("grippers/"):
            status, data = 202, self.submit(path, body)
        elif path.startswith("tasks/"):
            data = self.task(path)
        elif path == "halt":
            assert body == {}
            data = dict(**IDENTITY, confirmed=True, halt_id="h1", stop="HALTED")
        elif path == "control/recover":
            assert body == dict(
                instance_id="ipc",
                halt_id="h1",
                control_epoch=7,
                request_id=body["request_id"],
                acknowledge_site_checked=True,
                acknowledge_new_commands_only=True,
            )
            self.result = dict(
                **IDENTITY,
                requested_epoch=7,
                halt_id="h1",
                request_id=body["request_id"],
                phase="RECOVERING",
                sdk_recovered=False,
                accepting_new_commands=False,
                current={},
            )
            status, data = 202, self.result
        elif path.startswith("control/recovery/"):
            assert path.split("/")[-1] == self.result["request_id"]
            data = dict(
                self.result,
                phase="SUCCEEDED",
                control_epoch=8,
                sdk_recovered=True,
                accepting_new_commands=True,
            )
        elif path == "cameras/calibrations":
            data = self.cal
        elif path == "images?stream=both":
            return 200, "application/vnd.f1.images.v1", images()
        elif path == "observations/snapshot":
            assert body["include_joints"] is False and body["include_depth"] is True
            assert body["synchronization"] == "best_effort" and set(body["cameras"]) == set(
                self.cal["cameras"]
            )
            return (
                200,
                "application/vnd.f1.snapshot.v1",
                snapshot(self.cal, self.stamp, self.picture),
            )
        elif path == "observations/point-cloud":
            assert set(body) == {"camera", "stride", "max_points"}
            data = point_cloud(body["camera"], body["stride"])
        else:
            raise AssertionError(path)
        self.change(path, data)
        return status, media, json.dumps(data, allow_nan=False).encode()


@contextmanager
def serve():
    site = Server()

    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            try:
                body = (
                    json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if self.command == "POST"
                    else None
                )
                status, media, raw = site.handle(self.command, self.path, body)
            except Exception as exc:
                site.errors.append(exc)
                self.send_error(500)
                return
            try:
                self.send_response(status)
                if status == 307:
                    self.send_header("Location", "/api/v1/state")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Content-Type", media)
                self.end_headers()
                self.wfile.write(raw)
            except ConnectionError:
                pass

        do_GET = do_POST = respond

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        site.url = "http://127.0.0.1:" + str(server.server_port)
        site.cfg["base_url"] = site.url
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield site
        finally:
            server.shutdown()
            thread.join()
            assert not site.errors, site.errors


@pytest.fixture
def site():
    with serve() as running:
        yield running


@pytest.fixture
def robot(site):
    with RPCClient(site.url) as client:
        yield Robot(client, site.cfg, execute=True)


@pytest.fixture
def inference(monkeypatch):
    # Keep the actual camera geometry, segmentation preprocessing, RANSAC,
    # robot masking and VisualCarton. Only the network logits are synthetic.
    class Session:
        def run(self, outputs, inputs):
            x = inputs["rgbd"]
            assert x.shape == (1, 6, 160, 256)
            return [np.where(x[:, 4:5] > 0.1, 10.0, -10.0).astype("f")]

    monkeypatch.setattr("cap.robot.carton_seg.session", Session)
