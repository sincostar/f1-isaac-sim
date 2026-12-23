"""Shared hardware planners, verified against actual simulated link feedback."""
from collections import OrderedDict
import copy
import threading
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from robot_demo.server.endpoint import EndpointPlanner, pose_data
from robot_demo.server.perception import HeadPerception


class IsaacEndpointPlanner(EndpointPlanner):
    def measured(self, part, offset=(0, 0, 0)):
        state, predicted, data = super().measured(part, offset)
        actual = np.asarray(state["simulation"]["flange_in_base"][part])
        distance = float(np.linalg.norm(actual[:3, 3] - predicted[:3, 3]) * 1000)
        rotation = float(np.degrees(Rotation.from_matrix(predicted[:3, :3].T @ actual[:3, :3]).magnitude()))
        check = {"position_mm": distance, "rotation_deg": rotation, "source": "PhysX / URDF"}
        if distance > 1 or rotation > .1:
            raise ValueError("仿真 / 真机 API 模型 FK 不一致：" + str(check))
        data.update(pose_data(actual, offset), sdk_fk_check=check)
        return state, actual, data


class IsaacHeadPerception(HeadPerception):
    def __init__(self, backend):
        self.backend = backend
        self.model = backend.endpoint.model
        self.lock = threading.RLock()
        self.cache = OrderedDict()
        self.capture_lock = threading.Lock()
        self.native_capture_lock = threading.Lock()
        self.last_by_options = OrderedDict()
        self.sequence = 0
        self.source = None
        self.candidate = {"session_id": "isaac-usd-optical-extrinsics"}
        packet = self._packet()
        head, _ = self.model.fk(packet["positions"], "head")
        self.G_T_C = np.linalg.inv(head) @ packet["B_T_C"]

    def _packet(self):
        with self.backend.bridge.lock:
            packet = copy.deepcopy(self.backend.bridge.head)
        if packet is None or time.monotonic() - packet["received"] > 2:
            raise ValueError("等待新鲜的仿真 RGB-D")
        return packet

    def raw(self):
        packet = self._packet()
        head, _ = self.model.fk(packet["positions"], "head")
        predicted = head @ self.G_T_C
        if not np.allclose(predicted, packet["B_T_C"], atol=1e-4):
            raise ValueError("头部相机 FK 与仿真采集时位姿不一致")
        common = dict(info=packet["info"], frame_id="head_color_optical_frame",
                      stamp=packet["stamp"], received=packet["received"])
        color = SimpleNamespace(**common, image=packet["bgr"], encoding="bgr8")
        depth = SimpleNamespace(**common, image=packet["depth"], encoding="32FC1")
        return (color, depth, np.eye(4), {"positions": packet["positions"]},
                {"joint_image_skew_ms": 0., "stationary_jitter_deg": 0.,
                 "source": "same_physics_tick", "simulation_step": packet["step"]}, None)
