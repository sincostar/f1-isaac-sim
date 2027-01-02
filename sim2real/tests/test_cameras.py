from __future__ import annotations

import hashlib
from unittest.mock import Mock

import numpy as np
import pytest

from sim2real.rpc_client import RPCClient
from sim2real.wire import decode_images, decode_snapshot
from sim2real.perception import Cameras
from sim2real.policy import Shadow, ShadowCarton, policy_f1_free
from cap.robot.attempts import Attempts
from cap.robot.clearance import world_boxes
from cap.robot.flap_vision import FLAPS, VisualCarton
from cap.robot.carton_seg import CartonSegmenter
from .conftest import serve
from .packets import calibration, images, snapshot, H, W


def test_split_wire(site):
    with serve() as camera, RPCClient(site.url, camera.url) as client:
        client.state()
        cal = client.calibrations()
        assert cal["cameras"]["head"]["serial"] == site.cfg["camera_serials"]["head"]
        for packet in (client.images(), client.snapshot()):
            for name in ("head", "left_wrist", "right_wrist"):
                rgb = packet.arrays[name, "color"]
                assert rgb.shape == (H, W, 3)
                np.testing.assert_allclose(rgb[0, 0], [180, 100, 30], atol=3)
                z = packet.arrays[name, "depth"]
                assert z.dtype == np.dtype("<f4") and z[0, 1] == 1 and np.isnan(z[0, 0])
                assert not packet.arrays[name, "valid_mask"][0, 0]
        assert client.point_cloud("head")["xyz_m"] == [[0, 0, 1]]
        assert [path for _, path, _ in site.log] == ["state"]
        assert [p for _, p, _ in camera.log] == [
            "cameras/calibrations",
            "images?stream=both",
            "observations/snapshot",
            "observations/point-cloud",
        ]


@pytest.mark.parametrize(
    "bad", ["header", "truncated", "trailing", "hash", "mask", "reference", "count", "unit"]
)
def test_binary_integrity(site, bad):
    def edit(meta, raw):
        if bad == "mask":
            raw[2] = b"\x01" + raw[2][1:]
            meta["buffers"][2]["sha256"] = hashlib.sha256(raw[2]).hexdigest()
        if bad == "reference":
            meta["cameras"]["head"]["color"]["buffer"] = "left_wrist:color"
        if bad == "count":
            meta["cameras"]["head"]["depth_info"]["pixel_counts"]["valid"] = 1

    data = snapshot(site.cal, 42, edit)
    if bad == "hash":
        data = data[:-1] + b"\x00"
    if bad == "header":
        data = b"F1I1" + data[4:]
    if bad == "truncated":
        data = data[:-5]
    if bad == "trailing":
        data += b"x"
    if bad == "unit":
        with pytest.raises(ValueError):
            decode_images(images().replace(b'"depth_unit": "m"', b'"depth_unit": "X"'))
        return
    with pytest.raises(ValueError):
        decode_snapshot(data)


def test_segmentation_and_live_refresh(site, robot, inference):
    robot.verify()
    c = Cameras(robot)
    visual = c.localize()
    assert isinstance(c.seg, CartonSegmenter) and isinstance(visual, VisualCarton)
    assert set(c.origins) == {"head", "left", "right"}
    assert c.seg.plane.support > 300 and abs(visual.table_z - 0.722) < 0.001
    np.testing.assert_allclose(visual.center, [0.65, 0.4], atol=0.002)
    np.testing.assert_allclose(visual.dimensions, [0.4, 0.3, 0.3], atol=0.01)
    visual.refresh_pose()
    assert sum(p == "observations/snapshot" for _, p, _ in site.log) == 2


def test_capture_masks_head_in_camera_joint_convention(site, robot, inference, monkeypatch):
    site.model.q[site.model.names.index("head_joint_3")] = 0.2
    site.cal = calibration(site.model, site.cfg)
    robot.verify()
    head = robot.links.index("Head_link")
    # The bundled mask covers the arms and grippers. Add a head box to expose sign drift.
    bounds = {**robot.perception_bounds, head: (np.zeros(3), np.full(3, 0.01))}
    monkeypatch.setattr(robot, "perception_bounds", bounds)
    camera = Cameras(robot)
    extract = Mock(wraps=camera.seg.extract)
    monkeypatch.setattr(camera.seg, "extract", extract)

    camera.capture()

    q = site.model.q
    expected = world_boxes(robot.transforms(q, collision=True), bounds)[head]
    unsigned = world_boxes(robot.transforms(q), bounds)[head]
    np.testing.assert_allclose(expected[1], robot.fk(q, camera=True)["Head_link"][:3, :3])
    assert not np.allclose(expected[1], unsigned[1])
    assert extract.call_count == 3
    head_box_index = list(bounds).index(head)
    for call in extract.call_args_list:
        head_box = call.args[-2][head_box_index]
        for actual, wanted in zip(head_box, expected):
            np.testing.assert_allclose(actual, wanted)


def test_shadow_left_edge_uses_empty_clouds(site, robot, inference, monkeypatch):
    robot.verify()
    visual = Cameras(robot).localize()
    center = visual.center.copy()
    live_clouds = Mock(wraps=visual.clouds)
    monkeypatch.setattr(visual, "clouds", live_clouds)
    replay = ShadowCarton(visual, {"reset": {"angles": dict.fromkeys(FLAPS, 0.0)}})
    shadow = Shadow(robot, replay)
    events = []
    opening = policy_f1_free.StabilizedOpening(
        shadow, replay, Attempts(shadow, replay, events.append)
    )
    log_start = len(site.log)

    clouds = replay.clouds()
    assert opening.left_edge_offset() == 0.0

    live_clouds.assert_not_called()
    assert not any(p == "observations/snapshot" for _, p, _ in site.log[log_start:])
    assert set(clouds) == {"head", "left", "right"}
    assert all(c.shape == (0, 3) and c.dtype == np.dtype(float) for c in clouds.values())
    np.testing.assert_array_equal(visual.center, center)
    assert events[-1]["result"] == "uncertain"


def patch_points(visual, flap, degrees, *, edge=False):
    inward, tangent = visual.panel_axes(flap)
    a = np.deg2rad(degrees)
    r, t = np.meshgrid(np.linspace(0.04, 0.13, 20), np.linspace(0.04, 0.12, 18))
    if edge:
        t[:] = 0.09
    radial = np.cos(a) * inward + [0, 0, np.sin(a)]
    return visual.hinge_position(flap) + r.reshape(-1, 1) * radial + t.reshape(-1, 1) * tangent


def test_stabilized_probe_settles_and_reobserves(site, robot, inference, monkeypatch):
    robot.verify()
    camera = Cameras(robot)
    visual = camera.localize()
    flap = FLAPS[0]
    events, sequence = [], []
    opening = policy_f1_free.StabilizedOpening(
        robot, visual, Attempts(robot, visual, events.append)
    )
    capture = visual.clouds

    def views():
        capture()
        sequence.append(camera.last_snapshot_id)
        # Two occluded votes, then a strip of the lifted face beside the tool.
        return {
            "head": patch_points(visual, flap, 40.0) if len(sequence) >= 4 else np.empty((0, 3))
        }

    monkeypatch.setattr(visual, "clouds", views)
    monkeypatch.setattr(opening.robot, "wait", lambda ticks, phase: sequence.append((ticks, phase)))
    assert opening.probe_follows(flap, "l", (0.0, 10.0))
    assert len(set(sequence)) == len(sequence) == 4 and sequence[1] == (24, flap + ".probe.observe")
    assert [e["result"] for e in events] == ["unconfirmed", "unconfirmed", "following"]
    assert events[-1]["after_deg"] == pytest.approx(40.0)
    assert sum(p == "observations/snapshot" for _, p, _ in site.log) == 4
    visual.clouds = lambda: {"head": patch_points(visual, flap, 40.0, edge=True)}
    assert visual.probe_angle(flap) is None
    visual.clouds = lambda: {"head": patch_points(visual, flap, 108.0)}
    assert visual.probe_angle(flap) is None
    assert visual.probe_angle(flap, angle_range=(70.0, 130.0)) == pytest.approx(108.0)

    replay = ShadowCarton(visual, {"reset": {"angles": {flap: 38.0}}})
    visual.clouds = lambda: pytest.fail("shadow probed the real scene")
    assert replay.probe_angle(flap) == 38.0
    assert replay.probe_angle(flap, angle_range=(70.0, 130.0)) is None


@pytest.mark.parametrize("repeat", ["snapshot", "depth"])
def test_probe_and_retrack_reject_cached_frames(site, robot, inference, repeat):
    robot.verify()
    camera = Cameras(robot)
    visual = camera.localize()

    def stale(meta, raw):
        if repeat == "snapshot":
            meta["snapshot_id"] = camera.last_snapshot_id
        else:
            for key in ("depth", "depth_info"):
                meta["cameras"]["left_wrist"][key]["stamp_ns"] = camera.stamps[
                    "left_wrist", "depth"
                ]

    site.picture = stale
    with pytest.raises(ValueError, match="identity|stale"):
        if repeat == "snapshot":
            visual.probe_angle(FLAPS[2])
        else:
            visual.refresh_pose(open_pair=True, max_step_m=0.12)


def test_retrack_walls_with_motion_budget(robot, inference):
    robot.verify()
    camera = Cameras(robot)
    visual = camera.localize()
    events = []
    opening = policy_f1_free.StabilizedOpening(
        robot, visual, Attempts(robot, visual, events.append)
    )
    opening.attempts.stable_angles.update({f: 150.0 for f in FLAPS[:2]})
    center = np.array(visual.center) + [0.035, 0.0]
    hx, hy = np.array(visual.dimensions[:2]) / 2
    x = np.linspace(-0.10, 0.10, 200)
    walls = np.concatenate([np.column_stack((x, x * 0 + hy)), np.column_stack((x * 0 + hx, x))])
    walls = np.column_stack((walls + center, np.full(len(walls), visual.table_z + 0.10)))
    prior = visual.hinge_position(FLAPS[0])
    # Synthetic returns are already exterior surfaces.
    visual.camera_origins = {}
    ids = []

    def views():
        camera.capture()
        ids.append(camera.last_snapshot_id)
        return {"head": walls}

    visual.clouds = views
    small = opening.retrack(FLAPS[2], "l", "sidewall", max_step_m=0.01)
    assert not small["updated"]
    result = opening.retrack(FLAPS[2], "lr", "reposition", max_step_m=0.12)
    assert len(set(ids)) == 2 and result["updated"] and result["pose_source"] == "walls"
    np.testing.assert_allclose(visual.center, center, atol=0.001)
    np.testing.assert_allclose(visual.hinge_position(FLAPS[0]) - prior, [0.035, 0, 0], atol=0.001)
    assert events[-1]["reason"] == "reposition" and events[-1]["result"] == "updated"


@pytest.mark.parametrize("fault", ["movement", "sync", "calibration", "clock", "age", "restart"])
def test_unreliable_capture(site, robot, inference, fault):
    robot.verify()
    c = Cameras(robot)

    def edit(meta, payloads):
        cam = meta["cameras"]["head"]
        if fault == "movement":
            site.model.q[0] += np.radians(0.12)
        if fault == "clock":
            cam["color"]["clock_domain"] = "unknown"
        if fault == "age":
            cam["color"]["received_age_ms"] = 900
        if fault == "sync":
            meta["synchronization"]["quality"] = "UNKNOWN"
        if fault == "restart":
            meta["service_instance_id"] = "other"
        if fault == "calibration":
            cam["calibration"]["source"] = "changed"

    site.picture = edit
    with pytest.raises(ValueError):
        c.capture()
    assert not any(p == "motion" for _, p, _ in site.log)
