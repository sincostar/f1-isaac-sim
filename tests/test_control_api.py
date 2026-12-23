"""Contract tests run in ordinary Python, without loading Isaac Sim or ROS."""
from concurrent.futures import ThreadPoolExecutor
import time

import pytest
from fastapi.testclient import TestClient

from cap.service.bridge import SimulationBridge
from cap.service.contract import load_workspace, make_settings

WORKSPACE = load_workspace()
from cap.service.app import create_app
from robot_demo.server.app import create_app as real_app
from robot_demo.server.backends import MockBackend


def test_openapi_is_the_hardware_contract():
    settings = make_settings(WORKSPACE, "test-only")
    simulated = create_app(settings, None).openapi()
    hardware = real_app(settings).openapi()
    assert simulated["paths"] == hardware["paths"]
    assert simulated["components"] == hardware["components"]


def test_explicit_factory_auth_cookie_and_client_label():
    # A test double checks shared HTTP/session behavior; actual PhysX motion is
    # checked separately by tools/verify_f1_api.py against the running service.
    settings = make_settings(WORKSPACE, "test-only")
    backend = MockBackend(settings)
    with TestClient(create_app(settings, backend)) as client:
        assert client.get("/api/state").status_code == 401
        assert client.post("/api/session", json={"token": "wrong"}).status_code == 401
        response = client.post("/api/session", json={"token": "test-only"})
        assert "inex_session_isaac=" in response.headers["set-cookie"]
        state = client.get("/api/state").json()
        assert state["backend"] == "isaac"
        assert state["powered_mask"] == 0
        assert not state["control"]["leased"]
        assert "Isaac Sim 仿真" in client.get("/static/app.js").text
        with client.websocket_connect("/ws/state") as ws:
            assert ws.receive_json()["schema_version"] == 1


def test_bridge_returns_only_the_physics_thread_result():
    bridge = SimulationBridge()
    with ThreadPoolExecutor() as pool:
        result = pool.submit(bridge.call, "move", targets=[1], timeout=2)
        command = bridge.commands.get(timeout=1)
        assert not result.done()
        command.future.set_result({"actual_deg": [.999]})
        assert result.result() == {"actual_deg": [.999]}


def test_bridge_timeout_latches_stop_and_cancels_pending_command():
    bridge = SimulationBridge()
    with pytest.raises(RuntimeError, match="超时"):
        bridge.call("move", timeout=.01)
    assert bridge.halt.is_set()
    assert bridge.commands.get_nowait().future.cancelled()


def test_bridge_close_releases_waiting_callers():
    bridge = SimulationBridge()
    with ThreadPoolExecutor() as pool:
        result = pool.submit(bridge.call, "move", timeout=2)
        deadline = time.monotonic()+1
        while bridge.commands.empty() and time.monotonic() < deadline:
            time.sleep(.001)
        bridge.close()
        with pytest.raises(RuntimeError, match="关闭"):
            result.result()
    with pytest.raises(RuntimeError, match="关闭"):
        bridge.call("move")


def test_stale_physics_is_not_healthy_feedback():
    bridge = SimulationBridge()
    bridge.state = {"received": time.monotonic()-3, "parts": {}}
    assert not bridge.snapshot()["healthy"]
    bridge.state["received"] = time.monotonic()
    bridge.error = "physics failed"
    assert bridge.snapshot()["error"] == "physics failed"
    assert not bridge.snapshot()["healthy"]
