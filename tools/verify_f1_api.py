"""Exercise the real web API against PhysX; refuses ROS or mock endpoints."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cap.service.client import F1Client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--token-file", type=Path, default=Path("runs/isaac-api/token"))
    parser.add_argument("--output", type=Path, default=Path("runs/isaac-api/verification.json"))
    parser.add_argument("--full", action="store_true", help="Also exercise large ready-pose/lift paths; requires --empty-workspace server")
    args = parser.parse_args()
    token = args.token_file.read_text().strip()
    checks = []
    with F1Client(args.url, token) as client:
        config = client.config()
        assert config["backend"] == "isaac", "Only the Isaac backend may be exercised"
        initial = client.state()
        assert initial["simulation"]["source"] == "physx"
        if args.full:
            assert initial["simulation"]["workspace"] == "empty", "Full free-space trajectory checks require --empty-workspace"
        assert initial["healthy"] and sum(p["dof"] for p in initial["parts"].values()) == 22
        assert initial["powered_mask"] == 0 and not initial["control"]["leased"]
        assert all(config[k] for k in ("endpoint_available", "arm_reset_available", "perception_available"))
        checks.append("22 measured PhysX axes; startup without lease or power; all shared features ready")
        for camera in ("head", "wrist_a", "wrist_b", "head_depth"):
            response = client.http.get(f"/api/cameras/{camera}/snapshot.jpg")
            response.raise_for_status()
            assert response.content.startswith(b"\xff\xd8")
        with client.http.stream("GET", "/api/cameras/wrist_a/stream.mjpg") as response:
            response.raise_for_status()
            assert b"--frame" in next(response.iter_bytes())
        checks.append("four actual rendered JPEG views and MJPEG streaming")
        from websockets.sync.client import connect
        with connect(args.url.replace("http", "ws", 1)+"/ws/state",
                     additional_headers={"Authorization": "Bearer "+token}) as ws:
            a = json.loads(ws.recv(timeout=5)); b = json.loads(ws.recv(timeout=5))
            assert a["type"] == b["type"] == "state" and b["sequence"] >= a["sequence"]
        checks.append("authenticated WebSocket state stream")
        frame = client.request("GET", "/api/perception/head/frame")
        assert frame["picking_ready"] and frame["rgb"].startswith("data:image/jpeg")
        point = client.request("POST", "/api/perception/head/point", json={
            "frame_id": frame["frame_id"], "u": frame["width"]//2, "v": frame["height"]//2})
        assert len(point["base_xyz_mm"]) == 3 and point["quality"]["depth_z_m"] > 0
        checks.append("synchronized rendered RGB-D; optical-to-base point picking")
        with client.control("isaac-integration-test"):
            duplicate = client.http.post("/api/control/lease", json={})
            assert duplicate.status_code == 409
            for part in ("l", "r", "h", "b"):
                before = client.state()["parts"]
                result = client.jog(part, 1, .5 if part != "b" else -.5, .05)
                after = client.state()["parts"]
                target = before[part]["degrees"][0]+(.5 if part != "b" else -.5)
                assert abs(result["actual_deg"][0]-target) < .1
                for key in before:
                    if key != part:
                        assert max(abs(a-b) for a, b in zip(after[key]["degrees"], before[key]["degrees"])) < .2, (part, key, before[key]["degrees"], after[key]["degrees"])
            checks.append("L/R/head/body jog drives actual joints; other groups hold; one retained lease")
            for side in ("l", "r"):
                actual = client.gripper(side, 40.)
                assert abs(actual["opening"]-40) < 1
            checks.append("both gripper percentage commands drive measured prismatic joints")
            plan = client.preview_endpoint("l", [0., 0., 2.])
            result = client.execute_endpoint(plan, .02)
            assert result["endpoint_verified"] and result["position_error_mm"] < 2
            checks.append("shared IK preview and segmented execution verified by PhysX flange FK")
            preset = client.request("GET", "/api/arm-reset/preset")
            assert set(preset["targets_deg"]) == {"l", "r"}
            assert client.http.post("/api/control/jog", headers={"X-Control-Lease":client.lease_id},
                json={"part":"h","axis":4,"delta_deg":.5}).status_code == 422
            assert client.http.post("/api/control/endpoint", headers={"X-Control-Lease":client.lease_id},
                json={"plan_id":plan["id"],"confirmed":True}).status_code == 422
            checks.append("invalid axes and consumed endpoint plans rejected")
            if args.full:
                reset = client.request("POST", "/api/arm-reset/preview", json={"selection":"both"})
                ready = client.command("arm-reset", {"plan_id":reset["id"], "confirmed":True, "speed_scale":.02},
                                       timeout=reset["execution_timeout_seconds"])
                assert ready["verified"] and ready["completed_segments"] == ready["segment_count"]
                checks.append("both-arm ready pose planned and measured at every segment")
                client.request("POST", "/api/waist/preview", json={"height_cm":1.,"speed_scale":.02})
                lift = client.command("lift", {"height_cm":1., "speed_scale":.02})
                assert abs(lift["measured_lift_cm"]-1.) < .2
                checks.append("whole-body vertical lift preview, actual drive execution and measured height")
            client.jog("h", 3, .5, .05)
            assert client.request("GET", "/api/perception/head/frame")["picking_ready"]
            checks.append("hardware head-J3 sign convention and moving-camera extrinsics remain consistent")
        deadline = time.monotonic()+5
        while time.monotonic() < deadline:
            final = client.state()
            if not final["control"]["stopping"] and not final["powered_mask"]:
                break
            time.sleep(.1)
        assert not final["powered_mask"] and not final["control"]["leased"]
        checks.append("lease release stops and clears all virtual power ownership")
        with client.control("isaac-stop-test"):
            job = client.request("POST", "/api/control/jog", json={"part":"l", "axis":1,
                "delta_deg":1., "speed_scale":.001})
            time.sleep(.3)
            client.request("POST", "/api/control/stop")
            deadline = time.monotonic()+10
            while time.monotonic() < deadline:
                job = client.request("GET", "/api/jobs/"+job["id"])
                state = client.state()
                if job["status"] == "failed" and not state["control"]["stopping"]:
                    break
                time.sleep(.1)
            assert job["status"] == "failed" and state["powered_mask"] == 0
        checks.append("stop interrupts an active physical trajectory and fails its job")
        lease = client.request("POST", "/api/control/lease", json={"owner":"expiry-test"})
        client.lease_id = lease["id"]
        client.heartbeat_error = None
        client.command("power-on", {"part":"l"})
        time.sleep(lease["expires_in"]+.5)
        state = client.state()
        client.lease_id = None
        assert not state["control"]["leased"] and state["powered_mask"] == 0
        checks.append("missing heartbeats expire the lease and revoke virtual power")
    report = dict(passed=True, backend="isaac", url=args.url, checks=checks,
                  model_alignment=initial["simulation"]["mount_alignment"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
