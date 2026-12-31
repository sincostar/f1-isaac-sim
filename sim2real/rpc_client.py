"""One request per connection. No proxy, redirect, transparent retry or resubmission."""
from __future__ import annotations

import http.client
import json
import re
import time
import uuid
from urllib.parse import urlsplit

from .config import CAMERAS, origin
from .wire import (
    IMAGE_MEDIA,
    MAX_PACKET,
    SNAPSHOT_MEDIA,
    decode_images,
    decode_json,
    decode_snapshot,
    number,
    require,
)


class RPCError(RuntimeError):
    pass


class HTTPError(RPCError):
    def __init__(self, path, status, detail):
        self.status = status
        super().__init__(f"{path}: HTTP {status} {detail}")


class ControlOutcomeUnknownError(RPCError):
    """Do not repeat this write. Inspect task, halt and device evidence."""


def identifier(value):
    require(
        isinstance(value, str)
        and re.fullmatch(r"[a-zA-Z0-9_.-]{1,160}", value)
        and value not in (".", ".."),
        "invalid RPC identifier",
    )
    return value


def epoch_of(obj):
    epoch = obj["control_epoch"]
    require(type(epoch) is int and epoch >= 0, "missing or invalid control epoch")
    return epoch


class RPCClient:
    def __init__(self, base_url, camera_base_url=None, *, timeout=4, client="direct"):
        self.base_url = origin(base_url)
        self.camera_base_url = self.base_url if camera_base_url is None else origin(camera_base_url)
        require(0 < number(timeout) <= 60, "invalid HTTP timeout")
        self.timeout = timeout
        self.official = None
        require(client in ("official", "direct"), "unknown client")
        if client == "official":
            from f1_rpc_client import F1Client
            import httpx

            self.official = F1Client(
                self.base_url, timeout=timeout, transport=httpx.HTTPTransport(retries=0)
            )

    def close(self):
        if self.official is not None:
            self.official.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _request(
        self,
        path,
        body=None,
        *,
        camera=False,
        statuses=(200,),
        media="application/json",
        deadline=None,
    ):
        url = urlsplit(self.camera_base_url if camera else self.base_url)
        transport = (
            http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        )
        conn = transport(url.hostname, url.port, timeout=self.timeout)
        headers = {"Cache-Control": "no-cache", "Accept-Encoding": "identity", "Accept": media}
        payload = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            payload = json.dumps(body, allow_nan=False).encode()
        write = payload is not None and not camera
        try:
            conn.connect()
            if deadline is not None and time.perf_counter() >= deadline:
                raise RPCError("control sample expired before send")
            conn.request(
                "POST" if payload is not None else "GET",
                "/api/v1/" + path,
                body=payload,
                headers=headers,
            )
            with conn.getresponse() as response:
                if response.status not in statuses:
                    detail = response.read(4096).decode("utf8", "replace")
                    if write and response.status in (408, 502, 504):
                        raise ControlOutcomeUnknownError(
                            f"POST {path}: HTTP {response.status} {detail}"
                        )
                    raise HTTPError(path, response.status, detail)
                require(
                    response.headers.get_content_type() == media
                    and response.getheader("Content-Encoding", "identity") == "identity",
                    "unexpected response media or compression",
                )
                limit = MAX_PACKET if media != "application/json" else 4 * 1024 * 1024
                length = response.length
                require(length is None or length <= limit, "response too large")
                raw = response.read(limit + 1)
                require(len(raw) <= limit and length in (None, len(raw)), "invalid response length")
                return decode_json(raw) if media == "application/json" else raw
        except RPCError:
            raise
        except Exception as exc:
            if write:
                raise ControlOutcomeUnknownError(f"unknown outcome for POST {path}: {exc}") from exc
            raise RPCError(f"{path}: {exc}") from exc
        finally:
            conn.close()

    def _read(self, path, method, *args):
        if self.official is None:
            return self._request(path)
        return getattr(self.official, method)(*args).model_dump(mode="json")

    def state(self):
        return self._read("state", "state")

    def limits(self):
        return self._read("limits", "limits")

    def tcp(self, part):
        require(part in ("left_arm", "right_arm"), "invalid TCP part")
        return self._read(f"tools/{part}/tcp", "get_tcp", part)

    def task(self, task_id):
        return self._read("tasks/" + identifier(task_id), "task", task_id)

    def _submit(self, path, body, deadline=None):
        result = self._request(path, body, statuses=(202,), deadline=deadline)
        try:
            identifier(result["task_id"])
            require(result["instance_id"] and epoch_of(result) == epoch_of(body), "invalid receipt")
        except (KeyError, ValueError, TypeError) as exc:
            raise ControlOutcomeUnknownError(f"invalid receipt for {path}") from exc
        return result

    def motion(self, body, *, deadline):
        return self._submit("motion", body, deadline)

    def opening(self, side, percent, epoch, *, deadline=None):
        require(side in ("left", "right") and 0 <= number(percent) <= 100, "bad gripper command")
        return self._submit(
            f"grippers/{side}/opening", dict(opening_percent=percent, control_epoch=epoch), deadline
        )

    def halt(self):
        # No READY or /state dependency. Even a 202 is an unconfirmed stop.
        reply = self._request("halt", {})
        if (
            reply.get("confirmed") is not True
            or reply.get("stop") != "HALTED"
            or not reply.get("instance_id")
        ):
            raise RPCError(f"HALT UNCONFIRMED: {reply}")
        return reply

    def recovery(self, request_id):
        return self._request("control/recovery/" + identifier(request_id))

    def recover(self, *, confirm, timeout=60, interval=0.1, emit=lambda event: None):
        state = self.state()
        service, view = state["service"], state["recovery"]
        require(
            service["mode"] == "control"
            and service["stage"] == "CONTROL_READY"
            and view["supported"] is True
            and view["eligible"] is True
            and view["old_work_drained"] is True
            and view["stop"] == "HALTED"
            and view["command"] == "IDLE"
            and not view["blockers"]
            and view["halt_id"],
            f"recovery blocked: {view}",
        )
        body = dict(
            instance_id=service["instance_id"],
            control_epoch=epoch_of(state["control"]),
            halt_id=view["halt_id"],
            request_id=uuid.uuid4().hex,
            acknowledge_site_checked=True,
            acknowledge_new_commands_only=True,
        )
        require(confirm(body.copy()) is True, "recovery cancelled")
        emit(dict(event="recover_submit", request=body))
        result = self._request("control/recover", body, statuses=(200, 202))
        end = time.perf_counter() + timeout
        while True:
            emit(dict(event="recovery", response=result))
            require(
                all(result[key] == body[key] for key in ("request_id", "instance_id", "halt_id"))
                and result["requested_epoch"] == body["control_epoch"],
                "recovery identity changed",
            )
            if result["phase"] == "SUCCEEDED":
                require(
                    result["sdk_recovered"] is True
                    and result["accepting_new_commands"] is True
                    and epoch_of(result) > body["control_epoch"],
                    "recovery no longer current",
                )
                return result
            require(result["phase"] in ("CHECKING", "RECOVERING"), f"recovery failed: {result}")
            if time.perf_counter() >= end:
                raise ControlOutcomeUnknownError("recovery timeout: " + body["request_id"])
            time.sleep(interval)
            result = self.recovery(body["request_id"])

    def calibrations(self):
        return self._request("cameras/calibrations", camera=True)

    def images(self):
        return decode_images(self._request("images?stream=both", camera=True, media=IMAGE_MEDIA))

    def snapshot(self, **options):
        body = dict(
            cameras=list(CAMERAS),
            include_depth=True,
            include_calibration=True,
            include_transforms=False,
            include_joints=False,
            synchronization="best_effort",
        )
        body.update(options)
        return decode_snapshot(
            self._request("observations/snapshot", body, camera=True, media=SNAPSHOT_MEDIA)
        )

    def point_cloud(self, camera, stride=4, max_points=20000):
        require(
            camera in CAMERAS
            and type(stride) is int
            and 1 <= stride <= 2048
            and type(max_points) is int
            and 1 <= max_points <= 20000,
            "invalid cloud request",
        )
        body = dict(camera=camera, stride=stride, max_points=max_points)
        cloud = self._request("observations/point-cloud", body, camera=True)
        loc, uv, xyz = cloud["localization"], cloud["depth_uv"], cloud["xyz_m"]
        actual = cloud["stride"]
        require(
            cloud["frame_id"] == "base_link"
            and cloud["unit"] == "m"
            and loc["quality"] == "VALID"
            and loc["camera"] == cloud["camera"] == camera
            and str(loc["stamp_ns"]) == cloud["depth_timestamp_ns"]
            and type(actual) is int
            and stride <= actual <= 2_000_000
            and len(uv) == len(xyz) <= max_points
            and len(set(map(tuple, uv))) == len(uv)
            and all(
                type(u) is int
                and type(v) is int
                and 0 <= u < cloud["width"]
                and 0 <= v < cloud["height"]
                and not (u % actual or v % actual)
                for u, v in uv
            )
            and all(len(p) == 3 and all(type(x) in (int, float) for x in p) for p in xyz),
            "invalid point cloud",
        )
        return cloud
