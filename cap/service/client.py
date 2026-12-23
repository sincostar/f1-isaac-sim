"""Environment-independent blocking client for the real and simulated F1 APIs."""
from contextlib import contextmanager
import threading
import time

import httpx


class F1Client:
    """Construction only connects; control requires an explicit lease context."""

    def __init__(self, base_url, token, *, timeout=120, transport=None):
        self.http = httpx.Client(base_url=base_url.rstrip("/"),
            headers={"Authorization": "Bearer " + token}, timeout=timeout, transport=transport)
        self.lease_id = None
        self.heartbeat_error = None
        self.heartbeat_stop = threading.Event()
        self.heartbeat_thread = None

    def request(self, method, path, **kwargs):
        headers = kwargs.pop("headers", {})
        if self.lease_id:
            headers = {**headers, "X-Control-Lease": self.lease_id}
        response = self.http.request(method, path, headers=headers, **kwargs)
        response.raise_for_status()
        return response.json()

    def state(self):
        return self.request("GET", "/api/state")

    def config(self):
        return self.request("GET", "/api/config")

    @contextmanager
    def control(self, owner="strategy"):
        if self.lease_id is not None:
            raise RuntimeError("客户端已持有控制租约")
        lease = self.request("POST", "/api/control/lease", json={"owner": owner,
            "automatic_power": True, "power_policy": "retain"})
        self.lease_id = lease["id"]
        self.heartbeat_error = None
        self.heartbeat_stop.clear()

        def heartbeat():
            while not self.heartbeat_stop.wait(min(1., lease["expires_in"]/3)):
                try:
                    self.request("POST", "/api/control/heartbeat", timeout=2)
                except Exception as exc:
                    self.heartbeat_error = exc
                    return

        self.heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
        self.heartbeat_thread.start()
        try:
            yield self
        finally:
            self.heartbeat_stop.set()
            self.heartbeat_thread.join(timeout=2)
            try:
                try:
                    self.request("DELETE", "/api/control/lease")
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code != 409:
                        raise
            finally:
                self.lease_id = None

    def command(self, kind, body=None, *, timeout=180):
        if not self.lease_id:
            raise RuntimeError("请在 client.control() 上下文中执行动作")
        if self.heartbeat_error:
            raise RuntimeError("控制心跳已中断") from self.heartbeat_error
        kwargs = {} if body is None else {"json": body}
        job = self.request("POST", "/api/control/"+kind, **kwargs)
        deadline = time.monotonic()+timeout
        while job["status"] in ("queued", "running"):
            if time.monotonic() >= deadline or self.heartbeat_error:
                self.request("POST", "/api/control/stop")
                raise RuntimeError("动作等待超时或控制心跳中断，已请求停止")
            time.sleep(.1)
            job = self.request("GET", "/api/jobs/"+job["id"])
        if job["status"] != "succeeded":
            raise RuntimeError(job.get("error") or "动作失败")
        return job["result"]

    def jog(self, part, axis, delta_deg, speed_scale=.01):
        return self.command("jog", dict(part=part, axis=axis, delta_deg=delta_deg, speed_scale=speed_scale), timeout=900)

    def gripper(self, side, opening):
        return self.command("gripper", dict(part="g"+side, opening=opening))

    def preview_endpoint(self, part, xyz_mm, *, mode="relative", relative_frame="base",
                         tcp_offset_mm=(0., 0., 0.), rpy_deg=None):
        return self.request("POST", "/api/endpoint/preview", json=dict(part=part,
            xyz_mm=xyz_mm, mode=mode, relative_frame=relative_frame,
            tcp_offset_mm=tcp_offset_mm, rpy_deg=rpy_deg))

    def execute_endpoint(self, plan, speed_scale=.01):
        return self.command("endpoint", dict(plan_id=plan["id"], confirmed=True, speed_scale=speed_scale),
                            timeout=plan["execution_timeout_seconds"])

    def close(self):
        if self.lease_id:
            raise RuntimeError("退出 control() 上下文后再关闭客户端")
        self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
