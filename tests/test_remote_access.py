"""Exercise the gateway and real TCP hub on OS-assigned ports, without Kit."""
import argparse
import asyncio
from hashlib import sha256
import hmac
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
from threading import Thread
import unittest
from urllib.parse import urlencode

from aiohttp import ClientSession, CookieJar, WSServerHandshakeError
from aiohttp.test_utils import TestServer

import monitor
from cap.tcp.web import Hub

TOKEN = "test+access/value"
REMOTE = {"X-Forwarded-For": "192.0.2.1"}
BEARER = {"Authorization": "Bearer " + TOKEN, **REMOTE}


def start_gateway(case, port, require_local_auth=False):
    server = monitor.create_server(port=0, tcp_port=port, auth_token=TOKEN, auth_enabled=True,
                                   require_local_auth=require_local_auth)
    worker = Thread(target=server.serve_forever, args=(.01,), daemon=True)
    worker.start()
    case.addCleanup(server.server_close)
    case.addCleanup(worker.join)
    case.addCleanup(server.shutdown)
    return server.server_port


class AccessTest(unittest.TestCase):
    def setUp(self):
        # Keep the offline backend port reserved, but do not listen.
        offline = socket.socket()
        self.addCleanup(offline.close)
        offline.bind(("127.0.0.1", 0))
        self.backend = offline.getsockname()[1]
        self.port = start_gateway(self, self.backend)

    def request(self, path, headers=None, data=None, method="GET"):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=7)
        try:
            body = None
            if data is not None:
                method, body = "POST", json.dumps(data)
            conn.request(method, path, body, {"Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            payload = response.read()
            if payload and response.headers.get_content_type() == "application/json":
                payload = json.loads(payload)
            return response.status, response.headers, payload
        finally:
            conn.close()

    def test_loopback_and_required_auth(self):
        self.assertEqual(self.request("/")[0], 200)
        self.assertTrue(self.request("/api/auth/status")[2]["is_loopback"])
        self.port = start_gateway(self, self.backend, require_local_auth=True)
        self.assertEqual(self.request("/")[0], 302)
        self.assertEqual(self.request("/api/state")[0], 401)
        self.assertEqual(self.request("/", {"Authorization": "Bearer " + TOKEN})[0], 200)

    def test_forwarded_requests(self):
        for name in ("X-Forwarded-For", "X-Real-IP", "CF-Connecting-IP", "Forwarded"):
            status = self.request("/api/auth/status", {name: "127.0.0.1"})[2]
            self.assertEqual(status, dict(auth_enabled=True, is_loopback=False,
                                          authenticated=False, needs_auth=True))
        for path in ("/", "/tcp", "/tcp/?view=teach"):
            code, headers, _ = self.request(path, REMOTE)
            self.assertEqual(code, 302)
            self.assertEqual(headers["Location"], "/login?" + urlencode({"next": path}))
        self.assertEqual(self.request("/", {**REMOTE, "Authorization": "Bearer wrong"})[0], 401)
        for path in ("/api/state", "/api/run/status", "/tcp/ws", "/tcp/app.js", "/frames/sample"):
            self.assertEqual(self.request(path, REMOTE)[0], 401)
        self.assertEqual(self.request("/tcp/mesh", REMOTE, method="HEAD")[0], 401)
        code, _, data = self.request("/api/run/start", REMOTE, {})
        self.assertEqual((code, data), (401, {"error": "需要访问令牌认证"}))
        self.assertEqual(self.request("/api/run/status", BEARER)[0], 200)

    def test_token_links(self):
        token = urlencode({"token": TOKEN})
        digest = hmac.new(TOKEN.encode(), b"cap-auth-v1", sha256).hexdigest()
        for path, target in (("/?" + token, "/"), ("/tcp?" + token, "/tcp/"),
                             ("/tcp/?x=1&" + token + "&x=2", "/tcp/?x=1&x=2")):
            code, headers, _ = self.request(path, {**REMOTE, "X-Forwarded-Proto": "https"})
            self.assertEqual((code, headers["Location"]), (302, target))
            self.assertEqual(headers["Set-Cookie"],
                             f"cap_auth={digest}; Path=/; HttpOnly; SameSite=Lax; Secure")
        self.assertEqual(self.request("/?token=wrong", REMOTE)[0], 401)
        self.assertEqual(self.request("/api/state?" + token, REMOTE)[0], 401)
        self.assertEqual(self.request("/", {**REMOTE, "Cookie": "cap_auth=wrong"})[0], 302)

    def test_login_targets_and_origins(self):
        good = {**REMOTE, "Origin": f"https://127.0.0.1:{self.port}"}
        evil = {**BEARER, "Origin": "https://evil.example"}
        self.assertTrue(monitor.is_allowed_origin({"Origin": "https://Studio.EXAMPLE", "Host": "studio.example"}))
        for path in ("/api/auth/login", "/api/auth/logout", "/api/carton", "/api/run/start",
                     "/api/run/stop", "/api/run/delete", "/tcp/mesh"):
            self.assertEqual(self.request(path, evil, {})[0], 403)
        self.assertEqual(self.request("/api/auth/login", good, {"token": "wrong"})[0], 401)
        for target in ("//evil.example", "/\\evil.example", "/%2fevil.example", "https://evil.example"):
            code, _, page = self.request("/login?" + urlencode({"next": target}), REMOTE)
            self.assertEqual(code, 200)
            self.assertIn(b'data-next="/"', page)
            code, _, data = self.request("/api/auth/login", good, {"token": TOKEN, "next": target})
            self.assertEqual((code, data), (200, {"ok": True, "next": "/"}))

    def test_offline_and_paths(self):
        for path in ("/tcp/../test", "/tcp/%2E%2E/test", "/tcp/a%5cb"):
            self.assertEqual(self.request(path, BEARER)[0], 400)
        code, _, page = self.request("/tcp/", BEARER)
        self.assertEqual(code, 503)
        self.assertIn("TCP 实时控制台", page.decode())
        self.assertIn(f"127.0.0.1:{self.backend}", page.decode())
        self.assertIn(rb"E:\isaac-sim-6.2.0\python.bat -m cap.tcp --remote", page)

    def test_cli_defaults(self):
        parser = argparse.ArgumentParser()
        monitor.add_access_options(parser)
        for flags, host, enabled in (([], "127.0.0.1", False), (["--remote"], "0.0.0.0", True),
                                     (["--host", "192.0.2.1"], "192.0.2.1", True),
                                     (["--remote", "--no-auth"], "0.0.0.0", False)):
            args = parser.parse_args(flags)
            args.auth_token = None
            config = monitor.access_options(args, args.host)
            self.assertEqual((config["host"], config["auth_enabled"]), (host, enabled))
        with monitor.create_server(port=0, tcp_port=0, auth_enabled=True) as server:
            self.assertGreaterEqual(len(server.config.auth_token), 32)

    def test_console_relative_assets(self):
        for name in ("index.html", "app.js", "view.js"):
            source = (Path(__file__).resolve().parents[1] / "cap/tcp" / name).read_text(encoding="utf-8")
            self.assertNotRegex(source, r"""['"]/((style\.css|app\.js|mesh|ws|teach\.\w+)['"]|vendor/)""")
            self.assertNotRegex(source, r"""['"]/['"]\s*\+\s*name\s*\+\s*['"]\.jpg""")


class ProxyTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.hub = Hub(0, 0)
        self.hub.mesh = b"mesh-bytes"
        self.hub.frames = {"left": True}
        self.hub.images = {"42": {"left": b"jpeg-bytes"}}
        backend = TestServer(self.hub.application(), host="127.0.0.1", port=0)
        await backend.start_server()
        self.addAsyncCleanup(backend.close)
        self.hub.port = backend.port
        self.hub.monitor = start_gateway(self, backend.port)
        self.host = f"127.0.0.1:{self.hub.monitor}"
        self.url = "http://" + self.host
        self.client = ClientSession(headers=REMOTE, cookie_jar=CookieJar(unsafe=True))
        self.addAsyncCleanup(self.client.close)

    async def login(self):
        async with self.client.post(self.url + "/api/auth/login", headers={"Origin": "https://" + self.host},
                                    json={"token": TOKEN, "next": "/tcp/"}) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), {"ok": True, "next": "/tcp/"})
            self.assertNotIn("Secure", response.headers["Set-Cookie"])

    async def test_cookie_and_http_proxy(self):
        await self.login()
        async with self.client.get(self.url + "/api/auth/status") as response:
            self.assertEqual(await response.json(), dict(auth_enabled=True, is_loopback=False,
                                                         authenticated=True, needs_auth=False))
        async with self.client.get(self.url + "/tcp?x=1", allow_redirects=False) as response:
            self.assertEqual((response.status, response.headers["Location"]), (302, "/tcp/?x=1"))
        for path in ("/", "/api/state", "/tcp/", "/tcp/app.js", "/tcp/vendor/OrbitControls.js",
                     "/tcp/mesh", "/tcp/left.jpg?seq=42"):
            async with self.client.get(self.url + path, allow_redirects=False) as response:
                self.assertEqual(response.status, 200, path)
                payload = await response.read()
                self.assertEqual(response.content_length, len(payload))
                if path == "/tcp/mesh":
                    self.assertEqual(payload, self.hub.mesh)
                if path.endswith("42"):
                    self.assertEqual(payload, b"jpeg-bytes")
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
        async with self.client.head(self.url + "/tcp/mesh") as response:
            self.assertEqual(response.content_length, len(self.hub.mesh))
            self.assertEqual(await response.read(), b"")
        async with self.client.post(self.url + "/tcp/mesh", data=b"body") as response:
            self.assertEqual(response.status, 405)  # Hub only implements GET and HEAD.
        async with self.client.post(self.url + "/api/auth/logout") as response:
            self.assertEqual(response.status, 200)
            self.assertIn("Max-Age=0", response.headers["Set-Cookie"])
        async with self.client.get(self.url + "/api/state") as response:
            self.assertEqual(response.status, 401)

    async def test_direct_hub_origin_and_host(self):
        host = f"127.0.0.1:{self.hub.port}"
        url = "ws://" + host + "/ws"
        async with self.client.ws_connect(url, origin="https://" + host) as ws:
            self.assertTrue((await ws.receive_json(timeout=2))["available"])
        for headers in ({"Origin": "https://evil.example"}, {"Host": "studio.example"}):
            with self.assertRaises(WSServerHandshakeError) as denied:
                await self.client.ws_connect(url, headers=headers)
            self.assertEqual(denied.exception.status, 403)

    async def test_websocket_disconnect_cancels_lease(self):
        url = "ws://" + self.host + "/tcp/ws"
        origin = "https://" + self.host
        with self.assertRaises(WSServerHandshakeError) as denied:
            await self.client.ws_connect(url, origin=origin)
        self.assertEqual(denied.exception.status, 401)
        await self.login()
        with self.assertRaises(WSServerHandshakeError) as denied:
            await self.client.ws_connect(url, origin="https://evil.example")
        self.assertEqual(denied.exception.status, 403)
        for abrupt in (False, True):
            self.hub.stop.clear()
            generation = self.hub.generation
            async with self.client.ws_connect(url, origin=origin) as ws:
                self.assertTrue((await ws.receive_json(timeout=2))["available"])
                await ws.send_json({"op": "claim"})
                for _ in range(10):
                    if (await ws.receive_json(timeout=2))["owner"]:
                        break
                else:
                    self.fail("Hub did not acknowledge the claim")
                self.assertIsNotNone(self.hub.owner)
                start = asyncio.get_running_loop().time()
                if abrupt:
                    ws.get_extra_info("socket").shutdown(socket.SHUT_RDWR)
                else:
                    await ws.close()
                while self.hub.owner is not None and asyncio.get_running_loop().time() - start < 1:
                    await asyncio.sleep(.01)
                self.assertIsNone(self.hub.owner)
                self.assertLess(asyncio.get_running_loop().time() - start, 1)
                self.assertTrue(self.hub.stop.is_set())
                self.assertGreater(self.hub.generation, generation)
