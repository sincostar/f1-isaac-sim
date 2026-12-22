"""Localhost dashboard for F1 and G2 CaP sessions. Requires Python 3.8+."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from cap.environment.cartons import MODELS, PREFERENCE, canonical_carton, selected_carton

ROOT = Path(__file__).resolve().parent
SELECTION_LOCK = Lock()
RUN_MODELS = {}
FRAME_ROUTE = re.compile(
    r"/frames/([0-9]{8}-[0-9]{6}-[0-9a-f]{6})/([1-9][0-9]*)/"
    r"(index|[0-9]+-(?:overview|head|left|right)\.jpg)"
)


class Monitor(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/api/carton":
            return self.send_error(404)
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers.get("Host", ""):
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 128:
                raise ValueError()
            model = json.loads(self.rfile.read(size))["carton"]
            if model not in MODELS:
                raise ValueError()
        except (KeyError, TypeError, ValueError):
            return self.send_error(400)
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
        elif url.path == "/api/state":
            paths = sorted((ROOT / "runs").glob("*/live.json"), reverse=True)
            selected = selected_carton()
            carton = parse_qs(url.query).get("carton", [selected])[0]
            if carton not in MODELS:
                return self.send_error(400)
            try:
                for p in paths:
                    if p not in RUN_MODELS:
                        saved = json.loads(p.read_text(encoding="utf-8"))
                        RUN_MODELS[p] = canonical_carton(saved.get("carton", "original"))
            except (ValueError, OSError):
                return self.send_error(503)
            paths = [p for p in paths if RUN_MODELS[p] == carton]
            runs = {p.parent.name: p for p in paths}
            requested = parse_qs(url.query).get("run", [""])[0]
            path = runs.get(requested) if requested else next(iter(paths), None)
            if requested and path is None:
                return self.send_error(404)
            try:
                state = json.loads(path.read_text(encoding="utf-8")) if path else None
            except (OSError, ValueError):
                return self.send_error(503)
            if state is not None:
                state["carton"] = carton
            payload = json.dumps(
                dict(
                    runs=list(runs),
                    state=state,
                    carton=carton,
                    models=MODELS,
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
                    mime = "image/jpeg"
            except FileNotFoundError:
                return self.send_error(404)
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header(
            "Cache-Control",
            "private, max-age=86400, immutable" if mime == "image/jpeg" else "no-store",
        )
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    port = parser.parse_args().port
    with ThreadingHTTPServer(("127.0.0.1", port), Monitor) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
