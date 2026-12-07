#!/usr/bin/env python3
"""Serve Qwen4 single-image localization while keeping one Edge0 worker loaded."""
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
BACKEND_PORT = 18096
BACKEND = f"http://127.0.0.1:{BACKEND_PORT}"
MAX_IMAGE_BYTES = 12 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 16_000_000
INFER_IMAGE = runpy.run_path(str(ROOT / "bbox-infer.py"))["infer_image"]


def ready():
    try:
        with urlopen(BACKEND + "/health", timeout=1) as response:
            health = json.load(response)
        return health.get("loaded") is True and health.get("images") is True
    except (OSError, ValueError):
        return False


class BboxServer(ThreadingHTTPServer):
    def __init__(self, address, token):
        super().__init__(address, BboxHandler)
        self.token = token
        self.inference = threading.Lock()


class BboxHandler(BaseHTTPRequestHandler):
    timeout = 20

    def reply(self, status, result, headers=()):
        body = json.dumps(result, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            self.reply(404, {"error": "Not found"})
            return
        loaded = ready()
        self.reply(200 if loaded else 503, {"status": "ok" if loaded else "starting"})

    def do_POST(self):
        path = urlsplit(self.path)
        if path.path != "/v1/bbox":
            self.reply(404, {"error": "Not found"})
            return
        if self.server.token and not hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), ("Bearer " + self.server.token).encode()
        ):
            self.reply(401, {"error": "Invalid bearer token"}, (("WWW-Authenticate", "Bearer"),))
            return
        target = parse_qs(path.query).get("target", [""])[0].strip()
        if not target or len(target) > 120:
            self.reply(400, {"error": "Supply one target with at most 120 characters"})
            return
        if self.headers.get_content_type() not in {"image/jpeg", "image/png", "image/webp"}:
            self.reply(415, {"error": "Send a JPEG, PNG or WebP body"})
            return
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.reply(411, {"error": "Content-Length is required"})
            return
        if not 0 < size <= MAX_IMAGE_BYTES:
            self.reply(413, {"error": "Image body must be between 1 byte and 12 MiB"})
            return
        try:
            payload = self.rfile.read(size)
            if len(payload) != size:
                self.reply(400, {"error": "Incomplete image body"})
                return
            with Image.open(io.BytesIO(payload)) as image:
                if image.width * image.height > Image.MAX_IMAGE_PIXELS:
                    self.reply(413, {"error": "Maximum input is 16 megapixels"})
                    return
                image.verify()
        except TimeoutError:
            self.reply(408, {"error": "Image upload timed out"})
            return
        except Image.DecompressionBombError:
            self.reply(413, {"error": "Maximum input is 16 megapixels"})
            return
        except (UnidentifiedImageError, OSError, ValueError):
            self.reply(400, {"error": "Invalid image"})
            return
        if not self.server.inference.acquire(blocking=False):
            self.reply(503, {"error": "Inference worker is busy"}, (("Retry-After", "1"),))
            return
        started = time.monotonic()
        try:
            result = INFER_IMAGE(io.BytesIO(payload), target, BACKEND, 448)
        except (OSError, ValueError, KeyError):
            self.reply(502, {"error": "Edge0 could not process the image"})
            return
        finally:
            self.server.inference.release()
        if result["bbox"] is None:
            self.reply(422, {"error": "No valid bbox could be parsed from the model response"})
            return
        self.reply(200, {k: result[k] for k in ("bbox", "original_size", "input_size", "target")}
                   | {"elapsed_ms": round((time.monotonic() - started) * 1000, 2)})


def main():
    host = os.environ.get("EDGE0_BBOX_HOST", "127.0.0.1")
    port = int(os.environ.get("EDGE0_BBOX_PORT", "18080"))
    token = os.environ.get("EDGE0_BBOX_API_KEY", "")
    if host not in {"127.0.0.1", "localhost"} and not token:
        raise SystemExit("Set EDGE0_BBOX_API_KEY before listening on a network interface.")
    if port == BACKEND_PORT or not 1 <= port <= 65535:
        raise SystemExit("Choose a bbox port distinct from the backend port 18096.")
    try:
        with urlopen(BACKEND + "/health", timeout=1):
            pass
    except ConnectionRefusedError:
        pass
    except OSError as e:
        if not isinstance(getattr(e, "reason", None), ConnectionRefusedError):
            raise SystemExit("Could not verify that backend port 18096 is available.") from e
    else:
        raise SystemExit("Backend port 18096 is already occupied.")

    stopped = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopped.set())
    with BboxServer((host, port), token) as server:
        server.timeout = 0.5
        child = subprocess.Popen(["bash", str(ROOT / "serve.sh")], start_new_session=True,
                                 env={**os.environ, "EDGE0_QWEN4_NX_HOME": str(ROOT),
                                      "EDGE0_QWEN4_NX_PORT": str(BACKEND_PORT)})
        try:
            print(f"Bbox HTTP service listening on {host}:{port}", flush=True)
            while not stopped.is_set() and child.poll() is None:
                server.handle_request()
            if not stopped.is_set():
                raise SystemExit(f"Edge0 exited with code {child.returncode}")
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


if __name__ == "__main__":
    main()
