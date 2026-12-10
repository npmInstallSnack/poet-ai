"""Image feature: request parsing, the server backends (against a fake local server), and the Api glue."""
import base64
import json
import struct
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ovid.ui import backend, images, store


def tiny_png(w=8, h=8) -> bytes:
    raw = b"".join(b"\x00" + bytes([200, 120, 60] * w) for _ in range(h))
    def chunk(t, d): c = struct.pack(">I", len(d)) + t + d; return c + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class Fake(BaseHTTPRequestHandler):
    seen = []
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps([{"title": "m"}]).encode(); self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        n = int(self.headers["Content-Length"]); req = json.loads(self.rfile.read(n)); Fake.seen.append((self.path, req, self.headers.get("Authorization")))
        if self.headers.get("Authorization") == "Bearer bad":
            self.send_response(401); self.end_headers(); return
        b64 = base64.b64encode(tiny_png()).decode()
        out = {"images": [b64]} if self.path.startswith("/sdapi") else {"data": [{"b64_json": b64}]}
        body = json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


@pytest.fixture()
def fake():
    srv = HTTPServer(("127.0.0.1", 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start(); Fake.seen.clear()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def wait(gen):
    for _ in range(200):
        if gen.job and gen.job["done"]: return gen.job
        time.sleep(0.02)
    raise AssertionError("timeout")


def test_parse_request():
    p = images.parse_request
    assert p("/image Daedalus at dawn") == "Daedalus at dawn"
    assert p("/imagine") == ""
    assert p("Draw me a laurel wreath") == "a laurel wreath"
    assert p("Could you paint a storm at sea?") == "a storm at sea"
    assert p("generate an image of Rome at night") == "Rome at night"
    assert p("Were you exiled?") is None and p("Do you draw?") is None and p("how to draw a bow") is None
    assert p("draw a cat", auto=False) is None and p("/image cat", auto=False) == "cat"


def test_a1111_backend_end_to_end(tmp_path, fake):
    g = images.ImageGen(tmp_path)
    s = {**store.DEFAULTS, "img_backend": "a1111", "img_url": fake, "img_preset": "fresco", "img_size": 256}
    assert g.start("c", 1, "a laurel", s)["ok"]
    job = wait(g)
    assert not job["error"] and len(job["images"]) == 1
    path, req, _ = Fake.seen[0]
    assert path == "/sdapi/v1/txt2img" and req["width"] == 256 and "Roman fresco" in req["prompt"] and req["prompt"].startswith("a laurel")
    assert g.data_url(job["images"][0]).startswith("data:image/png;base64,")
    assert g.path("../../etc/passwd") is None


def test_openai_backend_and_bad_key(tmp_path, fake):
    g = images.ImageGen(tmp_path)
    s = {**store.DEFAULTS, "img_backend": "openai", "img_url": fake, "img_key": "k", "img_model": "m", "img_preset": "none"}
    g.start("c", 1, "x", s); job = wait(g)
    assert job["images"] and Fake.seen[0][0] == "/images/generations" and Fake.seen[0][1]["prompt"] == "x" and Fake.seen[0][2] == "Bearer k"
    g.start("c", 1, "x", {**s, "img_key": "bad"}); job = wait(g)
    assert "rejected the key" in job["error"] and not job["images"]


def test_errors_are_friendly(tmp_path):
    g = images.ImageGen(tmp_path)
    g.start("c", 1, "x", {**store.DEFAULTS, "img_backend": "a1111", "img_url": "http://127.0.0.1:9"}); assert "Could not reach" in wait(g)["error"]
    g.start("c", 1, "x", {**store.DEFAULTS, "img_backend": "huggingface", "img_key": ""}); assert "token" in wait(g)["error"]
    assert "error" in g.start("c", 1, "  ", store.DEFAULTS)


def test_api_image_turn_and_key_masking(tmp_path, fake):
    api = backend.Api(store.Store(tmp_path))
    api.settings({"img_backend": "a1111", "img_url": fake, "img_key": "secret"})
    assert api.settings()["img_key"] == backend.MASK and "secret" not in json.dumps(api.state()["settings"])
    api.settings({"img_key": backend.MASK}); assert api._store.settings()["img_key"] == "secret"      # mask never overwrites
    r = api.send("", "/image a laurel wreath")
    assert r["ok"]
    for _ in range(200):
        g = api.poll()["gen"]
        if g and g["done"]: break
        time.sleep(0.02)
    chat = api.chat(r["chat"]["id"]); m = chat["messages"][-1]
    assert m["images"] and m["prompt"] == "a laurel wreath" and "pending" not in m
    assert api.image(m["images"][0]).startswith("data:image")
    api.delete_chat(chat["id"]); assert api.image(m["images"][0]) is None          # files go with the chat
