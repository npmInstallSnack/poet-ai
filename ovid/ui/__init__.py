"""Ovid-GPT desktop app.   python ovid_app.py        (or: python -m ovid ui)

A native window (pywebview) showing a web-quality interface, backed by plain Python.  If pywebview is not installed
the same interface opens in your browser, served only to this computer (127.0.0.1) and protected by a random token.
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATIC = Path(__file__).parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}


def make_handler(api, token: str):
    public = {n for n in dir(api) if not n.startswith("_") and callable(getattr(api, n))}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):               # keep the terminal quiet
            pass

        def _ok_host(self) -> bool:
            return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._ok_host():
                return self._send(403, b"forbidden", "text/plain")
            path = self.path.split("?")[0]
            path = "/index.html" if path == "/" else path
            f = (STATIC / path.lstrip("/")).resolve()
            if STATIC.resolve() not in f.parents or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            data = f.read_bytes()
            if f.name == "index.html":
                data = data.replace(b"__OVID_TOKEN__", token.encode())
            self._send(200, data, TYPES.get(f.suffix, "application/octet-stream"))

        def do_POST(self):
            if not self._ok_host() or self.headers.get("X-Ovid-Token") != token or not self.path.startswith("/api/"):
                return self._send(403, b"forbidden", "text/plain")
            name = self.path[5:]
            if name not in public:
                return self._send(404, b"no such method", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                args = json.loads(self.rfile.read(n) or b"[]")
                result = getattr(api, name)(*args)
                body = json.dumps(result, ensure_ascii=False, default=str).encode("utf8")
                self._send(200, body, "application/json")
            except Exception as e:                # report to the page instead of dying
                self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")

    return Handler


def serve(api, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    token = secrets.token_urlsafe(16)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(api, token))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ovid ui", description="Open the Ovid-GPT app.")
    ap.add_argument("--browser", action="store_true", help="use your web browser instead of a native window")
    ap.add_argument("--port", type=int, default=0, help="with --browser: port to listen on (default: any free one)")
    ap.add_argument("--debug", action="store_true", help="native window: enable the web inspector")
    ap.add_argument("--demo", action="store_true", help="the Train tab runs a fake 5-second run (nothing is trained)")
    args = ap.parse_args(argv)
    if args.demo:
        import os
        os.environ["OVID_UI_DEMO"] = "1"

    from .backend import Api
    api = Api()
    if not args.browser:
        try:
            import webview
        except ImportError:
            print("pywebview is not installed, so the app opens in your browser instead.\n"
                  "For a native window:  pip install pywebview\n")
            args.browser = True
    if args.browser:
        srv, url = serve(api, args.port)
        print(f"Ovid-GPT is running at {url}   (Ctrl+C to quit)")
        webbrowser.open(url)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            print("\nVale!")
        return
    window = webview.create_window("Ovid", url=str(STATIC / "index.html"), js_api=api, width=1320, height=860,
                                   min_size=(940, 620), background_color="#0f1012", text_select=True)
    webview.start(debug=args.debug)
