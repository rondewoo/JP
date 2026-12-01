#!/usr/bin/env python3
"""Tiny dependency-free UI server (default 0.0.0.0:3000).

    python3 frontend/serve.py [--host 0.0.0.0] [--port 3000]

* Serves the static UI.
* Reverse-proxies /api/* to the backend (JP_API_UPSTREAM, default
  http://127.0.0.1:8000), so the browser talks to a single origin. This is
  what lets the app run behind a single Pangolin resource (one host:port,
  TLS terminated by Pangolin) with the API bound to localhost only.
* Optional HTTPS via JP_TLS_CERT / JP_TLS_KEY for setups without a TLS
  terminating proxy (browsers only allow the microphone on https:// or
  localhost).
"""

from __future__ import annotations

import argparse
import functools
import http.client
import json
import os
import ssl
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
MAX_BODY = 8 * 1024 * 1024
HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
              "trailers", "transfer-encoding", "upgrade", "host", "content-length"}


class Handler(SimpleHTTPRequestHandler):
    upstream = urlsplit(os.environ.get("JP_API_UPSTREAM", "http://127.0.0.1:8000"))
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
                      ".svg": "image/svg+xml", ".wav": "audio/wav"}

    # -- static ---------------------------------------------------------------
    def end_headers(self):
        if not getattr(self, "_proxied", False):
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def do_GET(self):
        if self._is_api():
            return self._proxy()
        # Offline fallback for the pair list when the API is unreachable.
        if self.path.split("?", 1)[0] == "/minimal_pairs.json":
            data = (ROOT.parent / "data" / "minimal_pairs.json").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path.split("?", 1)[0] == "/healthz":
            return self._json(200, {"status": "ok"})
        return super().do_GET()

    def do_HEAD(self):
        return self._proxy() if self._is_api() else super().do_HEAD()

    def do_POST(self):
        return self._proxy() if self._is_api() else self._json(405, {"detail": "method not allowed"})

    def do_OPTIONS(self):
        return self._proxy() if self._is_api() else self._json(405, {"detail": "method not allowed"})

    # -- /api reverse proxy ---------------------------------------------------
    def _is_api(self) -> bool:
        return self.path == "/api" or self.path.startswith("/api/")

    def _json(self, status: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _proxy(self):
        self._proxied = True
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            return self._json(411, {"detail": "chunked request bodies are not supported"})
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            return self._json(413, {"detail": "request body too large"})
        body = self.rfile.read(length) if length else None

        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
        client_ip = self.client_address[0]
        prior = self.headers.get("X-Forwarded-For")
        headers["X-Forwarded-For"] = f"{prior}, {client_ip}" if prior else client_ip
        headers.setdefault("X-Forwarded-Proto", self.headers.get("X-Forwarded-Proto", "http"))
        headers.setdefault("X-Forwarded-Host", self.headers.get("Host", ""))

        up = self.upstream
        conn_cls = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(up.hostname, up.port or (443 if up.scheme == "https" else 80), timeout=120)
        try:
            conn.request(self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
        except OSError as exc:
            return self._json(502, {"detail": f"API upstream unreachable ({up.geturl()}): {exc}"})
        finally:
            conn.close()
        self.send_response(resp.status, resp.reason)
        for k, v in resp.getheaders():
            if k.lower() not in HOP_BY_HOP and k.lower() not in ("server", "date"):
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def log_message(self, fmt, *args):
        if os.environ.get("JP_UI_QUIET") != "1":
            super().log_message(fmt, *args)


def make_server(host: str, port: int) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), functools.partial(Handler, directory=str(ROOT)))
    cert, key = os.environ.get("JP_TLS_CERT"), os.environ.get("JP_TLS_KEY")
    if cert and key:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    return httpd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("JP_UI_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("JP_UI_PORT", "3000")))
    args = ap.parse_args()
    httpd = make_server(args.host, args.port)
    scheme = "https" if os.environ.get("JP_TLS_CERT") and os.environ.get("JP_TLS_KEY") else "http"
    print(f"UI serving {ROOT} on {scheme}://{args.host}:{args.port} (/api → {Handler.upstream.geturl()})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
