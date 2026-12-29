#!/usr/bin/env python3
"""Tiny static server for the vkop inference visualization page.

Offline bundles (tools/inference_viz/bundles/<id>/) are served read-only under
/bundles/<id>/...; the single-page app is served at /.

Also exposes a *reserved* live endpoint, GET /api/live, which returns 204 until
a live data source is attached (see README "Live mode").  Nothing here talks to
a GPU and no generation route exists: the page is a replay/debug surface, not
a backend.

Usage:
    python3 tools/inference_viz/serve.py [--host 127.0.0.1] [--port 8790]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLES = HERE / "bundles"
WEB = HERE / "web"


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep stdout quiet unless errors
        if args and str(args[0]).startswith("4"):
            sys.stderr.write("[viz] " + (fmt % args) + "\n")

    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/bundles":
            items = []
            if BUNDLES.is_dir():
                for d in sorted(BUNDLES.iterdir()):
                    mp = d / "manifest.json"
                    if mp.is_file():
                        try:
                            m = json.loads(mp.read_text(encoding="utf-8"))
                            items.append(
                                {
                                    "id": d.name,
                                    "title": m.get("title", d.name),
                                    "kind": m.get("kind", ""),
                                    "device": m.get("device", ""),
                                    "description": m.get("description", ""),
                                    "created": m.get("created", ""),
                                }
                            )
                        except Exception:
                            pass
            self._send(
                json.dumps({"bundles": items}, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )
            return
        if path == "/api/live":
            # Reserved for a live source (see README). 204 = no source attached.
            self.send_response(204)
            self.end_headers()
            return
        if path == "/" or path == "/index.html":
            return self._serve_file(WEB / "index.html", "text/html; charset=utf-8")
        if path.startswith("/web/"):
            rel = path[len("/web/"):]
            if ".." in rel:
                self._send(b"bad path", "text/plain", 400)
                return
            return self._serve_file(WEB / rel)
        if path.startswith("/bundles/"):
            rel = path[len("/bundles/"):]
            if ".." in rel or rel.startswith("/"):
                self._send(b"bad path", "text/plain", 400)
                return
            return self._serve_file(BUNDLES / rel)
        return self._send(b"not found", "text/plain", 404)

    def _serve_file(self, fp: Path, ctype: str | None = None):
        if not fp.is_file():
            self._send(b"not found", "text/plain", 404)
            return
        if ctype is None:
            ctype = self.guess_type(str(fp))
        data = fp.read_bytes()
        self._send(data, ctype)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"[viz] http://{a.host}:{a.port}/  (bundles: {BUNDLES})", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
