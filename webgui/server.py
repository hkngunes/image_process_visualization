"""HTTP server for the GUI. Standard library, NumPy and Pillow only.

    python -m webgui [--port 8000]
"""

from __future__ import annotations

import argparse
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import local
from .algorithms import ALGORITHMS
from .api import MAX_UPLOAD_BYTES, TOO_LARGE, Api, Reply, reply_json

MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "text/javascript; charset=utf-8", ".png": "image/png", ".webp": "image/webp",
        ".woff2": "font/woff2",
        ".webmanifest": "application/manifest+json"}
STATIC = {f"/{p.name}": p for p in (Path(__file__).resolve().parent / "static").iterdir()
          if p.suffix in MIME}
STATIC["/"] = STATIC["/index.html"]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    api: Api

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in STATIC:
            self._send(Reply(STATIC[path].read_bytes(), MIME[STATIC[path].suffix]))
        elif path.strip("/").replace("-", "_") in ALGORITHMS:  # addresses from before
            self._send(Reply(b"", "text/plain", 302, {"Location": f"/#{path.strip('/')}"}))
        else:
            self._answer("GET")

    def do_POST(self) -> None:
        self._answer("POST")

    def do_DELETE(self) -> None:
        self._answer("DELETE")

    def _answer(self, method: str) -> None:
        on_files = local.is_local(self.path)
        length = self.headers.get("Content-Length") or "0"
        if not (length.isascii() and length.isdigit()) or "Transfer-Encoding" in self.headers:
            self.close_connection = True  # nobody knows where the body ends
            self._send(reply_json({"error": "The length of the request is missing or wrong."}, 400))
            return
        length = int(length)
        if on_files and not local.from_own_page(self.headers):
            self.close_connection = True  # the body is left unread
            length = 0
        elif length > (limit := local.max_body(self.path) if on_files else MAX_UPLOAD_BYTES):
            self.close_connection = True
            error = (TOO_LARGE if limit == MAX_UPLOAD_BYTES else f"Backups can be up to {limit // 2**20} MB." if limit
                     else "This address takes no data.")
            self._send(reply_json({"error": error}, 413))
            return
        body = self.rfile.read(length)
        self._send(local.handle(method, self.path, self.headers, body) if on_files
                   else self.api.handle(method, self.path, body))

    def _send(self, reply: Reply) -> None:
        self.send_response(reply.status)
        self.send_header("Content-Type", reply.mime)
        self.send_header("Content-Length", str(len(reply.body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in reply.headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(reply.body)

    def log_request(self, code="-", size="-") -> None:
        pass  # dragging a slider would flood the terminal


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        # A closed browser tab drops its connection. That is not worth a traceback.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def make_server(port: int = 8000) -> Server:
    Handler.api = Api()
    return Server(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m webgui", description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        server = make_server(args.port)
    except OSError as exc:
        parser.exit(1, f"Cannot use port {args.port}: {exc.strerror}. Try --port {args.port + 1}\n")
    print(f"Open http://localhost:{server.server_address[1]}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
