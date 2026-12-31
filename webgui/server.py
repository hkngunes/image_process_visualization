"""HTTP server for the GUI. Standard library, NumPy and Pillow only.

    python -m webgui [--port 8000]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import numpy as np
from PIL import Image, ImageOps

from visualize.visualize import to_display

from .algorithms import ALGORITHMS, GROUPS, Algorithm, Images
from .algorithms.base import Picture, Plot
from .tracker import Snapshot, assigned_names, executable_lines, highlight, record, replay

HERE = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_SIDE = 1280       # larger uploads are shrunk so updates stay live
MAX_UPLOADS_KEPT = 12

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
# Demo image files by id. The id is the file name without its extension.
DEMOS = {p.stem: p for p in sorted((HERE / "demo").iterdir()) if p.suffix in (".png", ".jpg")}


class RequestError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------

def decode_image(source: Any) -> tuple[np.ndarray, tuple[int, int]]:
    """Read a file as uint8 gray or RGB. Also returns the original (w, h)."""
    img = ImageOps.exif_transpose(Image.open(source))
    size = img.size
    if img.mode.startswith("I") or img.mode == "F":
        img = Image.fromarray(to_display(np.asarray(img)))
    else:
        img = img.convert("L" if img.mode in ("1", "L", "LA") else "RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return np.asarray(img), size


def encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def data_url(arr: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(encode_png(arr)).decode()


class ImageStore:
    """The demo images, plus the most recent uploads (in memory only)."""

    def __init__(self) -> None:
        self._demos = {id_: decode_image(path)[0] for id_, path in DEMOS.items()}
        self._uploads: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, data: bytes) -> dict:
        try:
            arr, (w, h) = decode_image(io.BytesIO(data))
        except Exception as exc:  # Pillow raises many types for bad files
            raise RequestError(400, "That file could not be read as an image.") from exc
        id_ = "u" + hashlib.sha256(data).hexdigest()[:16]
        with self._lock:
            self._uploads[id_] = arr
            self._uploads.move_to_end(id_)
            while len(self._uploads) > MAX_UPLOADS_KEPT:
                self._uploads.popitem(last=False)
        return {**self.info(id_), "original": [w, h]}

    def get(self, id_: str) -> np.ndarray:
        with self._lock:
            arr = self._demos.get(id_)
            if arr is None:
                arr = self._uploads.get(id_)
        if arr is None:
            raise RequestError(404, "This image is no longer on the server. Upload it again.")
        return arr

    def info(self, id_: str) -> dict:
        h, w = self.get(id_).shape[:2]
        return {"id": id_, "width": w, "height": h}

    def demo(self, id_: str) -> dict:
        # A demo made for one algorithm is named <algorithm id>_<something>.
        prefix = next((f"{a}_" for a in ALGORITHMS if id_.startswith(f"{a}_")), "")
        return {**self.info(id_), "title": id_.removeprefix(prefix).replace("_", " ").capitalize()}


# --------------------------------------------------------------------------
# Tracker state as JSON
# --------------------------------------------------------------------------

def _number(x: Any) -> str:
    if isinstance(x, (complex, np.complexfloating)):
        return f"{x:.4g}"
    return str(int(x)) if float(x).is_integer() else f"{float(x):.4g}"


def _picture(a: np.ndarray, max_side: int | None) -> dict:
    """Draw an array. Values that do not fit 0-255 are stretched to be visible."""
    if np.iscomplexobj(a):
        a = np.log1p(np.abs(a))  # spectra span too many magnitudes for a linear scale
    stretched = bool(a.min() < 0 or a.max() > 255 or a.max() <= 1)
    if max_side:
        stride = max(1, -(-max(a.shape[:2]) // max_side))
        a = a[::stride, ::stride]
    if stretched:
        a = to_display(a.astype(np.float64))
    return {"thumb": data_url(np.clip(a, 0, 255).astype(np.uint8)), "stretched": stretched}


def describe_value(name: str, value: Any, full: bool = False) -> dict:
    """Summarize a variable for display. ``full`` keeps every value in the preview."""
    if not isinstance(value, np.ndarray):
        # NumPy scalars as plain numbers: 3 instead of np.int64(3).
        text = repr(value.item() if isinstance(value, np.generic) else value)
        return {"name": name, "type": type(value).__name__,
                "text": text if len(text) <= 200 else text[:200] + "..."}
    shape = " × ".join(map(str, value.shape))
    out = {"name": name, "type": f"{value.dtype} [{shape}]"}
    return {**out, **_describe_array(value, full)}


def _describe_array(a: np.ndarray, full: bool = False) -> dict:
    if a.size == 0:
        return {"text": "empty"}
    if a.size <= 8:
        return {"text": "[" + ", ".join(_number(x) for x in a.ravel()) + "]"}
    if np.iscomplexobj(a):
        size = np.abs(a)
        out: dict = {"text": f"magnitude min {_number(size.min())}, max {_number(size.max())}"}
    else:
        out = {"text": f"min {_number(a.min())}, max {_number(a.max())}, mean {_number(a.mean())}"}
    if a.ndim == 3 and a.shape[2] == 1:  # gray kept as an image with one channel
        a = a[..., 0]
    if a.size == max(a.shape):  # one long axis: plot it
        flat = a.ravel()
        parts = np.array_split(flat, flat.size if full else min(64, flat.size))
        out["plot"] = _finite([np.abs(p).max() if np.iscomplexobj(p) else p.max() for p in parts])
    elif a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 3):
        out.update(_picture(a, None if full else 72))
    return out


def _finite(values: Any) -> list[float]:
    """As plain floats. JSON has no NaN or infinity."""
    return np.nan_to_num(np.asarray(values, dtype=np.float64)).tolist()


def describe_panel(panel: Picture | Plot) -> dict:
    if isinstance(panel, Plot):
        marker = panel.marker if panel.marker is not None else ()
        return {"title": panel.title, "plot": _finite(panel.values),
                "markers": _finite(np.atleast_1d(marker))}
    h, w = panel.image.shape[:2]
    return {"title": panel.title, **_picture(panel.image, 512), "size": [w, h],
            "tile": _ints(panel.tile)}


def _ints(tile: Any) -> list[int] | None:
    return [int(v) for v in tile] if tile is not None else None


def describe_state(alg: Algorithm, images: Images, snap: Snapshot) -> dict:
    frame = snap.frames[-1]
    variables = []
    if snap.kind == "return":
        variables.append({**describe_value("return value", snap.value), "returned": True})
    for name, value in frame.f_locals.items():
        item = describe_value(name, value)
        partial = alg.partial(name, value, snap) if isinstance(value, np.ndarray) else None
        if partial:
            valid, note = partial
            text = note if valid.size == 0 else f"{note}, {_describe_array(valid)['text']}"
            item = {"name": name, "type": item["type"], "text": text}
        variables.append(item)
    view = alg.view(images, snap)
    return {
        "stack": [f.f_code.co_name for f in snap.frames],
        "line": frame.f_lineno,
        "variables": variables,
        "image": data_url(view.image),
        "caption": view.caption,
        "tile": _ints(view.tile),
        "panels": [describe_panel(p) for p in view.panels],
    }


def find_variable(snap: Snapshot, name: str) -> dict:
    """One variable in full, for the enlarged preview."""
    if name == "return value" and snap.kind == "return":
        return describe_value(name, snap.value, full=True)
    variables = snap.frames[-1].f_locals
    if name not in variables:
        raise RequestError(404, f"{name} does not exist at this step.")
    return describe_value(name, variables[name], full=True)


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

def page_path(alg: Algorithm) -> str:
    return "/" + alg.id.replace("_", "-")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    store: ImageStore

    def do_GET(self) -> None:
        self._respond(self._get)

    def do_POST(self) -> None:
        self._respond(self._post)

    def _respond(self, handle) -> None:
        try:
            handle()
        except RequestError as exc:
            self._json({"error": str(exc)}, exc.status)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser went away
        except Exception as exc:
            self.log_error("%s: %s", type(exc).__name__, exc)
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _get(self) -> None:
        url = urlsplit(self.path)
        query = dict(parse_qsl(url.query))
        pages = {page_path(a) for a in ALGORITHMS.values()}
        if url.path in STATIC or url.path in pages:
            file, mime = STATIC[url.path if url.path in STATIC else "/"]
            self._send((HERE / "static" / file).read_bytes(), mime)
        elif url.path == "/api/config":
            self._json({"groups": [
                {"title": title,
                 "algorithms": [self._describe(ALGORITHMS[i]) for i in ids if i in ALGORITHMS]}
                for title, ids in GROUPS.items()]})
        elif match := re.fullmatch(r"/api/images/(\w+)", url.path):
            self._send(encode_png(self.store.get(match[1])), "image/png")
        elif match := re.fullmatch(r"/api/(\w+)/(run|source|trace|state|variable)", url.path):
            alg = ALGORITHMS.get(match[1])
            if alg is None:
                raise RequestError(404, f"Unknown algorithm: {match[1]}")
            getattr(self, f"_{match[2]}")(alg, query)
        else:
            raise RequestError(404, "Not found")

    def _describe(self, alg: Algorithm) -> dict:
        info = alg.describe()
        for item in info["inputs"]:
            item["demos"] = [self.store.demo(id_) for id_ in item["demos"]]
        return {**info, "path": page_path(alg)}

    def _post(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if self.path != "/api/images" or not 0 < length <= MAX_UPLOAD_BYTES:
            self.close_connection = True  # the body is left unread
            if self.path != "/api/images":
                raise RequestError(404, "Not found")
            raise RequestError(413 if length else 400,
                               f"Images can be up to {MAX_UPLOAD_BYTES // 2**20} MB."
                               if length else "The file is empty.")
        self._json(self.store.add(self.rfile.read(length)))

    def _inputs(self, alg: Algorithm, query: dict) -> tuple[Images, dict]:
        images = {i.name: self.store.get(query.get(i.name, "")) for i in alg.inputs}
        try:
            return images, {p.name: p.parse(query.get(p.name, str(p.default))) for p in alg.params}
        except ValueError as exc:
            raise RequestError(400, str(exc)) from exc

    def _run(self, alg: Algorithm, query: dict) -> None:
        images, params = self._inputs(alg, query)
        start = time.perf_counter()
        out = alg.run(images, params)
        ms = (time.perf_counter() - start) * 1000
        self._send(encode_png(out), "image/png", {"X-Compute-Ms": f"{ms:.0f}"})

    def _source(self, alg: Algorithm, query: dict) -> None:
        self._json({"lines": highlight(alg.source), "executable": executable_lines(alg.source),
                    "assigns": assigned_names(alg.source)})

    def _trace(self, alg: Algorithm, query: dict) -> None:
        images, params = self._inputs(alg, query)
        self._json(record(alg.source, lambda: alg.run(images, params)))

    def _state(self, alg: Algorithm, query: dict) -> None:
        self._json(self._replay(alg, query, lambda images, snap: describe_state(alg, images, snap)))

    def _variable(self, alg: Algorithm, query: dict) -> None:
        name = query.get("name", "")
        self._json(self._replay(alg, query, lambda images, snap: find_variable(snap, name)))

    def _replay(self, alg: Algorithm, query: dict, inspect) -> dict:
        images, params = self._inputs(alg, query)
        try:
            return replay(alg.source, lambda: alg.run(images, params), int(query.get("step", 0)),
                          lambda snap: inspect(images, snap))
        except (IndexError, ValueError) as exc:
            raise RequestError(400, str(exc)) from exc

    def _json(self, value: Any, status: int = 200) -> None:
        self._send(json.dumps(value).encode(), "application/json", status=status)

    def _send(self, body: bytes, mime: str, headers: dict | None = None, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code="-", size="-") -> None:
        pass  # dragging a slider would flood the terminal


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        # A closed browser tab drops its connection. That is not worth a traceback.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def make_server(port: int = 8000) -> Server:
    Handler.store = ImageStore()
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
