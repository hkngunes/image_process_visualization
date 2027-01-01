"""Answers the page's requests, without caring how they arrive.

``server.py`` puts this behind HTTP. In the version that runs entirely in a
browser, ``static/worker.js`` calls it directly. Both share all of this code.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

import numpy as np
from PIL import Image, ImageOps

from visualize.visualize import on_white, to_display

from . import __version__, lab
from .algorithms import ALGORITHMS, GROUPS, Algorithm, Images
from .algorithms.base import Picture, Plot, Stage, finished
from .lessons import HERE as LESSONS, LEVELS, figures, picture, render, subjects
from .pseudocode import LANGUAGES, load
from .tracker import Snapshot, assigned_names, executable_lines, highlight, record, replay

HERE = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_SIDE = 1280       # larger uploads are shrunk so updates stay live
MAX_UPLOADS_KEPT = 12
TOO_LARGE = f"Images can be up to {MAX_UPLOAD_BYTES // 2**20} MB."

# Demo image files by id. The id is the file name without its extension.
DEMOS = {p.stem: p for p in sorted((HERE / "demo").iterdir()) if p.suffix in (".png", ".jpg")}
# What they show.
DEMO_TITLES = {
    "demo_1": "Dim table",
    "demo_2": "Moon",
    "demo_3": "Rocket",
    "demo_4": "Cat",
    "demo_5": "Coffee",
    "demo_6": "Retina",
    "demo_7": "Coins",
    "demo_8": "Camera",
    "demo_9": "Text",
    "demo_10": "Noisy cat",
    "demo_11": "Shapes",
    "demo_12": "Salt pepper",
    "demo_13": "Road",
    "demo_14": "Brick",
    "demo_15": "Chessboard",
    "demo_16": "Specks",
    "demo_17": "Strokes",
    "demo_18": "Stripes",
}

# Formats an output can be saved in: file name ending -> (name in Pillow, type, options).
FORMATS: dict[str, tuple[str, str, dict]] = {
    "png": ("PNG", "image/png", {"optimize": True}),
    "jpg": ("JPEG", "image/jpeg", {"quality": 95, "subsampling": 0}),
    "webp": ("WEBP", "image/webp", {"lossless": True}),
    "bmp": ("BMP", "image/bmp", {}),
    "gif": ("GIF", "image/gif", {}),
    "tiff": ("TIFF", "image/tiff", {}),
}
FORMATS |= {"jpeg": FORMATS["jpg"], "tif": FORMATS["tiff"]}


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
        img = on_white(img).convert("L" if img.mode in ("1", "L", "LA") else "RGB")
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
        self._demos: dict[str, np.ndarray] = {}  # decoded when first needed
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
            if id_ in DEMOS and id_ not in self._demos:
                self._demos[id_] = decode_image(DEMOS[id_])[0]
            arr = self._demos.get(id_, self._uploads.get(id_))
        if arr is None:
            raise RequestError(404, "This image is no longer available. Upload it again.")
        return arr

    def info(self, id_: str) -> dict:
        h, w = self.get(id_).shape[:2]
        return {"id": id_, "width": w, "height": h}

    def demo(self, id_: str) -> dict:
        return {**self.info(id_), "title": DEMO_TITLES[id_], "file": DEMOS[id_].name,
                "src": f"api/images/{id_}", "thumb": f"api/images/{id_}"}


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
    is_mask = a.dtype == np.bool_
    # Whole numbers in another type than images have are often the labels of a few groups.
    few_labels = a.dtype.kind in "iu" and a.dtype != np.uint8 and a.max() < 64
    stretched = not is_mask and bool(a.min() < 0 or a.max() > 255 or a.max() <= 1 or few_labels)
    if max_side:
        stride = max(1, -(-max(a.shape[:2]) // max_side))
        a = a[::stride, ::stride]
    if stretched or is_mask:
        a = to_display(a if is_mask else a.astype(np.float64))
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
        if np.iscomplexobj(a):
            parts = [np.abs(p) for p in parts]
        out["plot"] = _finite([max(p.max(), p.min(), key=abs) for p in parts])  # furthest from zero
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


def _shown_variables(alg: Algorithm, snap: Snapshot, pseudo: str | None) -> dict[str, tuple[str, Any]]:
    """Name on the page -> (name in the source, value)."""
    if pseudo:
        return load(alg.id, alg.source).variables(snap.frames, pseudo)
    return {name: (name, value) for name, value in snap.frames[-1].f_locals.items()}


def describe_state(alg: Algorithm, images: Images, snap: Snapshot, pseudo: str | None = None) -> dict:
    """``pseudo`` is the language of the pseudocode, or None for the real code."""
    line = snap.frames[-1].f_lineno
    variables = []
    if snap.kind == "return":
        variables.append({**describe_value("return value", snap.value), "returned": True})
    for name, (variable, value) in _shown_variables(alg, snap, pseudo).items():
        item = describe_value(name, value)
        partial = alg.partial(variable, value, snap) if isinstance(value, np.ndarray) else None
        if partial:
            valid, note = partial
            text = note if valid.size == 0 else f"{note}, {_describe_array(valid)['text']}"
            item = {"name": name, "type": item["type"], "text": text}
        variables.append(item)
    if pseudo:
        code = load(alg.id, alg.source)
        line = code.end if finished(snap) else code.at.get(line, code.end)
    view = alg.view(images, snap)
    return {
        "stack": [] if pseudo else [f.f_code.co_name for f in snap.frames],
        "line": line,
        "variables": variables,
        "image": data_url(view.image),
        "caption": view.caption,
        "tile": _ints(view.tile),
        "panels": [describe_panel(p) for p in view.panels],
    }


def find_variable(alg: Algorithm, snap: Snapshot, name: str, pseudo: str | None = None) -> dict:
    """One variable in full, for the enlarged preview."""
    if name == "return value" and snap.kind == "return":
        return describe_value(name, snap.value, full=True)
    variables = _shown_variables(alg, snap, pseudo)
    if name not in variables:
        raise RequestError(404, f"{name} does not exist at this step.")
    return describe_value(name, variables[name][1], full=True)


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------

@dataclass
class Reply:
    body: bytes
    mime: str
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)


def reply_json(value: Any, status: int = 200) -> Reply:
    return Reply(json.dumps(value).encode(), "application/json", status)


def _language(query: dict) -> str | None:
    """The language of the pseudocode, if the request is about that."""
    return query.get("pseudo") if query.get("pseudo") in LANGUAGES else None


def _whole(query: dict, name: str) -> int:
    try:
        return int(query.get(name, 0))
    except ValueError:
        raise ValueError(f"{name} must be a whole number") from None


class Api:
    def __init__(self) -> None:
        self.store = ImageStore()
        self.lab = lab.Lab(self.store.get)

    def handle(self, method: str, target: str, body: bytes = b"") -> Reply:
        """Answer one request, e.g. ``handle("GET", "api/clahe/run?image=moon")``."""
        try:
            url = urlsplit(target)
            return self._route(method, url.path.strip("/"), dict(parse_qsl(url.query)), body)
        except RequestError as exc:
            return reply_json({"error": str(exc)}, exc.status)
        except Exception as exc:
            print(f"{target}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return reply_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _route(self, method: str, path: str, query: dict, body: bytes) -> Reply:
        if method == "POST" and path == "api/images":
            if not 0 < len(body) <= MAX_UPLOAD_BYTES:
                raise RequestError(400, "The file is empty." if not body else TOO_LARGE)
            return reply_json(self.store.add(body))
        if method == "GET" and path == "api/config":
            return reply_json(self.config())
        if method == "GET" and (match := re.fullmatch(r"api/images/(\w+)", path)):
            return Reply(encode_png(self.store.get(match[1])), "image/png")
        if method == "GET" and (match := re.fullmatch(rf"api/{lab.ID}/(run|stages|stage)", path)):
            return self._lab(match[1], query)
        if method == "GET" and (match := re.fullmatch(r"api/(\w+)/(run|source|trace|state|variable)", path)):
            alg = ALGORITHMS.get(match[1])
            if alg is None:
                raise RequestError(404, f"Unknown algorithm: {match[1]}")
            return getattr(self, f"_{match[2]}")(alg, query)
        if method == "GET" and (match := re.fullmatch(r"lessons/(\w+)/(\w+)\.(html|png)", path)):
            return self._lesson(*match.groups())
        raise RequestError(404, "Not found")

    def _lesson(self, id_: str, name: str, kind: str) -> Reply:
        """A lesson, or one of the pictures made by its ``figures.py``."""
        if id_ not in subjects() or (kind == "html" and not (name in LEVELS and (LESSONS / id_ / f"{name}.html").exists())):
            raise RequestError(404, "Not found")
        if kind == "png":
            if name not in figures(id_):
                raise RequestError(404, "Not found")
            return Reply(encode_png(picture(id_, "figure", name)), "image/png")
        address = {"demo": "api/images/{}", "run": f"api/{id_}/run?{{}}", "figure": f"lessons/{id_}/{{}}.png"}
        return Reply(render(id_, name, lambda kind, value: address[kind].format(value)).encode(), "text/html; charset=utf-8")

    def config(self) -> dict:
        return {"groups": [{"title": lab.GROUP, "algorithms": [self._describe_lab()]}] + [
            {"title": title,
             "algorithms": [self._describe(ALGORITHMS[i]) for i in ids if i in ALGORITHMS]}
            for title, ids in GROUPS.items()], "formats": list(FORMATS), "version": __version__}

    def _describe(self, alg: Algorithm) -> dict:
        info = alg.describe()
        first = "&".join(f"{i.name}={i.demos[0]}" for i in alg.inputs)
        for item in info["inputs"]:
            item["demos"] = [self.store.demo(id_) for id_ in item["demos"]]
        return {**info, "slug": alg.id.replace("_", "-"),
                # Pictures for the home page card.
                "before": info["inputs"][0]["demos"][0]["src"],
                "after": f"api/{alg.id}/run?{first}"}

    def _describe_lab(self) -> dict:
        """Like an algorithm without parameters. ``steps`` is the chain it starts with."""
        steps = lab.start_steps()
        query = urlencode({"image": lab.DEMOS[0], "steps": json.dumps(steps)})
        demos = [self.store.demo(id_) for id_ in lab.DEMOS]
        return {"id": lab.ID, "slug": lab.ID, "short": lab.ID, "title": lab.TITLE, "summary": lab.SUMMARY,
                "lesson": lab.LESSON, "file": "", "histograms": False, "params": [],
                "inputs": [{"name": "image", "label": "Input", "demos": demos}],
                "steps": steps, "max_steps": lab.MAX_STEPS,
                "before": demos[0]["src"], "after": f"api/{lab.ID}/run?{query}"}

    def _lab(self, wanted: str, query: dict) -> Reply:
        image = query.get("image", "")
        try:
            steps = lab.parse_steps(query.get("steps", "[]"))
            number = _whole(query, "number")
        except ValueError as exc:
            raise RequestError(400, str(exc)) from exc
        if wanted == "run":
            return self._picture(lambda: self.lab.run(image, steps), query)
        start = Stage("Input", "The image before the first step.", self.store.get(image))
        groups = self.lab.stages(image, steps)
        if wanted == "stages":
            describe = lambda s: {"title": s.title, "text": s.text, "thumb": _picture(s.image, 160)["thumb"]}
            titles = ["Input", *(step.alg.title for step in steps)]
            return reply_json({"steps": [{"title": title, "stages": [describe(s) for s in stages]}
                                         for title, stages in zip(titles, [[start], *groups])]})
        stages = [start, *(s for group in groups for s in group)]
        if not 0 <= number < len(stages):
            raise RequestError(400, f"stage {number} is outside the run (0-{len(stages) - 1})")
        stage = stages[number]
        return reply_json({"image": data_url(stage.image), "caption": stage.text,
                           "panels": [describe_panel(p) for p in stage.panels]})

    def _inputs(self, alg: Algorithm, query: dict) -> tuple[Images, dict]:
        images = {i.name: self.store.get(query.get(i.name, "")) for i in alg.inputs}
        try:
            return images, {p.name: p.parse(query.get(p.name, str(p.default))) for p in alg.params}
        except ValueError as exc:
            raise RequestError(400, str(exc)) from exc

    def _run(self, alg: Algorithm, query: dict) -> Reply:
        images, params = self._inputs(alg, query)
        return self._picture(lambda: alg.run(images, params), query)

    def _picture(self, run: Callable[[], np.ndarray], query: dict) -> Reply:
        """The output as an image file, in the wanted format."""
        start = time.perf_counter()
        out = run()
        ms = (time.perf_counter() - start) * 1000
        headers = {"X-Compute-Ms": f"{ms:.0f}"}
        if "format" not in query:
            return Reply(encode_png(out), "image/png", headers=headers)
        if query["format"] not in FORMATS:
            raise RequestError(400, f"Unknown format: {query['format']}")
        name, mime, options = FORMATS[query["format"]]
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, name, **options)
        return Reply(buf.getvalue(), mime, headers=headers)

    def _source(self, alg: Algorithm, query: dict) -> Reply:
        return reply_json({"lines": highlight(alg.source), "executable": executable_lines(alg.source),
                           "assigns": assigned_names(alg.source),
                           "pseudo": load(alg.id, alg.source).describe(_language(query) or LANGUAGES[0])})

    def _trace(self, alg: Algorithm, query: dict) -> Reply:
        images, params = self._inputs(alg, query)
        trace = record(alg.source, lambda: alg.run(images, params))
        return reply_json({**trace, "pseudo": load(alg.id, alg.source).steps(trace)})

    def _state(self, alg: Algorithm, query: dict) -> Reply:
        return self._replay(alg, query, lambda images, snap: describe_state(alg, images, snap, _language(query)))

    def _variable(self, alg: Algorithm, query: dict) -> Reply:
        name = query.get("name", "")
        return self._replay(alg, query, lambda images, snap: find_variable(alg, snap, name, _language(query)))

    def _replay(self, alg: Algorithm, query: dict, inspect) -> Reply:
        images, params = self._inputs(alg, query)
        try:
            return reply_json(replay(alg.source, lambda: alg.run(images, params), _whole(query, "step"),
                                     lambda snap: inspect(images, snap)))
        except (IndexError, ValueError) as exc:
            raise RequestError(400, str(exc)) from exc
