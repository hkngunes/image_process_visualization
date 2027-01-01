"""The lessons about the algorithms and, for the lab, about image processing in general.

``lessons/<id>/<level>.html`` holds one lesson in all languages, and
``lessons/README.md`` explains how to write one. Its pictures are made here,
by the algorithms themselves:

    <img data-demo="demo_5"/>                   a demo image
    <img data-run="image=demo_5&amp;sigma=3"/>  the output, other parameters at their defaults
    <img data-figure="thin"/>                   what thin() in lessons/<id>/figures.py returns
"""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qsl

import numpy as np

HERE = Path(__file__).resolve().parent / "lessons"
LEVELS = ("intro", "advanced", "professional")
KINDS = ("demo", "run", "figure")


def subjects() -> tuple[str, ...]:
    """Everything there are lessons about: image processing in general, and each algorithm."""
    from .algorithms import ALGORITHMS
    from .lab import ID
    return (ID, *ALGORITHMS)


def demo(id_: str) -> np.ndarray:
    """A demo image as uint8, gray or RGB. For ``figures.py``."""
    from .api import DEMOS, decode_image
    return decode_image(DEMOS[id_])[0]


@lru_cache(maxsize=None)
def _figures(id_: str):
    spec = importlib.util.spec_from_file_location(f"lesson_figures_{id_}", HERE / id_ / "figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def figures(id_: str) -> set[str]:
    """The pictures that the ``figures.py`` of a subject can make."""
    module = _figures(id_)
    return {name for name, value in vars(module).items()
            if not name.startswith("_") and getattr(value, "__module__", None) == module.__name__}


@lru_cache(maxsize=256)
def picture(id_: str, kind: str, value: str) -> np.ndarray:
    """The pixels of one picture of a lesson about the algorithm ``id_``."""
    from .algorithms import ALGORITHMS
    if kind == "demo":
        return demo(value)
    if kind == "figure":
        if value.startswith("_"):
            raise ValueError(f"{value} is not a figure")
        return getattr(_figures(id_), value)()
    alg, query = ALGORITHMS[id_], dict(parse_qsl(value))
    unknown = set(query) - {i.name for i in alg.inputs} - {p.name for p in alg.params}
    if unknown:
        raise ValueError(f"{id_} has no {', '.join(sorted(unknown))}")
    images = {i.name: demo(query[i.name]) for i in alg.inputs}
    return alg.run(images, {p.name: p.parse(query.get(p.name, str(p.default))) for p in alg.params})


def parse(id_: str, level: str) -> ET.Element:
    return ET.fromstring((HERE / id_ / f"{level}.html").read_text(encoding="utf-8"))


def render(id_: str, level: str, address: Callable[[str, str], str]) -> str:
    """The lesson for the page. ``address(kind, value)`` says where a picture is."""
    lesson = parse(id_, level)
    for img in lesson.iter("img"):
        for kind in KINDS:
            value = img.attrib.pop(f"data-{kind}", None)
            if value is not None:
                img.set("src", address(kind, value))
                img.set("loading", "lazy")
                # The size keeps the text from jumping when the picture arrives. Outputs are as large as the input.
                size = picture(id_, "demo", dict(parse_qsl(value))["image"]) if kind == "run" else picture(id_, kind, value)
                img.set("height", str(size.shape[0]))
                img.set("width", str(size.shape[1]))
    return ET.tostring(lesson, encoding="unicode", method="html")
