"""Building blocks for describing an algorithm to the GUI.

Each module in this package holds one ``ALGORITHM = Algorithm(...)``. The home
page card, image panels, controls and tracker are all built from it.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..tracker import Snapshot


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    min: float
    max: float
    step: float
    default: float
    hint: str = ""
    short: str = ""  # in the name of a saved image, e.g. gss in demo_5_canny_gss_1_4

    def parse(self, text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{self.label} must be a number") from None
        if not math.isfinite(value) or not self.min <= value <= self.max:
            raise ValueError(f"{self.label} must be between {self.min:g} and {self.max:g}")
        if isinstance(self.step, int):
            if (value - self.min) % self.step:
                raise ValueError(f"{self.label} must go up from {self.min:g} in steps of {self.step}")
            return int(value)
        return value


@dataclass(frozen=True)
class Choice:
    """A parameter picked from a list of ``(value, label)`` options."""

    name: str
    label: str
    options: tuple[tuple[str, str], ...]
    default: str
    hint: str = ""
    short: str = ""

    def parse(self, text: str) -> str:
        if text not in dict(self.options):
            raise ValueError(f"{self.label}: unknown option {text!r}")
        return text


@dataclass(frozen=True)
class ImageInput:
    """An image the algorithm needs. ``demos`` are file names in ``webgui/demo``,
    without the extension. ``DEMO_TITLES`` in ``api.py`` says what they show.
    The first one is selected at the start."""

    name: str
    label: str
    demos: tuple[str, ...]


Images = dict[str, np.ndarray]  # by ImageInput.name


@dataclass
class Picture:
    """A small extra image next to the main one, e.g. a kernel or a spectrum.

    Any 2-D or RGB array. Values that do not fit 0-255 are stretched.
    """

    title: str
    image: np.ndarray
    tile: tuple[int, int, int, int] | None = None  # x, y, width, height


@dataclass
class Plot:
    """A small extra bar plot of a 1-D array, e.g. a histogram or a curve.

    ``marker`` draws a vertical line at an index, or at several.
    """

    title: str
    values: np.ndarray
    marker: float | tuple[float, ...] | None = None


@dataclass
class View:
    """What the output panel shows while the tracker is paused.

    ``image`` is a uint8 gray or RGB array and keeps the size of the input, so
    zooming in on a detail works across steps. ``tile`` outlines the area
    being worked on. ``panels`` are shown in a row under the image.
    """

    image: np.ndarray
    caption: str
    tile: tuple[int, int, int, int] | None = None  # x, y, width, height
    panels: tuple[Picture | Plot, ...] = ()


@dataclass
class Stage:
    """What the image looks like after one large part of an algorithm.

    ``title`` names the part in a few words and ``text`` explains it in a
    sentence, for someone who does not know the algorithm.
    """

    title: str
    text: str
    image: np.ndarray
    panels: tuple[Picture | Plot, ...] = ()


@dataclass(frozen=True)
class Stages:
    """Splits a run into its few main parts, for the workshop (``webgui/workshop.py``).

    ``reads`` maps functions of the source file to the variables needed from
    them. ``make(images, params, seen, out)`` gets these as ``seen[function][call][variable]``,
    as they were when the function returned, and lists the stages. The image of
    the last one is ``out``.
    """

    reads: dict[str, tuple[str, ...]]
    make: Callable[[Images, dict, dict[str, list[dict]], np.ndarray], list[Stage]]


@dataclass(frozen=True)
class Algorithm:
    id: str
    short: str  # in the name of a saved image
    title: str
    summary: str
    source: Path
    # The first input is the one the algorithm changes.
    inputs: tuple[ImageInput, ...]
    params: tuple[Param | Choice, ...]
    run: Callable[[Images, dict], np.ndarray]
    # Picks the picture that best represents a paused run.
    view: Callable[[Images, Snapshot], View]
    stages: Stages
    # For arrays filled in gradually: (valid part, note), or None if complete.
    partial: Callable[[str, np.ndarray, Snapshot], tuple[np.ndarray, str] | None] = lambda *_: None
    # Shows a histogram under every image, with the target's outline on the output.
    histograms: bool = False

    def describe(self) -> dict:
        return {"id": self.id, "short": self.short, "title": self.title, "summary": self.summary,
                "file": f"{self.source.parent.name}/{self.source.name}",
                "histograms": self.histograms,
                "inputs": [asdict(i) for i in self.inputs],
                "params": [asdict(p) for p in self.params]}


def to_uint8(a: np.ndarray) -> np.ndarray:
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def as_gray(image: np.ndarray) -> np.ndarray:
    """The brightness of an image, as the algorithms compute it."""
    return image if image.ndim == 2 else to_uint8(image @ np.array([0.299, 0.587, 0.114]))


def level_counts(image: np.ndarray) -> np.ndarray:
    return np.bincount(as_gray(image).ravel(), minlength=256)


def scopes(snap: Snapshot) -> dict[str, dict]:
    """Local variables of every active function, by function name."""
    return {f.f_code.co_name: f.f_locals for f in snap.frames}


def finished(snap: Snapshot) -> bool:
    """True at the last step, where ``snap.value`` is the final output."""
    return snap.kind == "return" and len(snap.frames) == 1
