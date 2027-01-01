"""Otsu threshold in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from otsu_threshold import otsu_threshold

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Plot, Stage, Stages, View, finished,
                   scopes, to_uint8)


def _run_otsu(images: Images, p: dict) -> np.ndarray:
    return otsu_threshold(images["image"], p["classes"])


def _with_lower(highest: int, lower_thresholds: list[np.ndarray]) -> list[int]:
    """The best lower thresholds that go with the highest one."""
    thresholds = [int(highest)]
    for last_threshold in reversed(lower_thresholds):
        thresholds.insert(0, int(last_threshold[thresholds[0]]))
    return thresholds


def _painted(gray: np.ndarray, thresholds: list[int], classes: int) -> np.ndarray:
    index = np.searchsorted(thresholds, gray, side="left")
    return to_uint8(index * 255 / (classes - 1))


def _numbers(thresholds: list[int]) -> str:
    return " and ".join(", ".join(map(str, thresholds)).rsplit(", ", 1))


def _view_dark_split(top: dict, search: dict, step: dict) -> View:
    """Levels already split in their shades, brighter ones tinted blue."""
    gray, classes, lower = top["gray"], top["classes"], search["lower_thresholds"]
    parts = len(lower) + 2
    histogram = "Brightness histogram"
    if "end" not in step:
        return View(gray, f"Next: the best {parts} classes for the dark levels",
                    panels=(Plot(histogram, top["hist"]),))
    end = step["end"]
    if step["new_score"][end] == 0:  # this level is not worked out yet
        end = max(end - 1, 0)
    thresholds = _with_lower(step["last_threshold"][end], lower)
    split = np.repeat(_painted(gray, thresholds, classes)[..., None], 3, axis=2)
    untouched = to_uint8(gray[..., None] * np.array([0.35, 0.55, 1.0]))
    picture = np.where((gray <= end)[..., None], split, untouched)
    return View(picture, f"Best {parts} classes for levels 0 to {end}, brighter ones (blue) come later",
                panels=(Plot(histogram, top["hist"], (*thresholds, end)),))


def _view_otsu(images: Images, snap: Snapshot) -> View:
    active = scopes(snap)
    top = active["otsu_threshold"]
    if "gray" not in top:
        return View(images["image"], "Nothing computed yet: still the input")
    gray, classes = top["gray"], top["classes"]
    if "hist" not in top:
        return View(gray, "Brightness of the image")

    def histogram(marker=None) -> Plot:
        return Plot("Brightness histogram", top["hist"], marker)

    if "thresholds" in top:
        thresholds = top["thresholds"]
        panels = (histogram(tuple(thresholds)),)
        if finished(snap):
            return View(snap.value, "Finished: the final output", panels=panels)
        return View(_painted(gray, thresholds, classes),
                    f"One shade per class, split at {_numbers(thresholds)}", panels=panels)

    search = active.get("_find_thresholds", {})
    if "_add_class" in active:
        return _view_dark_split(top, search, active["_add_class"])

    sweep = active.get("_sweep", {})
    if "threshold" in sweep:
        thresholds = _with_lower(sweep["threshold"], search["lower_thresholds"])
        word = "threshold" if classes == 2 else "thresholds"
        return View(_painted(gray, thresholds, classes),
                    f"Trying {word} {_numbers(thresholds)}, best so far "
                    f"{_numbers(_with_lower(sweep['best'], search['lower_thresholds']))}",
                    panels=(histogram(tuple(thresholds)),
                            Plot("Between-class variance", np.maximum(sweep["variance"], 0), sweep["best"])))
    if "best" in search:
        thresholds = _with_lower(search["best"], search["lower_thresholds"])
        return View(_painted(gray, thresholds, classes), f"Highest variance: split at {_numbers(thresholds)}",
                    panels=(histogram(tuple(thresholds)),
                            Plot("Between-class variance", np.maximum(search["variance"], 0), search["best"])))
    return View(gray, "Pixels counted per brightness level, no threshold tried yet", panels=(histogram(),))


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top = seen["otsu_threshold"][0]
    return [
        Stage("Brightness only", "Only the brightness of each pixel counts, and the histogram shows how often each level occurs.",
              top["gray"], (Plot("Brightness histogram", top["hist"]),)),
        Stage("Split the levels", f"Split at {_numbers(top['thresholds'])}, where the classes differ the most. Each class gets one shade.",
              out, (Plot("Brightness histogram", top["hist"], tuple(top["thresholds"])),))]


ALGORITHM = Algorithm(
    id="otsu_threshold",
    short="otsu",
    title="Otsu Threshold",
    summary="Finds the brightness that best separates dark from bright",
    source=Path(inspect.getfile(otsu_threshold)),
    inputs=(ImageInput("image", "Input", ("demo_7", "demo_8", "demo_9")),),
    params=(
        Param("classes", "Classes", 2, 4, 1, 2,
              "2 gives black and white. 3 and 4 add shades of gray between them.", short="cls"),
    ),
    run=_run_otsu,
    view=_view_otsu,
    stages=Stages({"otsu_threshold": ("gray", "hist", "thresholds")}, _stages),
)
