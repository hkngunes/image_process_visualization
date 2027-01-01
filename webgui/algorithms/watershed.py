"""Watershed in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from watershed import watershed
from watershed.watershed import DRY, TOP, _paint, _region_colours

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, scopes, to_uint8)


def _run_watershed(images: Images, p: dict) -> np.ndarray:
    return watershed(images["image"], p["threshold"], p["smoothing"])


def _view_blur(blur: dict) -> View:
    """The weighted sum so far, brightened to the level of a complete one."""
    gray = blur["gray"]
    if "kernel" not in blur:
        return View(to_uint8(gray), "Brightness of the image, about to be smoothed")
    kernel = blur["kernel"]
    name, direction = ("smooth", "vertically") if "smooth" in blur else ("across", "horizontally")
    total = blur.get(name)
    k = blur.get("k", 0)
    if total is None or not total.any():
        picture = gray if name == "across" else blur["across"]
        caption, k = f"About to smooth {direction}", 0
    else:
        picture = total * (gray.mean() / total.mean())
        caption = f"Smoothing {direction}: shifted copy {k + 1} of {kernel.size}"
    return View(to_uint8(picture), caption, panels=(Plot("Weight of each shifted copy", kernel, k),))


def _landscape(height: np.ndarray) -> np.ndarray:
    return np.repeat(to_uint8(height * (255 / TOP))[..., None], 3, axis=2)


def _flooded(image: np.ndarray, height: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Regions as in the output where there is water, the landscape elsewhere."""
    border = np.zeros(labels.shape, bool)
    for here, there, edge in ((labels[:, :-1], labels[:, 1:], border[:, :-1]),
                              (labels[:-1], labels[1:], border[:-1])):
        edge |= (here != there) & (here != DRY) & (there != DRY)
    return np.where((labels != DRY)[..., None], _paint(image, labels, border), _landscape(height))


def _cut(height: np.ndarray, labels: np.ndarray, level: int, row: int) -> Picture:
    """Side view of one image row: ground in gray, water in the region colours."""
    altitude = np.arange(TOP, -1, -1)[:, None]
    picture = np.full((TOP + 1, height.shape[1], 3), 20, np.uint8)
    water = (altitude <= level) & (labels[row] != DRY)
    picture[water] = np.broadcast_to(_region_colours(int(labels.max()))[labels[row]], picture.shape)[water]
    picture[altitude <= height[row]] = 150
    return Picture("Side view of the outlined row", picture)


def _view_landscape(image: np.ndarray, top: dict, active: dict) -> View:
    """From the finished landscape up to the finished flood."""
    height = top["height"]
    level = low = top.get("low", 0)
    labels = np.zeros(height.shape, np.int32)
    picture = _landscape(height)
    numbering, flood = active.get("_number_markers"), active.get("_flood")

    if "markers" in top:
        labels = top["markers"]
        caption = f"{labels.max()} markers, the water starts to rise"
        if "labels" in top:
            labels, level = top["labels"], TOP
            caption = f"All under water: {labels.max()} regions, borders where they meet"
        elif flood is not None and "labels" in flood:
            labels, level = flood["labels"][1:-1, 1:-1], flood.get("level", low)
            if "level" in flood:
                caption = f"Water at height {level} of {TOP}: {np.mean(labels != DRY):.1%} of the image flooded"
        picture = _flooded(image, height, labels)
    elif "is_marker" in top:
        is_marker = top["is_marker"]
        caption = f"Flat ground, up to height {low}, becomes the markers"
        group = np.zeros(height.shape, np.int64)
        if numbering is not None and "root" in numbering:
            group = numbering["root"].reshape(height.shape)
            count = np.unique(group[is_marker]).size
            caption = f"Joining marker pixels that touch: {count} groups left"
        rgb = image if image.ndim == 3 else image[..., None]
        tinted = 0.5 * rgb + 0.5 * _region_colours(height.size)[group + 1]
        picture = np.where(is_marker[..., None], to_uint8(tinted), picture)
    else:
        caption = "Edge strength as a landscape: edges are bright ridges"

    # The row that crosses the most ridges shows the valleys best.
    row = int(np.argmax(np.count_nonzero(np.diff(height > TOP / 2, axis=1), axis=1)))
    slopes = np.bincount(height.ravel(), minlength=TOP + 1)
    slopes[:low + 1] = 0  # the markers would dwarf everything else
    return View(picture, caption, (0, row, height.shape[1], 1), (
        _cut(height, labels, level, row),
        Plot("Unmarked pixels per height", slopes, level)))


def _view_watershed(images: Images, snap: Snapshot) -> View:
    image = images["image"]
    active = scopes(snap)
    top = active["watershed"]
    if finished(snap):
        panels = _view_landscape(image, top, active).panels
        return View(snap.value, "Finished: the final output", panels=panels)
    if "height" in top:
        return _view_landscape(image, top, active)
    if "_blur" in active:
        return _view_blur(active["_blur"])
    if "smooth" in top:
        return View(to_uint8(top["smooth"]), "Smoothed: only strong edges will become ridges")
    if "gray" in top:
        return View(to_uint8(top["gray"]), "Brightness of the image")
    return View(image, "Nothing changed yet: still the input")


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top, image = seen["watershed"][0], images["image"]
    height, labels = top["height"], top["labels"]
    return [
        Stage("Smooth the image", "Texture is blurred away, so that it does not split regions.", to_uint8(top["smooth"])),
        Stage("Build a landscape", "Edge strength becomes height: edges are bright ridges, flat areas are dark valleys.",
              _landscape(height)),
        Stage("Mark the valleys", "Flat ground that is connected becomes one marker, each with its own colour.",
              _flooded(image, height, top["markers"])),
        Stage("Flood the landscape", "Water rises from the markers until the regions meet.",
              _paint(image, labels, np.zeros(labels.shape, bool))),
        Stage("Draw the borders", "Where two regions meet there is a white border.", out)]


ALGORITHM = Algorithm(
    id="watershed",
    short="watershed",
    title="Watershed",
    summary="Regions spread like water from markers and meet at borders",
    source=Path(inspect.getfile(watershed)),
    inputs=(ImageInput("image", "Input", ("demo_7", "demo_14", "demo_11")),),
    params=(
        Param("threshold", "Marker threshold", 0, 60, 1, 20,
              "Edge strength in % that still counts as flat. Higher joins markers: usually fewer regions.",
              short="th"),
        Param("smoothing", "Smoothing", 0.0, 8.0, 0.5, 3.0,
              "Blurs texture away first, so it does not split regions. 0 turns it off.", short="gss"),
    ),
    run=_run_watershed,
    view=_view_watershed,
    stages=Stages({"watershed": ("smooth", "height", "is_marker", "markers", "labels")}, _stages),
)
