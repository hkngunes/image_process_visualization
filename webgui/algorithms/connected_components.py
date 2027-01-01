"""Connected components in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from connected_components import label_components
from connected_components.connected_components import _distinct_colours

from ..tracker import Snapshot
from .base import (Algorithm, Choice, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, scopes, to_uint8)

CLOSE_UP = (40, 24)  # width and height in pixels
MAX_BARS = 512
DROPPED = 70         # gray level of regions that are too small


def _run_components(images: Images, p: dict) -> np.ndarray:
    return label_components(images["image"], int(p["connectivity"]), p["threshold"], p["min_area"])


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _paint(labels: np.ndarray, count: int) -> np.ndarray:
    """Labels in provisional colours, on black."""
    colours = _distinct_colours(count + 1)
    colours[0] = 0
    return colours[labels]


def _thinned(title: str, values: np.ndarray, marker: int | None = None) -> Plot:
    """A plot with a limited number of bars."""
    stride = max(1, -(-values.size // MAX_BARS))
    return Plot(title, values[::stride], None if marker is None else marker // stride)


def _close_up(picture: np.ndarray, runs: np.ndarray, row: int) -> Picture:
    """The pixels around the start of the widest run in this row."""
    h, w = runs.shape
    width, height = min(CLOSE_UP[0], w), min(CLOSE_UP[1], h)
    numbers = runs[row]
    column = 0
    if numbers.any():
        column = int(np.argmax(numbers == np.argmax(np.bincount(numbers)[1:]) + 1))
    x = min(max(column - width // 2, 0), w - width)
    y = min(max(row - height // 2, 0), h - height)
    return Picture("Close-up of the current row", picture[y:y + height, x:x + width],
                   (0, row - y, width, 1))


def _view_rows(scope: dict, mask: np.ndarray, histogram: Plot) -> View:
    """First pass: finished rows in colour, the rest still white."""
    if "row" not in scope:
        return View(mask, "First pass: labelling the runs of each row, from the top", None, (histogram,))
    row, count = scope["row"], int(scope["label_count"])
    labels = scope["labels"][1:, 1:-1]
    picture = np.where(labels[..., None] > 0, _paint(labels, int(labels.max())), mask[..., None])
    h, w = mask.shape
    return View(picture, f"First pass: row {row + 1} of {h}, {_count(count, 'label')} so far",
                (0, row, w, 1), (histogram, _close_up(picture, scope["runs"], row)))


def _view_colouring(scope: dict, regions: np.ndarray, panels: tuple, min_area: int) -> View:
    """Second pass: white regions wait for their colour, gray ones are dropped."""
    sizes = scope["sizes"]
    waiting = np.where(sizes >= min_area, 255, DROPPED)
    waiting[0] = 0
    shades = np.repeat(waiting[:, None], 3, axis=1).astype(np.uint8)
    small = int(np.count_nonzero((sizes > 0) & (sizes < min_area)))
    kept_count = int(np.count_nonzero(sizes >= min_area))
    if "per_round" not in scope:
        return View(shades[regions], f"{_count(kept_count, 'region')} to colour. "
                                     f"Gray: {small} below the minimum area", None, panels)

    kept, palette = scope["kept"], scope.get("palette")
    done, tile, marker = 0, None, None
    if palette is not None:
        coloured = palette.any(axis=1)
        done = int(np.count_nonzero(coloured))
        shades[coloured] = palette[coloured]
    if "coloured" in scope:
        marker = scope["coloured"]
        if scope["per_round"] == 1:  # outline the region being coloured
            ys, xs = np.nonzero(regions == kept[marker])
            tile = (xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1)
    if kept.size:
        panels += (_thinned("Region sizes, largest first", sizes[kept], marker),)
    return View(shades[regions], f"{done} of {_count(kept_count, 'region')} coloured, the largest first",
                tile, panels)


def _view_components(images: Images, snap: Snapshot) -> View:
    if finished(snap):
        return View(snap.value, "Finished: one colour per region")

    active = scopes(snap)
    top = active["label_components"]
    if "brightness" not in top:
        return View(images["image"], "Nothing computed yet: still the input")
    brightness = top["brightness"]
    histogram = Plot("Brightness and threshold", np.bincount(brightness.ravel(), minlength=256),
                     top["threshold"])
    if "foreground" not in top:
        return View(brightness, "Brightness of the image, not split yet", None, (histogram,))

    mask = to_uint8(top["foreground"] * 255)
    if "_label_rows" in active:
        return _view_rows(active["_label_rows"], mask, histogram)
    if "labels" not in top:
        return View(mask, f"White: foreground, brightness {top['threshold']} or more", None, (histogram,))

    labels, label_count = top["labels"][1:, 1:-1], top["label_count"]
    merging = active.get("_merge_labels", {})
    root = top.get("root", merging.get("root"))
    if root is None:
        links = active.get("_find_links", top).get("links")
        found = "" if links is None else f": {_count(links.shape[1], 'touching pixel pair')} found"
        return View(_paint(labels, label_count), f"Looking for different labels that touch{found}",
                    None, (histogram,))

    panels = (histogram, _thinned("Root of each label", root))
    regions = top.get("regions")
    if regions is None:
        left = int(np.count_nonzero(root == np.arange(root.size))) - 1  # without the background
        state = "Labels merged" if "root" in top else "Merging labels that touch"
        return View(_paint(root[labels], label_count),
                    f"{state}: {left} of {label_count} left", None, panels)
    if "_colour_regions" in active:
        scope = active["_colour_regions"]
        return _view_colouring(scope, regions, panels, top["min_area"])
    if "sizes" not in top:
        return View(_paint(regions, label_count), "Second pass: every label replaced by its root",
                    None, panels)
    return View(_paint(regions, label_count), "Counting the pixels of each region", None, panels)


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top = seen["label_components"][0]
    histogram = Plot("Brightness and threshold", np.bincount(top["brightness"].ravel(), minlength=256), p["threshold"])
    return [
        Stage("Split by brightness", "Pixels at least as bright as the threshold turn white, the others black.",
              to_uint8(top["foreground"] * 255), (histogram,)),
        Stage("Number row by row", "From top to bottom, pixels get the number of the piece above them. One shape can still have several.",
              _paint(top["labels"][1:, 1:-1], top["label_count"])),
        Stage("Join what touches", "Numbers that touch become one, so each connected shape has one colour.",
              _paint(top["regions"], top["label_count"])),
        Stage("Drop small regions", "Regions below the minimum area turn black, the others get clear colours.", out)]


ALGORITHM = Algorithm(
    id="connected_components",
    short="components",
    title="Connected Components",
    summary="Finds separate bright regions and gives each its own colour",
    source=Path(inspect.getfile(label_components)),
    inputs=(ImageInput("image", "Input", ("demo_7", "demo_11", "demo_17")),),
    params=(
        Param("threshold", "Threshold", 0, 255, 1, 128,
              "Pixels at least this bright belong to a region.", short="th"),
        Choice("connectivity", "Neighbours", (("8", "8"), ("4", "4")), "8",
               "8 joins sides and corners. 4 joins sides only, so thin diagonals break up.", short="conn"),
        Param("min_area", "Minimum area", 1, 2000, 1, 50,
              "Regions with fewer pixels than this are dropped.", short="area"),
    ),
    run=_run_components,
    view=_view_components,
    stages=Stages({"label_components": ("brightness", "foreground", "labels", "label_count", "regions")}, _stages),
)
