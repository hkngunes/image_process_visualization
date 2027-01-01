"""Median filter in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from median_filter import median_filter

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, scopes)


def _run_median(images: Images, p: dict) -> np.ndarray:
    return median_filter(images["image"], p["size"])


def _pick_example(values: np.ndarray, middle: int) -> int:
    """The pixel of the row that changes most, near the centre if several do."""
    width = len(values)
    change = np.abs(values[:, middle] - np.sort(values, axis=1)[:, middle])
    candidates = np.flatnonzero(change >= 0.8 * change.max())
    return int(candidates[np.argmin(np.abs(candidates - width // 2))])


def _view_median(images: Images, snap: Snapshot) -> View:
    if finished(snap):
        return View(snap.value, "Finished: the final output")

    image = images["image"]
    active = scopes(snap)
    top = active["median_filter"]
    if "out" not in top:
        caption = "Border pixels repeated around the image" if "padded" in top else "Nothing changed yet: still the input"
        return View(image, caption)
    picture = top["out"].reshape(image.shape)
    if "y" not in top:
        return View(picture, "Ready to start with the first row")

    y, size, columns = top["y"], top["size"], top["columns"]
    height, width = image.shape[:2]
    middle = size * size // 2
    row = active.get("_median_row")
    in_order = snap.completed["_median_row"] > y or (row is not None and "ordered" in row)
    if row is None:
        caption = f"{snap.completed['_median_row']} of {height} rows filtered"
    elif "ordered" in row:
        caption = f"Row {y + 1} of {height}: the middle value becomes the new pixel"
    elif "windows" in row:
        caption = f"Row {y + 1} of {height}: sorting the {size * size} values of each window"
    else:
        caption = f"Row {y + 1} of {height}: collecting the window of each pixel"

    # One example pixel of this row. Colour images show their green channel.
    colour = image.ndim == 3
    band = top["padded"][y:y + size, :, 1 if colour else 0]
    values = band[:, columns].transpose(1, 0, 2).reshape(width, -1)
    x = _pick_example(values, middle)
    window = values[x]
    note = " (green)" if colour else ""
    radius = size // 2
    left, right = max(x - radius, 0), min(x + radius + 1, width)
    upper, lower = max(y - radius, 0), min(y + radius + 1, height)
    return View(picture, caption, (left, upper, right - left, lower - upper), (
        Picture("Outlined window" + note, window.reshape(size, size).astype(np.uint8),
                (radius, radius, 1, 1)),
        Plot("Its values" + note, np.sort(window) if in_order else window,
             middle if in_order else None),
    ))


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    return [Stage("Take the middle value", "Each pixel becomes the middle value of its sorted neighbourhood, so single specks vanish.", out)]


ALGORITHM = Algorithm(
    id="median_filter",
    short="median",
    title="Median Filter",
    summary="Removes specks by taking the middle value around each pixel",
    source=Path(inspect.getfile(median_filter)),
    inputs=(ImageInput("image", "Input", ("demo_12", "demo_11", "demo_10")),),
    params=(
        Param("size", "Window size", 1, 11, 2, 5,
              "Larger windows remove more noise and more detail. 1 changes nothing.", short="ws"),
    ),
    run=_run_median,
    view=_view_median,
    stages=Stages({}, _stages),
)
