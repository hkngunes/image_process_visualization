"""Harris corner detection in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from harris_corners import harris_corners

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, scopes, to_uint8)

CORNER = (255, 205, 50)
EDGE = (60, 130, 255)
# What the three window sums add up, in the order they are computed.
PRODUCTS = ("left-right change squared", "up-down change squared", "both changes multiplied")


def _run_harris(images: Images, p: dict) -> np.ndarray:
    return harris_corners(images["image"], p["k"], p["threshold"], p["sigma"])


def _signed(a: np.ndarray, scale: float) -> np.ndarray:
    """Zero as mid gray, positive brighter, negative darker."""
    return to_uint8(128 + 127 * a / max(scale, 1e-9))


def _score_picture(score: np.ndarray) -> np.ndarray:
    """Corners yellow, edges blue, flat areas black."""
    picture = np.zeros(score.shape + (3,))
    # The roots keep weak edges and, above all, weak corners visible.
    for part, colour, root in ((score, CORNER, 0.25), (-score, EDGE, 0.5)):
        part = np.maximum(part, 0)
        strength = (part / max(1.0, part.max())) ** root
        picture += strength[..., None] * np.array(colour)
    return to_uint8(picture)


def _around(y: int, x: int, shape: tuple[int, ...], reach: int = 10) -> tuple[int, int, int, int]:
    left, top = max(0, x - reach), max(0, y - reach)
    return (left, top, min(shape[1], x + reach + 1) - left, min(shape[0], y + reach + 1) - top)


def _view_gradients(image: np.ndarray, top: dict, active: dict) -> View:
    if "change_x" in top:
        change = top["change_x"]
        return View(_signed(change, np.abs(change).max()),
                    "Change from left to right: bright is rising, dark is falling")
    if "_gradients" in active:
        return View(to_uint8(active["_gradients"]["gray"]), "Brightness, about to measure how it changes")
    return View(image, "Nothing computed yet: still the input")


def _view_window(top: dict, window: dict | None, snap: Snapshot) -> View:
    """The products, being added up over the window."""
    weights = top["weights"]
    done = snap.completed["_window_sum"]
    if window is None:
        name = ("sum_xx", "sum_yy", "sum_xy")[max(0, done - 1)]
        if name not in top:
            change = top["change_y"]
            return View(_signed(change, np.abs(change).max()),
                        "Change from top to bottom: bright is rising, dark is falling",
                        None, (Plot("Window weights", weights),))
        current, scale = top[name], np.abs(top[name]).max()
        caption, marker, index = f"Window sum {done} of 3 done: {PRODUCTS[done - 1]}", None, done - 1
    else:
        index, marker = done, None
        scale = np.abs(window["product"]).max()
        current = window["product"]
        caption = f"Product {index + 1} of 3: {PRODUCTS[index]}"
        prefix = f"Product {index + 1} of 3"
        if "total" in window and window["total"].any():
            current, marker = window["total"], window["i"]
            caption = f"{prefix}: window sum sideways, offset {marker + 1} of {len(weights)}"
        elif "total" in window:
            current, caption = window["vertical"], f"{prefix}: summed up and down, sideways comes next"
        elif "vertical" in window and window["vertical"].any():
            current, marker = window["vertical"], window["i"]
            caption = f"{prefix}: window sum up and down, offset {marker + 1} of {len(weights)}"
    if index == 2:  # can be negative
        picture = _signed(np.sign(current) * np.sqrt(np.abs(current)), np.sqrt(scale))
    else:
        picture = to_uint8(255 * np.sqrt(np.maximum(current, 0) / max(scale, 1e-9)))
    return View(picture, caption, None, (Plot("Window weights", weights, marker),))


def _view_picking(score: np.ndarray, pick: dict | None) -> View:
    """The score map, with the corners picked so far."""
    picture = _score_picture(score)
    if pick is None or "corners" not in pick:
        return View(picture, "Score: corners yellow, edges blue, flat areas black")
    corners = pick["corners"]
    for y, x in corners:
        picture[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = 255
    tile = _around(pick["y"], pick["x"], score.shape) if "y" in pick else None
    return View(picture, f"Picking the highest scores: {len(corners)} so far", tile)


def _view_harris(images: Images, snap: Snapshot) -> View:
    if finished(snap):
        return View(snap.value, "Finished: the final output")
    active = scopes(snap)
    top = active["harris_corners"]
    if "weights" not in top:
        return _view_gradients(images["image"], top, active)
    if "score" not in top:
        return _view_window(top, active.get("_window_sum"), snap)
    if "out" not in top:
        return _view_picking(top["score"], active.get("_pick_corners"))

    score, corners = top["score"], top["corners"]
    drawn, tile, marker = snap.completed["_draw_marker"], None, None
    if "_draw_marker" in active:
        tile, marker = _around(top["y"], top["x"], score.shape), drawn
    panels = (Picture("Score: yellow corner, blue edge", _score_picture(score), tile),)
    if corners:
        ys, xs = np.array(corners).T
        panels += (Plot("Corner scores, best first", score[ys, xs], marker),)
    return View(top["out"], f"{drawn} of {len(corners)} corners marked, strongest first", tile, panels)


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top = seen["harris_corners"][0]
    change = np.hypot(top["change_x"], top["change_y"])
    scores = _score_picture(top["score"])
    picked = scores.copy()
    for y, x in top["corners"]:
        picked[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = 255
    return [
        Stage("Measure the change", "Bright where the brightness changes, in any direction.",
              to_uint8(255 * change / max(np.percentile(change, 99), 1.0))),
        Stage("Score the corners", "Change in two directions is a corner (yellow), change in one is an edge (blue).", scores),
        Stage("Pick the highest", "Only the highest score of each neighbourhood counts, if it is above the threshold (white).", picked),
        Stage("Mark the corners", "A circle around every corner that was picked.", out)]


ALGORITHM = Algorithm(
    id="harris_corners",
    short="harris",
    title="Harris Corners",
    summary="Finds points where the brightness changes in every direction",
    source=Path(inspect.getfile(harris_corners)),
    inputs=(ImageInput("image", "Input", ("demo_15", "demo_14", "demo_8")),),
    params=(
        Param("k", "Edge rejection (k)", 0.02, 0.2, 0.01, 0.05,
              "Higher drops corners that look more like edges.", short="k"),
        Param("threshold", "Threshold", 0.01, 0.5, 0.01, 0.03,
              "Lowest score that counts, as a share of the best one.", short="th"),
        Param("sigma", "Window sigma", 0.5, 5.0, 0.5, 1.5,
              "Larger windows ignore noise but merge corners that are close.", short="gss"),
    ),
    run=_run_harris,
    view=_view_harris,
    stages=Stages({"harris_corners": ("change_x", "change_y", "score", "corners")}, _stages),
)
