"""Canny edges in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from canny import canny
from canny.canny import _track

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, scopes, to_uint8)

WHITE, GREEN, ORANGE = (255, 255, 255), (60, 230, 90), (255, 140, 0)
# One colour per gradient direction, in the order of STEPS in canny.py.
DIRECTION_COLOURS = np.array([(255, 90, 90), (255, 220, 70), (80, 220, 120), (90, 150, 255)])
CLOSE_UP = 64  # side of the enlarged area, in pixels


def _run_canny(images: Images, p: dict) -> np.ndarray:
    return canny(images["image"], p["sigma"], p["low"], p["high"])


def _gain(strength: np.ndarray) -> float:
    """Brightens edge strengths so that all but the faintest can be seen."""
    return 255 / max(np.percentile(strength, 98), 1.0)


def _signed(change: np.ndarray) -> np.ndarray:
    """No change is mid gray, brighter and darker show the sign."""
    return to_uint8(128 + change * 127 / max(np.percentile(np.abs(change), 99), 1.0))


def _blur_so_far(partial: np.ndarray, before: np.ndarray) -> np.ndarray:
    """The sum so far, with the previous stage standing in for the missing weights."""
    used = min(partial.sum() / max(before.sum(), 1.0), 1.0)
    return to_uint8(partial + (1 - used) * before)


def _direction_panel(scope: dict) -> Picture:
    angle = np.degrees(np.arctan2(scope["grad_y"], scope["grad_x"]))
    nearest = np.round(angle / 45).astype(int) % 4
    shade = np.clip(scope["strength"] * _gain(scope["strength"]) / 255, 0, 1)
    return Picture("Gradient direction as colour", to_uint8(DIRECTION_COLOURS[nearest] * shade[..., None]))


def _strength_panel(top: dict) -> Plot:
    low, high = min(top["low"], top["high"]), top["high"]
    thin = top["thin"]
    size = int(max(thin.max(), high)) + 2
    counts = np.bincount(thin[thin > 0].astype(int), minlength=size)
    return Plot("Edge strengths, low and high", counts, (low, high))


def _busiest_area(joining: np.ndarray) -> tuple[int, int, int, int]:
    """The square where tracking will add the most pixels."""
    h, w = joining.shape
    tall, wide = min(CLOSE_UP, h), min(CLOSE_UP, w)
    total = np.pad(np.cumsum(np.cumsum(joining, axis=0), axis=1), ((1, 0), (1, 0)))
    count = total[tall:, wide:] - total[:-tall, wide:] - total[tall:, :-wide] + total[:-tall, :-wide]
    y, x = np.unravel_index(np.argmax(count), count.shape)
    return int(x), int(y), wide, tall


def _view_tracking(top: dict, track: dict) -> View:
    """Strong edges white, weak pixels that joined green, the others orange."""
    strong, weak = top["strong"], top["weak"]
    edges = strong
    if "edges" in track:
        edges = track["edges"]
        if edges.shape != strong.shape:  # inside _track it has a border
            edges = edges[1:-1, 1:-1]
    joined, waiting = edges & ~strong, weak & ~edges

    picture = np.zeros((*strong.shape, 3), np.uint8)
    picture[strong], picture[joined], picture[waiting] = WHITE, GREEN, ORANGE
    if track is top and "edges" in top:
        caption = f"Tracking done: {waiting.sum()} weak pixels (orange) not reached, dropped"
    elif joined.any():
        caption = f"Edges grow: {joined.sum()} weak pixels joined (green), {waiting.sum()} left (orange)"
    else:
        caption = f"{strong.sum()} strong pixels (white), {weak.sum()} weak ones (orange)"

    x, y, w, h = tile = _busiest_area(_track(strong, weak) & ~strong)
    close_up = Picture("Close-up of the outlined area", picture[y:y + h, x:x + w])
    return View(picture, caption, tile, (close_up, _strength_panel(top)))


def _view_canny(images: Images, snap: Snapshot) -> View:
    if finished(snap):
        return View(snap.value, "Finished: the final output")

    active = scopes(snap)
    top = active["canny"]
    if "gray" not in top:
        return View(images["image"], "Nothing computed yet: still the input")

    if "strong" in top:
        return _view_tracking(top, active.get("_track", top))

    if "thin" in top:
        picture = to_uint8(top["thin"] * _gain(top["strength"]))
        return View(picture, "Thinned: only the peak across each edge is left",
                    panels=(_direction_panel(top), _strength_panel(top)))

    if "strength" in top:
        thinning = active.get("_thin", {})
        picture = to_uint8(thinning.get("thin", top["strength"]) * _gain(top["strength"]))
        caption = "Edge strength: brighter means a faster change"
        if "direction" in thinning:
            caption = f"Thinning the edges: direction {thinning['direction'] + 1} of 4"
        return View(picture, caption, panels=(_direction_panel(top),))

    if "blurred" in top:
        gradient = active.get("_gradient", {})
        if "strength" in gradient:
            return View(to_uint8(gradient["strength"] * _gain(gradient["strength"])),
                        "Edge strength: brighter means a faster change", panels=(_direction_panel(gradient),))
        if "grad_y" in gradient:
            return View(_signed(gradient["grad_y"]), "Brightness change from top to bottom, gray is none")
        if "grad_x" in gradient:
            return View(_signed(gradient["grad_x"]), "Brightness change from left to right, gray is none")
        return View(to_uint8(top["blurred"]), "Blurred: noise and fine texture are softened")

    gray = to_uint8(top["gray"])
    if "kernel" not in top:
        return View(gray, "Brightness of the image, not blurred yet")
    blur = active.get("_blur", {})
    picture, caption = gray, "Brightness of the image, not blurred yet"
    for name, before, way in (("sideways", "gray", "sideways"), ("blurred", "sideways", "up and down")):
        if name in blur:
            picture = _blur_so_far(blur[name], blur[before])
            caption = f"Blurring {way}: mixing {len(top['kernel'])} shifted copies"
    marker = blur.get("i") if "sideways" in blur else None
    return View(picture, caption, panels=(Plot("Blur weights", top["kernel"], marker),))


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top = seen["canny"][0]
    strong, weak = top["strong"], top["weak"]
    gain, counts = _gain(top["strength"]), (_strength_panel(top),)
    candidates = np.zeros((*strong.shape, 3), np.uint8)
    candidates[strong], candidates[weak] = WHITE, ORANGE
    return [
        Stage("Gaussian blur", "Noise and fine texture are softened, so that they do not become edges.", to_uint8(top["blurred"])),
        Stage("Edge strength", "The faster the brightness changes, the brighter the pixel. The edges are still wide.",
              to_uint8(top["strength"] * gain)),
        Stage("Non-maximum suppression", "Only the strongest pixel across each edge stays, so edges become one pixel thin.",
              to_uint8(top["thin"] * gain)),
        Stage("High threshold", "Pixels above the high threshold are certainly edges.", to_uint8(strong * 255), counts),
        Stage("Low threshold", "Pixels between the two thresholds (orange) are candidates, not edges yet.", candidates, counts),
        Stage("Edge tracking", "Candidates that touch a certain edge join it. The others are dropped.", out)]


ALGORITHM = Algorithm(
    id="canny",
    short="canny",
    title="Canny Edges",
    summary="Thin, clean outlines, with faint stretches kept if connected",
    source=Path(inspect.getfile(canny)),
    inputs=(ImageInput("image", "Input", ("demo_5", "demo_8", "demo_7")),),
    params=(
        Param("sigma", "Blur", 0.0, 5.0, 0.1, 1.4,
              "Higher ignores noise and fine texture. 0 turns the blur off.", short="gss"),
        Param("low", "Low threshold", 0.0, 100.0, 0.5, 8.0,
              "Strength needed to continue an edge. Counts as at most the high threshold.", short="lt"),
        Param("high", "High threshold", 0.0, 100.0, 0.5, 40.0,
              "Strength needed to start an edge. Higher keeps only the clearest.", short="ht"),
    ),
    run=_run_canny,
    view=_view_canny,
    stages=Stages({"canny": ("blurred", "strength", "thin", "strong", "weak", "low", "high")}, _stages),
)
