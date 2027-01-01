"""Bilateral filter in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from bilateral_filter import bilateral_filter

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Picture, Stage, Stages, View, finished,
                   scopes, to_uint8)

BLOCK = 8  # pixels, for finding an edge despite noise


def _run_bilateral(images: Images, p: dict) -> np.ndarray:
    return bilateral_filter(images["image"], p["spatial_sigma"], p["colour_sigma"])


def _example_pixel(channels: np.ndarray) -> tuple[int, int]:
    """Row and column of a pixel just left of the strongest vertical edge."""
    brightness = channels.mean(axis=0)
    h, w = brightness.shape
    rows, cols = h // BLOCK, w // BLOCK
    # Leave out the outer blocks, so that the window fits into the image.
    if rows < 5 or cols < 6:
        return h // 2, w // 2
    blocks = brightness[:rows * BLOCK, :cols * BLOCK].reshape(rows, BLOCK, cols, BLOCK).mean(axis=(1, 3))
    step = np.abs(blocks[2:-2, 3:-2] - blocks[2:-2, 2:-3])
    i, j = np.unravel_index(np.argmax(step), step.shape)
    top, left = (i + 2) * BLOCK, (j + 2) * BLOCK
    profile = brightness[top:top + BLOCK, left:left + 2 * BLOCK].mean(axis=0)
    edge = int(np.argmax(np.abs(profile[2:] - profile[:-2])))
    return top + BLOCK // 2, left + max(edge - 1, 0)


def _direction(dy: int, dx: int) -> str:
    parts = []
    if dy:
        parts.append(f"{abs(dy)} {'down' if dy > 0 else 'up'}")
    if dx:
        parts.append(f"{abs(dx)} {'right' if dx > 0 else 'left'}")
    return ", ".join(parts) or "the pixel itself"


def _window_panels(scope: dict, y: int, x: int, seen: int) -> tuple[Picture, Picture]:
    """The window around the example pixel, and the weights set so far."""
    radius, padded = scope["radius"], scope["padded"]
    side = 2 * radius + 1
    window = padded[:, y:y + side, x:x + side]
    offsets = scope["offsets"][:seen]
    rows, cols = offsets[:, 0] + radius, offsets[:, 1] + radius
    difference2 = np.mean((window[:, rows, cols] - window[:, radius, radius][:, None])**2, axis=0)
    distance2 = np.sum(offsets**2, axis=1)
    weights = np.zeros((side, side))
    weights[rows, cols] = np.exp(-distance2 / (2 * scope["spatial_sigma"]**2)
                                 - difference2 / (2 * scope["colour_sigma"]**2))
    current = (cols[-1], rows[-1], 1, 1) if seen else None
    colours = np.moveaxis(window, 0, 2)
    return (Picture("Window around one pixel", to_uint8(colours if len(window) == 3 else colours[..., 0]), current),
            Picture("Weights in that window", to_uint8(weights * 255), current))


def _view_bilateral(images: Images, snap: Snapshot) -> View:
    if finished(snap):
        return View(snap.value, "Finished: smoothed, with the edges kept")

    image = images["image"]
    active = scopes(snap)
    top = active["bilateral_filter"]
    scope = active.get("_weighted_average")
    if scope is None:
        if "average" in top:
            average = to_uint8(np.moveaxis(top["average"], 0, 2)).reshape(image.shape)
            return View(average, "All neighbours averaged, rounding to whole levels")
        if "channels" in top:
            return View(image, "Listing the neighbours to visit, the nearest first")
        return View(image, "Nothing computed yet: still the input")
    if "average" not in scope:
        return View(image, "Repeating the border pixels around the image")

    picture = to_uint8(np.moveaxis(scope["average"], 0, 2)).reshape(image.shape)
    offsets, radius = scope["offsets"], scope["radius"]
    seen = 0
    caption = f"Ready to visit {len(offsets)} neighbours of every pixel"
    if "dx" in scope:
        dy, dx = int(scope["dy"]), int(scope["dx"])
        seen = int(np.flatnonzero((offsets == (dy, dx)).all(axis=1))[0]) + 1
        caption = f"Averaging neighbour {seen} of {len(offsets)}: {_direction(dy, dx)}"

    y, x = _example_pixel(scope["channels"])
    panels: tuple = _window_panels(scope, y, x, seen)
    if "colour_weight" in scope:
        panels += (Picture("Colour weight, dark at edges", to_uint8(scope["colour_weight"] * 255)),)
    h, w = image.shape[:2]
    x0, y0 = max(x - radius, 0), max(y - radius, 0)
    tile = (x0, y0, min(x + radius + 1, w) - x0, min(y + radius + 1, h) - y0)
    return View(picture, caption, tile, panels)


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    return [Stage("Average similar neighbours", "Each pixel is averaged with near neighbours of a similar colour, so edges stay sharp.", out)]


ALGORITHM = Algorithm(
    id="bilateral_filter",
    short="bilateral",
    title="Bilateral Filter",
    summary="Smooths noise but keeps edges sharp",
    source=Path(inspect.getfile(bilateral_filter)),
    inputs=(ImageInput("image", "Input", ("demo_10", "demo_8", "demo_7")),),
    params=(
        Param("spatial_sigma", "Spatial sigma", 0.5, 5.0, 0.5, 3.0,
              "Reach in pixels. Higher smooths more and takes longer.", short="ss"),
        Param("colour_sigma", "Colour sigma", 1, 150, 1, 40,
              "How different a neighbour may be and still count. High values blur edges too.", short="cs"),
    ),
    run=_run_bilateral,
    view=_view_bilateral,
    stages=Stages({}, _stages),
)
