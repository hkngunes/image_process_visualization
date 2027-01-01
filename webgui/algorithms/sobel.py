"""Sobel edges in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from sobel import sobel
from sobel.sobel import DISPLAY_GAIN, KERNEL_X, KERNEL_Y, _direction_colours

from ..tracker import Snapshot
from .base import (Algorithm, Choice, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, scopes, to_uint8)

NEIGHBOURS = (("upper left", "upper", "upper right"),
              ("left", "pixel itself", "right"),
              ("lower left", "lower", "lower right"))


def _run_sobel(images: Images, p: dict) -> np.ndarray:
    return sobel(images["image"], p["threshold"], p["output"])


def _signed(change: np.ndarray) -> np.ndarray:
    """No change is mid gray, brighter and darker show the sign."""
    return to_uint8(128 + change * 127 / max(np.percentile(np.abs(change), 99), 1.0))


def _kernel_panels(active: int | None = None, cell: tuple[int, int] | None = None) -> tuple:
    """Both kernels: black is -2, gray 0, white 2. The current weight is outlined."""
    panels = []
    for i, (title, kernel) in enumerate((("Kernel, left to right", KERNEL_X),
                                         ("Kernel, top to bottom", KERNEL_Y))):
        tile = (cell[1], cell[0], 1, 1) if cell and i == active else None
        panels.append(Picture(title, to_uint8(127.5 + kernel * 63.75), tile))
    return tuple(panels)


def _strength_panels(top: dict) -> tuple:
    strength, threshold = top["strength"], top["threshold"]
    counts = np.bincount(strength.astype(int).ravel(), minlength=int(threshold) + 2)
    panels = (Plot("Edge strengths and threshold", counts, threshold),)
    if top["output"] == "direction":
        y, x = np.mgrid[-60:61, -60:61]
        radius = np.hypot(x, y)
        ring = _direction_colours(x, y, np.where((radius > 25) & (radius <= 60), 255, 0))
        panels += (Picture("Colour: the brighter side", to_uint8(ring)),)
    return panels


def _view_derivative(top: dict, step: dict) -> View:
    """The weighted sum of the neighbours so far."""
    active = 1 if "dx" in top else 0
    name = ("Left to right", "Top to bottom")[active]
    if "cell" not in step:
        return View(to_uint8(top["gray"]), f"{name}: no neighbour added yet", panels=_kernel_panels())
    # row and col are still those of the previous cell for a moment.
    row, col = divmod(step["cell"], 3)
    weight = step["kernel"][row, col]
    neighbour = NEIGHBOURS[row][col] + ("" if row == col == 1 else " neighbour")
    picture = _signed(step["total"]) if step["total"].any() else to_uint8(top["gray"])
    return View(picture, f"{name}, {step['cell'] + 1} of 9: {weight} × the {neighbour}",
                panels=_kernel_panels(active, (row, col)))


def _view_sobel(images: Images, snap: Snapshot) -> View:
    active = scopes(snap)
    top = active["sobel"]
    if finished(snap):
        return View(snap.value, "Finished: the final output", panels=_strength_panels(top))
    if "gray" not in top:
        return View(images["image"], "Nothing computed yet: still the input")
    if "_derivative" in active:
        return _view_derivative(top, active["_derivative"])

    if "strength" not in top:
        if "dy" in top:
            return View(_signed(top["dy"]), "Change from top to bottom: gray is none, white gets brighter",
                        panels=_kernel_panels())
        if "dx" in top:
            return View(_signed(top["dx"]), "Change from left to right: gray is none, white gets brighter",
                        panels=_kernel_panels())
        return View(to_uint8(top["gray"]), "Brightness of the image", panels=_kernel_panels())

    panels = _strength_panels(top)
    if "_direction_colours" in active:
        step = active["_direction_colours"]
        if "channel" in step:
            colour = ("red", "green", "blue")[step["channel"]]
            picture = step["colours"] if step["colours"].any() else step["brightness"]
            return View(to_uint8(picture), f"Colouring by direction: adding {colour}", panels=panels)
        return View(to_uint8(step["brightness"]), "Next: a colour for each direction", panels=panels)
    if "shown" in top:
        done = top["shown"].ndim == 3
        return View(to_uint8(top["shown"]), "Coloured by direction" if done else
                    f"Strengths times {DISPLAY_GAIN}, to make them easier to see", panels=panels)
    if "kept" in top:
        return View(to_uint8(top["kept"]),
                    f"Edges weaker than {top['threshold']:g} removed", panels=panels)
    return View(to_uint8(top["strength"]), "Edge strength: both directions combined",
                panels=panels)


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top = seen["sobel"][0]
    last = ("Colour the directions", "The colour shows on which side an edge is brighter. Edges weaker than the threshold turn black."
            ) if p["output"] == "direction" else ("Drop weak edges", "Edges weaker than the threshold turn black.")
    return [
        Stage("Change from left to right", "Gray means no change, white gets brighter and black gets darker.",
              _signed(top["dx"]), _kernel_panels()[:1]),
        Stage("Change from top to bottom", "The same measurement in the other direction.", _signed(top["dy"]), _kernel_panels()[1:]),
        Stage("Edge strength", "Both directions together tell how sharply the brightness changes.",
              to_uint8(top["strength"] * DISPLAY_GAIN)),
        Stage(*last, out, _strength_panels(top))]


ALGORITHM = Algorithm(
    id="sobel",
    short="sobel",
    title="Sobel Edges",
    summary="Measures how fast, and which way, brightness changes",
    source=Path(inspect.getfile(sobel)),
    inputs=(ImageInput("image", "Input", ("demo_7", "demo_8", "demo_4")),),
    params=(
        Param("threshold", "Threshold", 0.0, 150.0, 1.0, 10.0,
              "Weaker edges become black. 0 keeps everything.", short="th"),
        Choice("output", "Show", (("strength", "Strength"), ("direction", "Direction")), "strength",
               "Direction colours each edge by the side that is brighter.", short="show"),
    ),
    run=_run_sobel,
    view=_view_sobel,
    stages=Stages({"sobel": ("dx", "dy", "strength", "threshold", "output")}, _stages),
)
