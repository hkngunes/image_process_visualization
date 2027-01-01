"""Morphology in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from morphology import morphology

from ..tracker import Snapshot
from .base import (Algorithm, Choice, ImageInput, Images, Param, Picture, Stage, Stages, View,
                   finished, scopes)

# The passes each operation makes, in order.
_PASSES = {
    "erode": ("_erode",),
    "dilate": ("_dilate",),
    "open": ("_erode", "_dilate"),
    "close": ("_dilate", "_erode"),
    "gradient": ("_dilate", "_erode"),
}
_EFFECT = {"_erode": ("erosion", "shapes shrink"), "_dilate": ("dilation", "shapes grow")}


def _run_morphology(images: Images, p: dict) -> np.ndarray:
    return morphology(images["image"], p["operation"], p["shape"], p["size"])


def _position(scope: dict) -> int:
    """How many offsets the loop has reached, counting the current one."""
    if "dx" not in scope:
        return 0
    here = np.all(scope["offsets"] == (scope["dy"], scope["dx"]), axis=1)
    return int(np.argmax(here)) + 1


def _element_panel(element: np.ndarray, scope: dict) -> Picture:
    """The element, with the offsets used so far brighter and the current one outlined."""
    picture = np.where(element, 110, 35).astype(np.uint8)
    reached = _position(scope)
    if not reached:
        return Picture("Element", picture)
    radius = element.shape[0] // 2
    used = scope["offsets"][:reached] + radius
    picture[used[:, 0], used[:, 1]] = 230
    return Picture("Element", picture, (int(scope["dx"]) + radius, int(scope["dy"]) + radius, 1, 1))


def _view_morphology(images: Images, snap: Snapshot) -> View:
    active = scopes(snap)
    top = active["morphology"]
    passes = _PASSES[top["operation"]]
    current = next((name for name in _EFFECT if name in active), None)
    scope = active[current] if current else {}

    panels = []
    if "element" in top:
        panels.append(_element_panel(top["element"], scope))
    # In the order the passes run. A result exists once its pass is done.
    for name in passes:
        done = top.get({"_erode": "eroded", "_dilate": "dilated"}[name])
        if done is not None:
            panels.append(Picture(f"After {_EFFECT[name][0]}", done))
    panels = tuple(panels)

    if finished(snap):
        return View(snap.value, "Finished: the final output", panels=panels)
    if current:
        noun, effect = _EFFECT[current]
        prefix = noun.capitalize()
        if len(passes) == 2:
            prefix = f"Stage {passes.index(current) + 1} of 2, {noun}"
        if "result" not in scope:
            return View(scope["image"], f"{prefix}: getting ready", panels=panels)
        total = len(scope["offsets"])
        return View(scope["result"], f"{prefix}: offset {_position(scope)} of {total}, {effect}",
                    panels=panels)
    if len(panels) == 3:
        return View(top["eroded"], "Next: subtract the erosion from the dilation", panels=panels)
    if len(panels) == 2:
        noun = _EFFECT[passes[1]][0]
        # The gradient starts its second pass from the input again.
        first = images["image"] if top["operation"] == "gradient" else top.get("eroded", top.get("dilated"))
        return View(first, f"Stage 1 of 2 done, next: {noun}", panels=panels)
    if panels:
        return View(images["image"], "Element ready, still the input", panels=panels)
    return View(images["image"], "Nothing changed yet: still the input")


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top = seen["morphology"][0]
    element = (_element_panel(top["element"], {}),)
    erode = ("Erosion", "Each pixel takes the darkest value under the element, so bright shapes shrink.")
    dilate = ("Dilation", "Each pixel takes the brightest value under the element, so bright shapes grow.")
    operation = p["operation"]
    if operation == "gradient":
        return [Stage(*dilate, top["dilated"], element), Stage(*erode, top["eroded"], element),
                Stage("Subtract", "Grown minus shrunken image: only the outlines are left.", out, element)]
    if operation == "open":
        return [Stage(*erode, top["eroded"], element),
                Stage("Dilation", "What is left grows back to its size. Small bright details are gone.", out, element)]
    if operation == "close":
        return [Stage(*dilate, top["dilated"], element),
                Stage("Erosion", "The shapes shrink back to their size. Small dark gaps stay closed.", out, element)]
    return [Stage(*(erode if operation == "erode" else dilate), out, element)]


ALGORITHM = Algorithm(
    id="morphology",
    short="morph",
    title="Morphology",
    summary="Shrinks and grows bright shapes to clean or outline them",
    source=Path(inspect.getfile(morphology)),
    inputs=(ImageInput("image", "Input", ("demo_16", "demo_14", "demo_7")),),
    params=(
        Choice("operation", "Action",
               (("erode", "Erode"), ("dilate", "Dilate"), ("open", "Open"), ("close", "Close"),
                ("gradient", "Gradient")), "open",
               "Open removes small bright details, close fills small dark ones.", short="op"),
        Choice("shape", "Element", (("square", "Square"), ("disc", "Disc"), ("cross", "Cross")), "disc",
               "The pattern of pixels that is placed on every pixel.", short="el"),
        Param("size", "Size", 1, 25, 2, 9,
              "Width of the element. Details narrower than this are affected.", short="size"),
    ),
    run=_run_morphology,
    view=_view_morphology,
    stages=Stages({"morphology": ("element", "eroded", "dilated")}, _stages),
)
