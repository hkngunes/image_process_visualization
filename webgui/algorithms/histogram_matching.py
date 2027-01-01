"""Histogram matching in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from histogram_matching import match_histogram

from ..tracker import Snapshot
from .base import (Algorithm, Choice, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, level_counts, scopes, to_uint8)


def _run_matching(images: Images, p: dict) -> np.ndarray:
    return match_histogram(images["image"], images["target"], p["mode"], p["strength"])


def _view_matching(images: Images, snap: Snapshot) -> View:
    """The input with every level that is already settled replaced."""
    if finished(snap):
        return View(snap.value, "Finished: the final output")

    image = images["image"]
    active = scopes(snap)
    top = active["match_histogram"]
    channel = active.get("_match_channel")
    if channel is None:
        if "c" in top:
            return View(top["out"], f"{snap.completed['_match_channel']} of 3 colour channels matched")
        if "y_new" in top:
            shifted = image + (top["y_new"].astype(int) - top["y"])[..., None]
            return View(to_uint8(shifted), "Brightness matched, colours kept")
        return View(image, "Nothing changed yet: still the input")

    source = channel["source"]
    levels = active.get("_level_map", channel)
    if "out" in channel:
        current, caption = channel["out"], "Match blended with the input by strength"
    elif "mapping" not in levels:
        current, caption = source, "Comparing the histograms, no level replaced yet"
    else:
        current, caption = levels["mapping"][source], "All 256 levels replaced"
        if "level" in levels:
            caption = f"Replacing levels from dark to bright: at {levels['level']} of 255"
        elif levels is not channel:
            caption = "No level replaced yet"

    if image.ndim == 2:
        return View(to_uint8(current), caption)
    if "y" in top:  # brightness only
        return View(to_uint8(image + (current - top["y"].astype(float))[..., None]), caption)
    picture = top["out"].copy()
    picture[..., top["c"]] = to_uint8(current)
    return View(picture, f"{('Red', 'Green', 'Blue')[top['c']]} channel. {caption}")


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    image, target, channels = images["image"], images["target"], seen["_match_channel"]
    goal = Plot("Histogram of the target", level_counts(target))
    after = Plot("Histogram afterwards", level_counts(out))
    stages = [Stage("Compare the histograms", "The image should get the brightness levels of the target. It is still unchanged.",
                    image, (Picture("Target", target), Plot("Brightness histogram", level_counts(image)), goal))]
    if image.ndim == 3 and len(channels) == 1:
        stages += [
            Stage("Match the brightness", "Each level moves to the one with the same rank in the target. Colour is left out for now.",
                  to_uint8(channels[0]["out"]), (Plot("New level for each level", channels[0]["mapping"]),)),
            Stage("Put the colours back", "Every pixel becomes as much brighter or darker as its brightness did.", out, (after, goal))]
    else:
        stages.append(Stage("Match the levels", "Each level moves to the one with the same rank in the target.", out, (after, goal)))
    return stages


ALGORITHM = Algorithm(
    id="histogram_matching",
    short="hist_match",
    title="Histogram Matching",
    summary="Gives an image the histogram of a target image",
    source=Path(inspect.getfile(match_histogram)),
    inputs=(
        ImageInput("image", "Input", ("demo_4", "demo_1", "demo_3")),
        ImageInput("target", "Target", ("demo_3", "demo_5", "demo_4")),
    ),
    params=(
        Choice("mode", "Match", (("rgb", "Each colour channel"), ("luma", "Brightness only")), "rgb",
               "Matching each channel copies the target's colours too.", short="mode"),
        Param("strength", "Strength", 0.0, 1.0, 0.05, 1.0,
              "0 keeps the input, 1 applies the full match.", short="str"),
    ),
    run=_run_matching,
    view=_view_matching,
    stages=Stages({"_match_channel": ("mapping", "out")}, _stages),
    histograms=True,
)
