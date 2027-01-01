"""Histogram equalization in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from histogram_equalization import equalize_histogram

from ..tracker import Snapshot
from .base import (Algorithm, Choice, ImageInput, Images, Param, Plot, Stage, Stages, View,
                   finished, level_counts, scopes, to_uint8)


def _run_equalization(images: Images, p: dict) -> np.ndarray:
    return equalize_histogram(images["image"], p["mode"], p["strength"])


def _curves(channel: dict, levels: dict) -> tuple[Plot, ...]:
    """The cumulative histogram and the map made from it, at the current level."""
    level = levels.get("level")
    panels = ()
    if "histogram" in channel:
        panels += (Plot("Cumulative histogram", np.cumsum(channel["histogram"]), level),)
    if "mapping" in levels:
        panels += (Plot("New level for each level", levels["mapping"], level),)
    return panels


def _view_equalization(images: Images, snap: Snapshot) -> View:
    """The input with every level that is already settled replaced."""
    if finished(snap):
        return View(snap.value, "Finished: the final output")

    image = images["image"]
    active = scopes(snap)
    top = active["equalize_histogram"]
    channel = active.get("_equalize_channel")
    if channel is None:
        if "c" in top:
            return View(top["out"], f"{snap.completed['_equalize_channel']} of 3 colour channels equalized")
        if "y_new" in top:
            shifted = image + (top["y_new"].astype(int) - top["y"])[..., None]
            return View(to_uint8(shifted), "Brightness equalized, hue kept")
        return View(image, "Nothing changed yet: still the input")

    source = channel["channel"]
    levels = active.get("_level_map", channel)
    if "out" in channel:
        current, caption = channel["out"], "Equalized image blended with the input by strength"
    elif "mapping" not in levels:
        current, caption = source, "Counting the levels, none replaced yet"
    else:
        current, caption = levels["mapping"][source], "All 256 levels replaced"
        if "level" in levels:
            caption = f"Replacing levels from dark to bright: at {levels['level']} of 255"
        elif levels is not channel:
            caption = "No level replaced yet"

    panels = _curves(channel, levels)
    if image.ndim == 2:
        return View(to_uint8(current), caption, None, panels)
    if "y" in top:  # brightness only
        picture = to_uint8(image + (current - top["y"].astype(float))[..., None])
        return View(picture, caption, None, panels)
    picture = top["out"].copy()
    picture[..., top["c"]] = to_uint8(current)
    return View(picture, f"{('Red', 'Green', 'Blue')[top['c']]} channel. {caption}", None, panels)


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    image, channels = images["image"], seen["_equalize_channel"]
    after = Plot("Histogram afterwards", level_counts(out))
    stages = [Stage("Count the levels", "The histogram says how many pixels each brightness level has. The image is unchanged.",
                    image, (Plot("Brightness histogram", level_counts(image)),))]
    if image.ndim == 3 and p["mode"] == "luma":
        stages += [
            Stage("Spread the brightness", "Crowded levels move apart, so the brightness alone uses the full range.",
                  to_uint8(channels[0]["out"]), (Plot("New level for each level", channels[0]["mapping"]),)),
            Stage("Put the colours back", "Every pixel becomes as much brighter or darker as its brightness did.", out, (after,))]
    else:
        stages.append(Stage("Spread the levels", "Crowded levels move apart, so that the full range is used.", out,
                            (*(Plot("New level for each level", c["mapping"]) for c in channels[:1]), after)))
    return stages


ALGORITHM = Algorithm(
    id="histogram_equalization",
    short="hist_eq",
    title="Histogram Equalization",
    summary="Spreads the levels so that dark or flat images gain contrast",
    source=Path(inspect.getfile(equalize_histogram)),
    inputs=(ImageInput("image", "Input", ("demo_1", "demo_2", "demo_3")),),
    params=(
        Choice("mode", "Equalize", (("luma", "Brightness"), ("rgb", "Each channel")), "luma",
               "Equalizing each channel shifts the colours too.", short="mode"),
        Param("strength", "Strength", 0.0, 1.0, 0.05, 1.0,
              "0 keeps the input, 1 applies the full equalization.", short="str"),
    ),
    run=_run_equalization,
    view=_view_equalization,
    stages=Stages({"_equalize_channel": ("mapping", "out")}, _stages),
    histograms=True,
)
