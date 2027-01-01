"""Gamma and contrast stretch in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from gamma_contrast import gamma_contrast
from gamma_contrast.gamma_contrast import _luma

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Plot, Stage, Stages, View, finished,
                   scopes, to_uint8)

BLUE, ORANGE = (60, 120, 255), (255, 140, 0)


def _run_gamma(images: Images, p: dict) -> np.ndarray:
    return gamma_contrast(images["image"], p["gamma"], p["low_cut"], p["high_cut"])


def _mark_cuts(image: np.ndarray, black: int, white: int) -> np.ndarray:
    """The input with the cut pixels in blue (dark) and orange (bright)."""
    luma = _luma(image)
    picture = image.copy() if image.ndim == 3 else np.repeat(image[..., None], 3, axis=2)
    picture[luma < black], picture[luma > white] = BLUE, ORANGE
    return picture


def _settled(image: np.ndarray, curve: np.ndarray, level: int) -> np.ndarray:
    """The input with every pixel replaced whose levels are all below ``level``.

    A colour pixel waits for its brightest channel. With only some channels
    replaced it would show a colour that is in neither the input nor the output.
    """
    brightest = image if image.ndim == 2 else image.max(axis=2)
    picture = image.copy()
    ready = brightest < level
    picture[ready] = curve[image[ready]]
    return picture


def _view_gamma(images: Images, snap: Snapshot) -> View:
    image = images["image"]
    active = scopes(snap)
    top = active["gamma_contrast"]
    if "hist" not in top:
        return View(image, "Nothing computed yet: still the input")

    building = active.get("_build_curve")
    low, high = active.get("_find_black", {}), active.get("_find_white", {})
    black = top.get("black", low.get("black", 0))
    white = top.get("white", high.get("white", 255))
    panels = (Plot("Pixels per level, with cuts", top["hist"], (black, white)),)

    curve = (building or top).get("curve")
    if curve is None:
        if building is not None or "white" in top:
            caption = f"Level {black} becomes black, level {white} becomes white"
        elif "black" in low:
            caption = f"Black point at level {black}: darker pixels are cut (blue)"
        elif "white" in high:
            caption = f"White point at level {white}: brighter pixels are cut (orange)"
        else:
            caption = "Pixels counted per level, looking for the black and white point"
        return View(_mark_cuts(image, black, white), caption, panels=panels)

    marker = None
    if finished(snap):
        picture, caption = snap.value, "Finished: the final output"
    else:
        picture, caption = to_uint8(curve[image]), "Curve complete: every level replaced"
        if building is not None:
            marker = building.get("level")
            caption = "Curve starts as a straight line: nothing changes yet"
            if marker is not None:
                picture = _settled(image, curve, marker)
                caption = f"Building the curve from dark to bright: at level {marker} of 255"
    return View(picture, caption, panels=(*panels, Plot("Curve: output for each input", curve, marker)))


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top, image = seen["gamma_contrast"][0], images["image"]
    black, white = int(top["black"]), int(top["white"])
    stretched = to_uint8((image.astype(float) - black) * 255 / (white - black))
    return [
        Stage("Stretch the contrast", f"Level {black} becomes black and level {white} white. Everything between spreads out evenly.",
              stretched, (Plot("Pixels per level, with cuts", top["hist"], (black, white)),)),
        Stage("Bend the midtones", "Gamma brightens or darkens the middle levels. Black and white stay in place.",
              out, (Plot("Curve: output for each input", top["curve"]),))]


ALGORITHM = Algorithm(
    id="gamma_contrast",
    short="gamma",
    title="Gamma and Contrast Stretch",
    summary="Uses the full range from black to white and adjusts the midtones",
    source=Path(inspect.getfile(gamma_contrast)),
    inputs=(ImageInput("image", "Input", ("demo_1", "demo_2", "demo_3")),),
    params=(
        Param("gamma", "Gamma", 0.1, 5.0, 0.05, 1.3,
              "Above 1 brightens, below 1 darkens: out = in ^ (1 / gamma).", short="g"),
        Param("low_cut", "Dark cut (%)", 0.0, 40.0, 0.5, 1.0,
              "Share of the pixels that may turn black.", short="dc"),
        Param("high_cut", "Bright cut (%)", 0.0, 40.0, 0.5, 1.0,
              "Share of the pixels that may turn white.", short="bc"),
    ),
    run=_run_gamma,
    view=_view_gamma,
    stages=Stages({"gamma_contrast": ("hist", "black", "white", "curve")}, _stages),
    histograms=True,
)
