"""Gaussian blur in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from gaussian_blur import gaussian_blur

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, scopes, to_uint8)


def _run_blur(images: Images, p: dict) -> np.ndarray:
    return gaussian_blur(images["image"], p["size"], p["sigma"])


def _panels(weights: np.ndarray, sideways: bool | None, products: np.ndarray | None) -> tuple:
    """The kernel, its weights, and the sum for one example pixel."""
    size = len(weights)
    kernel = np.outer(weights, weights)
    # The part of the 2-D kernel that the current pass takes care of.
    part = {None: None, True: (0, size // 2, size, 1), False: (size // 2, 0, 1, size)}[sideways]
    panels = (Picture("2-D kernel", to_uint8(255 * kernel / kernel.max()), part),
              Plot("Weights of one pass", weights))
    if products is not None:
        # One value per neighbour of the pixel in the middle of the row.
        middle = products[:, products.shape[1] // 2]
        panels += (Plot("Value × weight, mid-row", middle.mean(axis=-1)),)
    return panels


def _view_pass(blur: dict, shape: tuple[int, ...], sideways: bool) -> View:
    """Finished rows over the picture this pass started from."""
    pixels, weights = blur["pixels"], blur["weights"]
    height, width = shape[:2]
    y = blur.get("y")
    direction = "sideways" if sideways else "up and down"
    picture = to_uint8(pixels)
    if y is None:
        return View(picture.reshape(shape), f"Ready to blur {direction}, row by row", None,
                    _panels(weights, sideways, None))

    picture[:y] = to_uint8(blur["blurred"][:y])
    if sideways:
        tile = (0, y, width, 1)
        caption = f"Pass 1, sideways: row {y + 1} of {height}"
    else:  # the kernel covers rows above and below
        radius = len(weights) // 2
        first, last = max(0, y - radius), min(height, y + radius + 1)
        tile = (0, first, width, last - first)
        caption = f"Pass 2, up and down: row {y + 1} of {height}"
    return View(picture.reshape(shape), caption, tile, _panels(weights, sideways, blur.get("products")))


def _view_blur(images: Images, snap: Snapshot) -> View:
    image = images["image"]
    if finished(snap):
        return View(snap.value, "Finished: the final output")
    active = scopes(snap)
    for name, sideways in (("_blur_sideways", True), ("_blur_up_and_down", False)):
        if name in active:
            return _view_pass(active[name], image.shape, sideways)

    top = active["gaussian_blur"]
    if "weights" not in top:
        return View(image, "Computing the weights, still the input")
    panels = _panels(top["weights"], None, None)
    if "both" in top:
        return View(to_uint8(top["both"]).reshape(image.shape), "Both passes done", None, panels)
    if "sideways" in top:
        return View(to_uint8(top["sideways"]).reshape(image.shape),
                    "Pass 1 done: blurred sideways only", None, panels)
    return View(image, "Weights ready, still the input", None, panels)


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top = seen["gaussian_blur"][0]
    panels = _panels(top["weights"], None, None)
    return [
        Stage("Blur sideways", "Each pixel becomes a weighted average of the pixels to its left and right.",
              to_uint8(top["sideways"]).reshape(out.shape), panels),
        Stage("Blur up and down", "The same with the pixels above and below. Together it is a round blur.", out, panels)]


ALGORITHM = Algorithm(
    id="gaussian_blur",
    short="gauss",
    title="Gaussian Blur",
    summary="Softens an image by averaging each pixel with its neighbours",
    source=Path(inspect.getfile(gaussian_blur)),
    inputs=(ImageInput("image", "Input", ("demo_4", "demo_10", "demo_11")),),
    params=(
        Param("size", "Kernel size", 1, 51, 2, 31,
              "Below about 6 × sigma, the bell is cut off and the blur gets weaker.", short="ks"),
        Param("sigma", "Sigma", 0.5, 20.0, 0.5, 5.0,
              "Width of the bell curve in pixels. Higher blurs more.", short="gss"),
    ),
    run=_run_blur,
    view=_view_blur,
    stages=Stages({"gaussian_blur": ("weights", "sideways")}, _stages),
)
