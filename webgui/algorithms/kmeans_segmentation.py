"""K-means segmentation in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from kmeans_segmentation import kmeans_segmentation

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, scopes, to_uint8)

BACKGROUND = 70  # of the panels, so that dark colours stay visible
PLANE = 256      # side of the colour plane, one pixel per level


def _run_kmeans(images: Images, p: dict) -> np.ndarray:
    return kmeans_segmentation(images["image"], p["k"], p["max_rounds"])


def _as_rgb(colours: np.ndarray) -> np.ndarray:
    """Rows of gray or RGB values as uint8 RGB rows."""
    return np.broadcast_to(to_uint8(colours), (len(colours), 3))


def _palette(centres: np.ndarray, labels: np.ndarray) -> Picture:
    """One bar per centre in its colour, as high as its share of the pixels."""
    k, height, width = len(centres), 120, max(8, 192 // len(centres))
    picture = np.full((height, k * width, 3), BACKGROUND, np.uint8)
    share = np.bincount(labels.ravel(), minlength=k) / labels.size
    for c, colour in enumerate(_as_rgb(centres)):
        top = height - max(6, round(share[c] * height))  # even an empty centre shows its colour
        picture[top:, c * width + 1:(c + 1) * width - 1] = colour
    return Picture("Share of pixels per centre", picture)


def _line(picture: np.ndarray, a: np.ndarray, b: np.ndarray) -> None:
    for t in np.linspace(0, 1, 2 * PLANE):
        x, y = np.round(a + t * (b - a)).astype(int)
        picture[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = 255


def _colour_plane(pixels: np.ndarray, start: np.ndarray, centres: np.ndarray, labels: np.ndarray | None):
    """Where the pixels and centres lie, with a line from each centre's start."""
    if pixels.shape[2] == 1:  # gray: one axis is enough
        levels = np.bincount(pixels.astype(int).ravel(), minlength=256)
        return Plot("Gray levels, lines: centres", levels, tuple(float(c) for c in centres[:, 0]))

    colours = pixels.reshape(-1, 3)
    low = colours.min(axis=0)
    scale = (PLANE - 1) / np.maximum(colours.max(axis=0) - low, 1)

    def position(rgb: np.ndarray) -> np.ndarray:
        """Red to the right, blue up, stretched to the range the image uses."""
        red, _, blue = ((rgb - low) * scale).T
        return np.stack([red, PLANE - 1 - blue], axis=1)

    picture = np.full((PLANE, PLANE, 3), BACKGROUND, np.uint8)
    x, y = position(colours).astype(int).T
    picture[y, x] = _as_rgb(colours if labels is None else centres[labels.ravel()])
    here = position(centres)
    for a, b in zip(position(start), here):
        _line(picture, a, b)
    for (x, y), colour in zip(np.round(here).astype(int), _as_rgb(centres)):
        picture[max(0, y - 13):y + 14, max(0, x - 13):x + 14] = 255
        picture[max(0, y - 9):y + 10, max(0, x - 9):x + 10] = colour
    return Picture("Red to the right, blue up", picture)


def _view_start(image: np.ndarray, top: dict, choose: dict) -> View:
    """How far every pixel is from the starting centres chosen so far."""
    pixels = top["pixels"]
    if "start" not in choose:
        return View(image, "Looking for the pixel closest to the average colour")
    h, w = image.shape[:2]
    stride = top["stride"]
    brightness = 2 * np.sqrt(choose["nearest"] / pixels.shape[2])
    picture = to_uint8(brightness).repeat(stride, axis=0).repeat(stride, axis=1)[:h, :w]

    start = choose["start"]
    y, x = (int(v) * stride for v in choose["chosen"])
    left, upper = max(0, x - 6), max(0, y - 6)
    tile = (left, upper, min(w, x + 7) - left, min(h, y + 7) - upper)
    return View(picture, f"{len(start)} of {choose['k']} starting colours. Bright: far from all of them",
                tile, (_colour_plane(pixels, start, start, None),))


def _caption(top: dict, active: dict) -> str:
    k = len(top["centres"])
    assign, update = active.get("_assign"), active.get("_update")
    if "all_labels" in top:
        return "Centres are final: every pixel of the full image gets its nearest one"
    if "r" not in top:
        return "Starting centres chosen, all pixels still with the first one"
    where = f"Round {top['r'] + 1} of at most {top['max_rounds']}"
    if assign is not None:
        return f"{where}: pixels closer to centre {assign.get('c', 0) + 1} of {k} join it"
    if update is not None:
        return f"{where}: centre {update.get('c', 0) + 1} of {k} moves to the average of its pixels"
    return where


def _view_kmeans(images: Images, snap: Snapshot) -> View:
    image = images["image"]
    active = scopes(snap)
    top = active["kmeans_segmentation"]
    if "_choose_start" in active:
        return _view_start(image, top, active["_choose_start"])
    if "labels" not in top:
        return View(image, "Nothing changed yet: still the input")

    centres, labels, stride = top["centres"], top["labels"], top["stride"]
    h, w = image.shape[:2]
    panels = (_colour_plane(top["pixels"], top["start"], centres, labels), _palette(centres, labels))
    if "errors" in top:
        panels += (Plot("Total error per round", top["errors"], top.get("r", 0)),)
    if finished(snap):
        return View(snap.value, "Finished: the final output", panels=panels)

    if "all_labels" in top:
        shown = top["all_labels"]
    else:
        shown = labels.repeat(stride, axis=0).repeat(stride, axis=1)[:h, :w]
    picture = to_uint8(centres)[shown].reshape(image.shape)
    return View(picture, _caption(top, active), panels=panels)


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top, image = seen["kmeans_segmentation"][0], images["image"]
    start, centres = top["start"], top["centres"]
    pixels = image.reshape(*image.shape[:2], -1).astype(np.float32)
    nearest, labels = np.full(image.shape[:2], np.inf, np.float32), np.zeros(image.shape[:2], int)
    for c, colour in enumerate(start):
        distance = ((pixels - colour)**2).sum(axis=2)
        closer = distance < nearest
        nearest[closer], labels[closer] = distance[closer], c
    return [
        Stage("Starting colours", "A few colours of the image that differ a lot. Every pixel takes the nearest one.",
              to_uint8(start)[labels].reshape(image.shape), (_palette(start, labels),)),
        Stage("Adjust the colours", f"Rounds: {top['r'] + 1}. Each colour moves to the average of its pixels, then all pixels choose again.",
              out, (_palette(centres, top["labels"]), Plot("Total error per round", top["errors"][:top["r"] + 1])))]


ALGORITHM = Algorithm(
    id="kmeans_segmentation",
    short="kmeans",
    title="K-means Segmentation",
    summary="Groups the pixels around a few colours and repaints the image with them",
    source=Path(inspect.getfile(kmeans_segmentation)),
    inputs=(ImageInput("image", "Input", ("demo_5", "demo_3", "demo_4")),),
    params=(
        Param("k", "Number of colours", 2, 16, 1, 4,
              "How many colour centres to use. Fewer gives larger, simpler areas.", short="k"),
        Param("max_rounds", "Max rounds", 1, 50, 1, 30,
              "Upper limit. It stops earlier when no centre moves any more.", short="max"),
    ),
    run=_run_kmeans,
    view=_view_kmeans,
    stages=Stages({"kmeans_segmentation": ("pixels", "start", "centres", "labels", "errors", "r")}, _stages),
)
