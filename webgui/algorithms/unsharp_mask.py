"""Unsharp mask in the GUI."""

from __future__ import annotations

import inspect
import linecache
from pathlib import Path

import numpy as np

from unsharp_mask import unsharp_mask

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, scopes, to_uint8)

INPUT, BLURRED, RESULT = (165, 165, 165), (70, 140, 255), (255, 175, 45)  # curve colours
PROFILE = 32  # pixels of one image row in the profile


def _run_unsharp(images: Images, p: dict) -> np.ndarray:
    return unsharp_mask(images["image"], p["amount"], p["radius"], p["threshold"])


def _brightness(image: np.ndarray) -> np.ndarray:
    return image.astype(float) if image.ndim == 2 else image @ np.array([0.299, 0.587, 0.114])


def _pick_edge(gray: np.ndarray) -> tuple[int, int, int]:
    """Row, first column and width of a stretch with one clean, strong edge."""
    h, w = gray.shape
    if w <= PROFILE:
        return h // 2, 0, w
    middle = PROFILE // 2
    before = gray[:, middle - 3:w - middle - 3]
    after = gray[:, middle + 3:w - middle + 3]
    # Every rise and fall along the stretch. One lone edge has no more than its own step.
    travelled = np.pad(np.cumsum(np.abs(np.diff(gray, axis=1)), axis=1), ((0, 0), (1, 0)))
    activity = travelled[:, PROFILE - 1:w - 1] - travelled[:, :w - PROFILE]
    # Both sides need room to overshoot before they reach black or white.
    room = (np.minimum(before, after) > 50) & (np.maximum(before, after) < 205)
    score = np.where(room, 2 * np.abs(after - before) - activity, -np.inf)
    row, left = np.unravel_index(np.argmax(score), score.shape)
    return int(row), int(left), PROFILE


def _profile(curves: list[tuple[np.ndarray, tuple]], reference: np.ndarray) -> Picture:
    """Brightness along the outlined stretch, one curve per stage."""
    height, step = 150, max(1, 240 // len(reference))
    low, high = reference.min(), reference.max()
    margin = 0.8 * (high - low) + 5  # room for the overshoot
    low, high = low - margin, high + margin
    picture = np.full((height, step * len(reference), 3), 20, np.uint8)
    for values, colour in curves:
        y = np.clip((high - values) / (high - low) * (height - 1), 1, height - 2).astype(int)
        for i, here in enumerate(y):
            left = i * step
            picture[here - 1:here + 2, left:left + step] = colour
            if i:
                a, b = sorted((y[i - 1], here))
                picture[a - 1:b + 2, max(0, left - 1):left + 1] = colour
    return Picture("Outlined row: result in orange", picture)


def _view_blur(gray: np.ndarray, blur: dict) -> tuple[np.ndarray, str, int]:
    """The weighted sum so far, brightened to the level of a complete one."""
    name, direction = ("blurred", "vertically") if "blurred" in blur else ("across", "horizontally")
    total, k = blur.get(name), blur.get("k", 0)
    if total is None or not total.any():
        return gray if name == "across" else blur["across"], f"About to blur {direction}", 0
    picture = total * (gray.mean() / total.mean())
    return picture, f"Blurring {direction}: shifted copy {k + 1} of {blur['kernel'].size}", k


def _rows_done(snap: Snapshot, top: int, block: int, h: int) -> int:
    """How many rows a loop over blocks has finished. ``top`` is its current block."""
    frame = snap.frames[-1]
    line = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
    inside = line.startswith(" " * 8)  # before a line of the loop, so the block is not done yet
    return top if inside else min(h, top + block)


def _view_unsharp(images: Images, snap: Snapshot) -> View:
    image = images["image"]
    active = scopes(snap)
    top = active["unsharp_mask"]
    if "gray" not in top:
        return View(image, "Nothing changed yet: still the input")

    gray, h, w = top["gray"], *image.shape[:2]
    row, left, width = _pick_edge(_brightness(image))
    stretch = (row, slice(left, left + width))
    outline = (left, max(0, row - 1), width, min(3, h - max(0, row - 1)))
    curves = [(gray[stretch], INPUT)]

    if "blurred" not in top:
        picture, caption, panels = gray, "Brightness of the image, about to be blurred", ()
        if "_blur" in active:
            picture, caption, k = _view_blur(gray, active["_blur"])
            panels = (Plot("Weight of each shifted copy", top["kernel"], k),)
        return View(to_uint8(picture), caption, outline, (*panels, _profile(curves, gray[stretch])))

    blurred, out = top["blurred"], top.get("out")
    curves.append((blurred[stretch], BLURRED))
    difference = np.asarray(top.get("difference", np.zeros_like(gray)))
    around_gray = to_uint8(128 + 2 * difference)
    done = _rows_done(snap, top["top"], top["block"], h) if "top" in top else 0

    if out is None:
        picture = to_uint8(blurred)
        picture[:done] = around_gray[:done]
        caption = f"Input minus blur, row {done} of {h}. Mid gray means no difference"
        if not done:
            caption = "Blurred copy finished: the fine detail is gone"
    else:
        if "change" not in top:
            done = 0  # `top` still holds the last block of the difference
        picture = out
        caption = f"Difference added back: sharpened down to row {done} of {h}"
        if done > row:
            curves.append((_brightness(out)[stretch], RESULT))
    if finished(snap):
        picture, caption = snap.value, "Finished: the final output"
        curves[2:] = [(_brightness(snap.value)[stretch], RESULT)]
    return View(picture, caption, None if finished(snap) else outline, (
        Picture("Difference around mid gray", around_gray), _profile(curves, gray[stretch])))


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    top = seen["unsharp_mask"][0]
    return [
        Stage("Blur a copy", "A blurred copy of the brightness loses the fine detail.", to_uint8(top["blurred"])),
        Stage("Find the detail", "The image minus the blurred copy leaves only the detail. Mid gray means no difference.",
              to_uint8(128 + 2 * top["difference"])),
        Stage("Add the detail", "The detail is added to the image once more, and edges look sharper.", out)]


ALGORITHM = Algorithm(
    id="unsharp_mask",
    short="unsharp",
    title="Unsharp Mask",
    summary="Sharpens by adding back the detail that a blur removes",
    source=Path(inspect.getfile(unsharp_mask)),
    inputs=(ImageInput("image", "Input", ("demo_4", "demo_2", "demo_9")),),
    params=(
        Param("amount", "Amount", 0.0, 5.0, 0.1, 2.0,
              "How much of the difference to add. 0 keeps the input.", short="amt"),
        Param("radius", "Radius", 0.5, 10.0, 0.5, 2.0,
              "Size of the blur in pixels. Larger sharpens coarser detail, with wider halos.", short="rad"),
        Param("threshold", "Threshold", 0, 50, 1, 2,
              "Differences up to this many levels are ignored, so noise is not sharpened.", short="th"),
    ),
    run=_run_unsharp,
    view=_view_unsharp,
    stages=Stages({"unsharp_mask": ("blurred", "difference")}, _stages),
)
