"""CLAHE in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from clahe import clahe

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Stage, Stages, View, finished, scopes,
                   to_uint8)


def _run_clahe(images: Images, p: dict) -> np.ndarray:
    return clahe(images["image"], p["clip_limit"], (p["grid_rows"], p["grid_cols"]))


# Latest one that exists wins. Names are the variables in clahe.py.
_BLEND_STAGES = (
    ("out", "Blended top and bottom: the equalized brightness"),
    ("bot", "Blend of the two lower neighbour tiles"),
    ("top", "Blend of the two upper neighbour tiles"),
    ("bot_right", "Mapped with the lower-right neighbour tile"),
    ("bot_left", "Mapped with the lower-left neighbour tile"),
    ("top_right", "Mapped with the upper-right neighbour tile"),
    ("top_left", "Mapped with the upper-left neighbour tile"),
)
_COLOUR_STAGES = (
    ("y_eq", "Equalized brightness, before colour is added back"),
    ("y", "Brightness (Y) taken from the colour image"),
)


def _view_clahe(images: Images, snap: Snapshot) -> View:
    image = images["image"]
    if finished(snap):
        return View(snap.value, "Finished: the final output")

    active = scopes(snap)
    gray = active.get("clahe_gray")
    if gray is None:
        scope = active["clahe"]
        if "out" in scope:
            return View(to_uint8(scope["out"]), "Colour added back to the equalized brightness")
        for name, caption in _COLOUR_STAGES:
            if name in scope:
                return View(to_uint8(scope[name]), caption)
        return View(image, "Nothing computed yet: still the input")

    for name, caption in _BLEND_STAGES:
        if name in gray:
            return View(to_uint8(gray[name]), caption)

    source = gray["image"]
    if "luts" not in gray:
        return View(source, "Brightness channel, not equalized yet")

    # Tiles whose lookup table is ready are drawn through it, without
    # blending, so the picture fills in tile by tile.
    h, w = source.shape
    rows, cols = gray["grid_r"], gray["grid_c"]
    tile_h, tile_w = gray["tile_h"], gray["tile_w"]
    done = snap.completed["_tile_lut"]
    ty = (np.arange(h) // tile_h)[:, None]
    tx = (np.arange(w) // tile_w)[None, :]
    ready = ty * cols + tx < done
    luts = gray["luts"]
    picture = np.where(ready, luts[ty, tx, source], source).astype(np.uint8)

    total = rows * cols
    if done == total:
        return View(picture, f"All {total} tiles mapped, blocky until they are blended")
    tile = None
    i, j = gray.get("i"), gray.get("j")
    if i is not None and j is not None and i * cols + j == done:
        x, y = j * tile_w, i * tile_h
        tw, th = min(tile_w, w - x), min(tile_h, h - y)
        if tw > 0 and th > 0:  # otherwise the tile is entirely padding
            tile = (x, y, tw, th)
    where = f", working on row {i}, column {j}" if tile else ""
    return View(picture, f"{done} of {total} tiles mapped{where}", tile)


def _partial_clahe(name: str, value: np.ndarray, snap: Snapshot):
    if name != "luts":
        return None
    total = value.shape[0] * value.shape[1]
    done = snap.completed["_tile_lut"]
    if done >= total:
        return None
    return value.reshape(total, -1)[:done], f"{done} of {total} tiles filled"


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    gray = seen["clahe_gray"][0]
    source = gray["image"]
    h, w = source.shape
    rows, cols = (np.arange(h) // gray["tile_h"])[:, None], (np.arange(w) // gray["tile_w"])[None, :]
    blocky = gray["luts"][rows, cols, source].astype(np.uint8)
    colour = images["image"].ndim == 3
    stages = [Stage("Brightness only", "The contrast is changed on the brightness, so that the colours stay true.", source)] if colour else []
    stages.append(Stage("Each tile on its own", "Every tile of the grid gets its own contrast curve. The borders between the tiles show.", blocky))
    smooth = "Every pixel mixes the curves of the tiles around it, and the borders disappear."
    if not colour:
        return [*stages, Stage("Blend the tiles", smooth, out)]
    return [*stages, Stage("Blend the tiles", smooth, to_uint8(gray["out"])),
            Stage("Put the colours back", "The colours return to the new brightness.", out)]


ALGORITHM = Algorithm(
    id="clahe",
    short="clahe",
    title="CLAHE",
    summary="Contrast Limited Adaptive Histogram Equalization",
    source=Path(inspect.getfile(clahe)),
    inputs=(ImageInput("image", "Input", ("demo_2", "demo_6", "demo_1")),),
    params=(
        Param("clip_limit", "Clip limit", 0.0, 10.0, 0.1, 2.0,
              "Higher gives stronger contrast and more noise. 0 turns clipping off.", short="cl"),
        Param("grid_rows", "Tile rows", 1, 16, 1, 8, "More tiles bring out smaller details.", short="rows"),
        Param("grid_cols", "Tile columns", 1, 16, 1, 8, "1 × 1 treats the image as a whole.", short="cols"),
    ),
    run=_run_clahe,
    view=_view_clahe,
    stages=Stages({"clahe_gray": ("image", "luts", "tile_h", "tile_w", "out")}, _stages),
    partial=_partial_clahe,
)
