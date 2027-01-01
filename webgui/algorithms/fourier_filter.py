"""Fourier filter in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from fourier_filter import fourier_filter
from fourier_filter.fourier_filter import FORWARD, MID_GRAY

from ..tracker import Snapshot
from .base import (Algorithm, Choice, ImageInput, Images, Param, Picture, Stage, Stages, View,
                   finished, scopes, to_uint8)

DECADES = 4.5  # strengths this many powers of ten below the strongest are black

# Latest one that exists wins. Names are the variables in fourier_filter.py.
_SPECTRUM_STAGES = (
    ("masked", "Multiplied by the mask: waves in the black area are gone"),
    ("centred", "Halves swapped: the slowest wave is now in the centre"),
    ("spectrum", "Spectrum: strength of every wave, the slowest in the corners"),
)


def _run_fourier(images: Images, p: dict) -> np.ndarray:
    return fourier_filter(images["image"], p["filter_type"], p["cutoff"], p["soft_edge"])


def _strength(waves: np.ndarray, strongest: float | None = None) -> np.ndarray:
    """Strength of complex values as gray levels, on a logarithmic scale."""
    size = np.abs(waves)
    strongest = strongest or size.max()
    if not strongest:
        return np.zeros(size.shape, np.uint8)
    level = np.log10(np.maximum(size / strongest, 1e-12))
    return to_uint8(255 * (1 + level / DECADES))


def _fit(picture: np.ndarray, shape: tuple[int, int], squeeze: tuple[bool, bool]) -> np.ndarray:
    """Show a padded array at the size of the input.

    Each axis is either squeezed to fit (for waves) or has its padding cut off
    (for pixels).
    """
    index = []
    for full, size, squeezed in zip(picture.shape, shape, squeeze):
        steps = np.arange(size)
        index.append(steps * full // size if squeezed else steps + (full - size) // 2)
    return picture[np.ix_(*index)]


def _as_pixels(values: np.ndarray, offset: int, brighten: bool) -> np.ndarray:
    """Unfinished pixels as gray levels, around ``offset`` if they have a sign."""
    values = values.real if offset else np.abs(values)
    if brighten:
        reach = offset or 255
        values = np.sign(values) * reach * np.sqrt(np.abs(values) / reach)
    return to_uint8(values + offset)


def _view_transform(shape: tuple[int, int], active: dict, offset: int) -> tuple[np.ndarray, str]:
    """The array inside the FFT, while its pieces are being merged."""
    whole = active["_transform_image"]
    columns = active.get("_transform_columns")
    forward = whole["sign"] == FORWARD
    second = "columns_done" in whole
    axis = "Rows" if second else "Columns"
    goal = "into waves" if forward else "back into pixels"
    merging = columns is not None and "half" in columns

    if columns is None:
        if "rows_done" in whole:
            data, caption = whole["rows_done"].T, "Columns and rows transformed"
        elif second:
            data, caption = whole["columns_done"], f"All columns turned {goal}, rows are next"
        else:
            data, caption = whole["values"], f"Next: turn the columns {goal}"
    else:
        data = columns.get("data", columns["values"])
        if second:
            data = data.T
        caption = f"{axis} {goal}: "
        if merging:
            stages = columns["length"].bit_length() - 1
            half = columns["half"]
            caption += f"stage {half.bit_length()} of {stages}, pieces of {half} become {2 * half}"
        elif "data" in columns:
            caption += "shuffled, so partners are neighbours"
        else:
            caption += "working out the order to start from"

    started = merging or "rows_done" in whole
    if forward:
        if not second and not merging:  # still plain pixels
            return _fit(to_uint8(data.real), shape, (True, True)), caption
        return _fit(_strength(data), shape, (True, True)), caption
    if second and started:
        # Pixels are taking shape. The first stages are faint, so brighten them.
        pixels = data / active["_filter_channel"]["mask"].size
        if merging:
            caption += " (brightened)"
        return _fit(_as_pixels(pixels, offset, merging), shape, (False, False)), caption
    # Going back, an axis is shown without its padding once it is being merged.
    return _fit(_strength(data), shape, (not (second or merging), True)), caption


def _view_channel(channel: dict, active: dict) -> tuple[np.ndarray, str]:
    shape = channel["channel"].shape
    offset = MID_GRAY if active["fourier_filter"]["filter_type"] == "high" else 0
    if "_transform_image" in active:
        return _view_transform(shape, active, offset)
    for name, caption in _SPECTRUM_STAGES:
        if name in channel and "waves" not in channel:
            strongest = np.abs(channel["spectrum"]).max()
            return _fit(_strength(channel[name], strongest), shape, (True, True)), caption
    if "waves" in channel:
        pixels = channel.get("filtered", channel["waves"].real / channel["mask"].size)
        return to_uint8(_fit(pixels, shape, (False, False)) + offset), "All waves turned back into pixels"
    if "padded" in channel:
        padded = channel["padded"]
        return (_fit(padded, shape, (True, True)),
                f"Padded with its mirror image to {padded.shape[1]} × {padded.shape[0]}, shown squeezed")
    return channel["channel"], "Not padded yet"


def _panels(active: dict) -> tuple[Picture, ...]:
    mask = active["fourier_filter"].get("mask", active.get("_build_mask", {}).get("mask"))
    if mask is None:
        return ()
    panels = [Picture("Mask (white is kept)", to_uint8(255 * mask))]
    channel = active.get("_filter_channel", {})
    if "centred" in channel:
        strongest = np.abs(channel["spectrum"]).max()
        panels.append(Picture("Spectrum", _strength(channel["centred"], strongest)))
        if "masked" in channel:
            panels.append(Picture("Spectrum after mask", _strength(channel["masked"], strongest)))
    return tuple(panels)


def _view_fourier(images: Images, snap: Snapshot) -> View:
    active = scopes(snap)
    panels = _panels(active)
    if finished(snap):
        return View(snap.value, "Finished: the final output", panels=panels)

    image = images["image"]
    top = active["fourier_filter"]
    channel = active.get("_filter_channel")
    if channel is not None:
        picture, caption = _view_channel(channel, active)
        if image.ndim == 3:
            caption = f"{('Red', 'Green', 'Blue')[top['c']]}. {caption}"
        return View(picture, caption, panels=panels)

    if "_build_mask" in active:
        return View(image, "Building the mask, the image is still the input", panels=panels)
    if "filtered" not in top:
        caption = "Mask ready, nothing filtered yet" if panels else "Nothing changed yet: still the input"
        return View(image, caption, panels=panels)
    if image.ndim == 2:
        return View(to_uint8(top["filtered"]), "Filtered, ready to be rounded", panels=panels)
    done = snap.completed["_filter_channel"]
    picture = top["out"].copy()
    picture[..., done - 1] = to_uint8(top["filtered"])
    return View(picture, f"{done} of 3 colour channels filtered", panels=panels)


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    mask, shape = seen["fourier_filter"][0]["mask"], out.shape[:2]
    waves = np.mean([np.abs(channel["centred"]) for channel in seen["_filter_channel"]], axis=0)
    strongest, squeezed = waves.max(), (True, True)
    return [
        Stage("Split into waves", "Each point is one wave: slow ones in the centre, fast ones outside, bright if strong.",
              _fit(_strength(waves, strongest), shape, squeezed)),
        Stage("Mask the waves", "Waves in the black area are removed.",
              _fit(_strength(waves * mask, strongest), shape, squeezed), (Picture("Mask (white is kept)", to_uint8(255 * mask)),)),
        Stage("Back to an image", "The waves that are left add up to the new image.", out)]


ALGORITHM = Algorithm(
    id="fourier_filter",
    short="fourier",
    title="Fourier Filter",
    summary="Splits an image into waves and removes the fast or slow ones",
    source=Path(inspect.getfile(fourier_filter)),
    inputs=(ImageInput("image", "Input", ("demo_18", "demo_7", "demo_10")),),
    params=(
        Choice("filter_type", "Filter", (("low", "Low pass"), ("high", "High pass")), "low",
               "Low pass blurs and removes patterns, high pass leaves the edges.", short="pass"),
        Param("cutoff", "Cutoff radius", 1, 100, 1, 30,
              "Size of the circle in the spectrum, in % of the fastest wave.", short="cut"),
        Param("soft_edge", "Soft edge", 0, 50, 1, 10,
              "Width of the fade at the circle's rim. 0 cuts hard and causes ripples.", short="soft"),
    ),
    run=_run_fourier,
    view=_view_fourier,
    stages=Stages({"fourier_filter": ("mask",), "_filter_channel": ("centred",)}, _stages),
)
