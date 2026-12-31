"""The algorithms the GUI offers, in the order the home page shows them.

``GROUPS`` maps a heading to algorithm ids. Each id is a module in this
package that defines ``ALGORITHM``. See ``base.py`` for the building blocks.
"""

from __future__ import annotations

import importlib
import sys
import traceback

from .base import Algorithm, Images

GROUPS: dict[str, tuple[str, ...]] = {
    "Histogram and intensity": (
        "histogram_equalization", "histogram_matching", "clahe", "gamma_contrast", "otsu_threshold"),
    "Filtering": ("gaussian_blur", "median_filter", "bilateral_filter", "unsharp_mask"),
    "Edges and shapes": ("sobel", "canny", "hough_lines", "harris_corners"),
    "Segmentation and morphology": (
        "morphology", "connected_components", "kmeans_segmentation", "watershed"),
    "Frequency": ("fourier_filter",),
}

ALGORITHMS: dict[str, Algorithm] = {}
FAILED: dict[str, str] = {}  # modules that could not be loaded, with the reason


def _load() -> None:
    """Load every algorithm. A broken one is reported and left out."""
    for id_ in (id_ for ids in GROUPS.values() for id_ in ids):
        try:
            algorithm = importlib.import_module(f"{__name__}.{id_}").ALGORITHM
            if algorithm.id != id_:
                raise ValueError(f"module {id_} defines an algorithm with id {algorithm.id}")
            ALGORITHMS[id_] = algorithm
        except Exception as exc:
            FAILED[id_] = f"{type(exc).__name__}: {exc}"
            if not (isinstance(exc, ModuleNotFoundError) and exc.name == f"{__name__}.{id_}"):
                traceback.print_exc(file=sys.stderr)


_load()
