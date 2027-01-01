"""Pictures for the lessons about k-means: the colours of the cat as points, before and after."""

from functools import lru_cache

import numpy as np

from kmeans_segmentation import kmeans_segmentation
from webgui.lessons import demo

SIDE, MARGIN = 384, 14  # red to the right and blue up, both from 0 to 255


@lru_cache(maxsize=None)
def _run(k: int):
    """Input, output, and starting and final centres, as the algorithm finds them."""
    image = demo("demo_4")
    # The module itself is hidden behind the function of the same name.
    choose_start = kmeans_segmentation.__globals__["_choose_start"]
    start = choose_start(image.astype(np.float32), k)  # small enough to be used without a grid
    output = kmeans_segmentation(image, k, 100)  # stands still after 68 rounds
    return image, output, start


def _position(colours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of colours in the plane."""
    scaled = np.round(np.asarray(colours, float) * (SIDE - 1 - 2 * MARGIN) / 255).astype(int)
    return SIDE - 1 - MARGIN - scaled[:, 2], MARGIN + scaled[:, 0]


def _plane(paint: np.ndarray, centres: np.ndarray) -> np.ndarray:
    picture = np.full((SIDE, SIDE, 3), 70, np.uint8)
    y, x = _position(_run(8)[0].reshape(-1, 3))
    paint = paint.reshape(-1, 3)
    for dy in (0, 1):
        for dx in (0, 1):
            picture[np.minimum(y + dy, SIDE - 1), np.minimum(x + dx, SIDE - 1)] = paint
    for row, column, colour in zip(*_position(centres), centres):
        for radius, value in ((11, 255), (8, colour)):
            picture[max(0, row - radius):row + radius + 1, max(0, column - radius):column + radius + 1] = value
    return picture


def plane_start() -> np.ndarray:
    image, _, start = _run(8)
    return _plane(image, start)


def plane_end() -> np.ndarray:
    _, output, _ = _run(8)
    return _plane(output, np.unique(output.reshape(-1, 3), axis=0))
