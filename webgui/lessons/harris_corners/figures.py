"""Pictures for the lessons about Harris corners."""

import numpy as np
from PIL import Image, ImageDraw

from harris_corners import harris_corners
from harris_corners.harris_corners import _corner_score, _gradients, _luma, _window_sum, _window_weights
from webgui.algorithms.harris_corners import _score_picture
from webgui.lessons import demo


def views() -> np.ndarray:
    """What is seen through a small window on a flat area, an edge and a corner of the chessboard."""
    board = demo("demo_15")
    picture = np.full((21, 67, 3), (15, 24, 20), dtype=np.uint8)  # the gaps are as dark as the page
    for i, (y, x) in enumerate(((155, 190), (155, 170), (139, 170))):
        picture[:, 23 * i:23 * i + 21] = board[y - 10:y + 11, x - 10:x + 11]
    return picture


def score() -> np.ndarray:
    """Corners yellow, edges blue, flat areas black."""
    x, y = _gradients(_luma(demo("demo_15")))
    weights = _window_weights(1.5)
    return _score_picture(_corner_score(*(_window_sum(p, weights) for p in (x * x, y * y, x * y)), 0.05))


def rounded() -> np.ndarray:
    """Squares with corners of radius 2 and 10, drawn at four times the size."""
    image = Image.new("L", (1280, 640), 50)
    for left, radius in ((160, 2), (800, 10)):
        ImageDraw.Draw(image).rounded_rectangle((left, 160, left + 319, 479), radius * 4, fill=200)
    return harris_corners(np.array(image.resize((320, 160), Image.BOX)))


def _brick() -> np.ndarray:
    return demo("demo_14")[:256, :256].copy()


def brick() -> np.ndarray:
    return harris_corners(_brick())


def brick_with_sign() -> np.ndarray:
    """The same bricks with a black and white square."""
    image = _brick()
    image[100:150, 100:150] = 0
    image[110:140, 110:140] = 255
    return harris_corners(image)


def turned() -> np.ndarray:
    """The chessboard turned by 30 degrees, on gray, with its corners."""
    image = Image.fromarray(demo("demo_15"))
    return harris_corners(np.array(image.rotate(30, Image.BICUBIC, expand=True, fillcolor=(206, 211, 219))))


def slanted() -> np.ndarray:
    """A straight slanted edge that runs out of the image."""
    rows, columns = np.mgrid[:80, :80]
    return harris_corners(np.where(rows * 0.5 + columns < 60, 40, 200).astype(np.uint8))
