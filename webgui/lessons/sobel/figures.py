"""In-between results and small test pictures for the lessons about Sobel edges."""

import numpy as np

from sobel.sobel import DISPLAY_GAIN, KERNEL_X, KERNEL_Y, _derivative, _direction_colours, _luma, sobel
from webgui.lessons import demo


def _change(id_: str, kernel: np.ndarray) -> np.ndarray:
    return _derivative(_luma(demo(id_)), kernel)


def _size(change: np.ndarray) -> np.ndarray:
    return np.round(np.minimum(np.abs(change) * DISPLAY_GAIN, 255)).astype(np.uint8)


def _signed(change: np.ndarray) -> np.ndarray:
    """No change is mid gray."""
    return np.clip(128 + 2 * change, 0, 255).round().astype(np.uint8)


def brick_sideways() -> np.ndarray:
    return _size(_change("demo_14", KERNEL_X))


def brick_downwards() -> np.ndarray:
    return _size(_change("demo_14", KERNEL_Y))


def moon_sideways() -> np.ndarray:
    return _signed(_change("demo_2", KERNEL_X))[20:270, 40:420]


def moon_downwards() -> np.ndarray:
    return _signed(_change("demo_2", KERNEL_Y))[20:270, 40:420]


def colour_wheel() -> np.ndarray:
    """The colour of each direction, seen from the centre."""
    y, x = np.mgrid[-100:101, -100:101].astype(float)
    radius = np.hypot(x, y)
    return _direction_colours(x, y, np.where((radius > 45) & (radius <= 98), 255, 0)).round().astype(np.uint8)


def two_discs() -> np.ndarray:
    """On green: a red disc of the same brightness, and a darker green one."""
    y, x = np.mgrid[:160, :320]
    image = np.full((160, 320, 3), (0, 102, 0), np.uint8)
    image[np.hypot(x - 85, y - 80) < 50] = (200, 0, 0)
    image[np.hypot(x - 235, y - 80) < 50] = (0, 40, 0)
    return image


def two_discs_edges() -> np.ndarray:
    return sobel(two_discs(), 0)


def disc_direction() -> np.ndarray:
    """The edge of a bright disc on dark ground, coloured by direction."""
    y, x = np.mgrid[:201, :201] - 100
    return sobel(np.where(np.hypot(x, y) < 70, 200, 60).astype(np.uint8), 10, "direction")
