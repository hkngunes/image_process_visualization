"""Pictures for the lessons about the bilateral filter."""

import numpy as np

from bilateral_filter import bilateral_filter
from webgui.lessons import demo

NO_COLOUR = 1e5  # a colour sigma so large that only the distance counts
ZOOM = 12


def _eye(image):
    return image[70:190, 110:270]


def eye_noisy():
    return _eye(demo("demo_10"))


def eye_blurred():
    return _eye(bilateral_filter(demo("demo_10"), 3, NO_COLOUR))


def eye_filtered():
    return _eye(bilateral_filter(demo("demo_10")))


# The window around one pixel of the coat in demo_8, right at the edge to the sky.
Y, X, RADIUS = 176, 56, 6


def _window():
    return demo("demo_8")[Y - RADIUS:Y + RADIUS + 1, X - RADIUS:X + RADIUS + 1]


def _spatial_weight():
    dy, dx = np.mgrid[-RADIUS:RADIUS + 1, -RADIUS:RADIUS + 1]
    distance2 = dy**2 + dx**2
    return np.exp(-distance2 / (2 * 3.0**2)) * (distance2 <= RADIUS**2)


def _colour_weight():
    window = _window().astype(float)
    return np.exp(-(window - window[RADIUS, RADIUS])**2 / (2 * 40.0**2))


def _cells(values):
    return np.kron(np.round(values).astype(np.uint8), np.ones((ZOOM, ZOOM), dtype=np.uint8))


def window():
    return _cells(_window())


def weight_spatial():
    return _cells(255 * _spatial_weight())


def weight_colour():
    return _cells(255 * _colour_weight())


def weight_both():
    return _cells(255 * _spatial_weight() * _colour_weight())


def _removed(colour_sigma):
    """What the filter took away from the coins, three times as strong, gray where nothing."""
    coins = demo("demo_7")
    difference = coins.astype(float) - bilateral_filter(coins, 3, colour_sigma)
    return np.clip(128 + 3 * difference, 0, 255).astype(np.uint8)


def removed_by_blur():
    return _removed(NO_COLOUR)


def removed_by_bilateral():
    return _removed(40)
