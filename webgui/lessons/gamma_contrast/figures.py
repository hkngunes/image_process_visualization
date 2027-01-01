"""Pictures for the lessons about gamma and contrast stretch."""

import numpy as np

from gamma_contrast import gamma_contrast
from gamma_contrast.gamma_contrast import _find_black, _find_white
from webgui.lessons import demo

BACK, BAR, BLUE, ORANGE = (22, 26, 30), (205, 210, 215), (60, 120, 255), (255, 140, 0)


def _histogram(image, cuts=()):
    """512 x 150: two columns per level, the highest bar at full height."""
    hist = np.bincount(image.ravel(), minlength=256)
    picture = np.full((150, 512, 3), BACK, np.uint8)
    for level, height in enumerate(np.round(hist / hist.max() * 140).astype(int)):
        picture[150 - height:, 2 * level:2 * level + 2] = BAR
    for level, colour in zip(cuts, (BLUE, ORANGE)):
        picture[:, 2 * level:2 * level + 2] = colour
    return picture


def text_histograms():
    """Input above, stretched output below."""
    image = demo("demo_9")
    hist = np.bincount(image.ravel(), minlength=256)
    before = _histogram(image, (_find_black(hist, 1), _find_white(hist, 1)))
    after = _histogram(gamma_contrast(image, 1, 1, 1))
    return np.vstack([before, np.full((10, 512, 3), 110, np.uint8), after])


def coins():
    """The same part of the coins with gamma 1 and gamma 4."""
    left, right = (gamma_contrast(demo("demo_7"), g, 1, 1)[195:275, 240:350] for g in (1, 4))
    return np.hstack([left, np.full((80, 4), 110, np.uint8), right])


def cat_channels():
    """The mistake to avoid: every channel stretched on its own."""
    image = demo("demo_4")
    return np.dstack([gamma_contrast(image[..., c], 1, 1, 1) for c in range(3)])
