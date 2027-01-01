"""Pictures for the lessons about the median filter."""

import numpy as np

from median_filter import median_filter
from webgui.lessons import demo


def _average(image, size=5):
    """The plain average of the same window, to compare with the median."""
    height, width = image.shape
    padded = np.pad(image.astype(float), size // 2, mode="edge")
    total = sum(padded[y:y + height, x:x + width] for y in range(size) for x in range(size))
    return np.round(total / size ** 2).astype(np.uint8)


def _shoulder(image):
    """Where the dark coat meets the bright sky."""
    return image[100:148, 74:122]


def edge_specks():
    return _shoulder(demo("demo_12"))


def edge_average():
    return _shoulder(_average(demo("demo_12")))


def edge_median():
    return _shoulder(median_filter(demo("demo_12"), 5))


def _half_specks():
    """The camera photo with half of its pixels turned black or white."""
    image = demo("demo_8").copy()
    chance = np.random.default_rng(0).random(image.shape)
    image[chance < .25] = 0
    image[chance >= .75] = 255
    return image


def _head(image):
    return image[50:210, 170:330]


def half_specks():
    return _head(_half_specks())


def half_size3():
    return _head(median_filter(_half_specks(), 3))


def half_size7():
    return _head(median_filter(_half_specks(), 7))
