"""Pictures for the lessons about image processing in general."""

import numpy as np

from canny import canny
from gamma_contrast import gamma_contrast
from gaussian_blur import gaussian_blur
from kmeans_segmentation import kmeans_segmentation
from median_filter import median_filter
from unsharp_mask import unsharp_mask
from webgui.lessons import demo


def cat_eye() -> np.ndarray:
    return demo("demo_4")[100:196, 285:381]


def eye_pixels() -> np.ndarray:
    """So few pixels that each can be seen."""
    return cat_eye()[24:44, 30:50]


def table_brighter() -> np.ndarray:
    return gamma_contrast(demo("demo_1"), 1.3, 1.0, 1.0)


def coffee_brighter() -> np.ndarray:
    return np.clip(demo("demo_5").astype(int) + 60, 0, 255).astype(np.uint8)


def coffee_soft() -> np.ndarray:
    return gaussian_blur(demo("demo_5"), 25, 4.0)


def coffee_outlines() -> np.ndarray:
    return canny(demo("demo_5"), 2.0, 8, 30)


def coffee_regions() -> np.ndarray:
    return kmeans_segmentation(demo("demo_5"), 4, 30)


def clean_then_sharpen() -> np.ndarray:
    return unsharp_mask(median_filter(demo("demo_12"), 3), 2.0, 2.0, 2)[60:260, 120:380]


def sharpen_then_clean() -> np.ndarray:
    return median_filter(unsharp_mask(demo("demo_12"), 2.0, 2.0, 2), 3)[60:260, 120:380]


def red_part() -> np.ndarray:
    return demo("demo_5")[..., 0]


def green_part() -> np.ndarray:
    return demo("demo_5")[..., 1]


def blue_part() -> np.ndarray:
    return demo("demo_5")[..., 2]


def _rings(size: int) -> np.ndarray:
    """Rings that get finer towards the outside."""
    y, x = np.mgrid[:size, :size] - size / 2
    return 127.5 + 127.5 * np.cos(np.pi * (x**2 + y**2) / (2.5 * size))


def rings_skipped() -> np.ndarray:
    """Every fourth pixel of a large picture."""
    return _rings(1200)[::4, ::4].round().astype(np.uint8)


def rings_averaged() -> np.ndarray:
    """The average of every block of 4 × 4 pixels."""
    return _rings(1200).reshape(300, 4, 300, 4).mean(axis=(1, 3)).round().astype(np.uint8)


def _levels(count: int) -> np.ndarray:
    step = 255 / (count - 1)
    return np.round(np.round(demo("demo_8") / step) * step).astype(np.uint8)


def sixteen_levels() -> np.ndarray:
    return _levels(16)


def four_levels() -> np.ndarray:
    return _levels(4)
