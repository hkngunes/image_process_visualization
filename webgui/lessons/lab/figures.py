"""Pictures for the lessons about image processing in general."""

import numpy as np
from PIL import Image

from canny import canny
from clahe import clahe
from connected_components import label_components
from gamma_contrast import gamma_contrast
from gaussian_blur import gaussian_blur
from kmeans_segmentation import kmeans_segmentation
from median_filter import median_filter
from otsu_threshold import otsu_threshold
from unsharp_mask import unsharp_mask
from webgui.algorithms.base import as_gray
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


# The same photo with the size and the levels of earlier machines. Nothing else about them is imitated.

def _as_recorded(size: int, levels: int) -> np.ndarray:
    small = Image.fromarray(demo("demo_8")).resize((size, size), Image.Resampling.BOX)
    step = 255 / (levels - 1)
    rounded = np.round(np.round(np.asarray(small) / step) * step).astype(np.uint8)
    return np.asarray(Image.fromarray(rounded).resize((528, 528), Image.Resampling.NEAREST))


def five_levels_of_1921() -> np.ndarray:
    return _as_recorded(528, 5)


def scanner_of_1957() -> np.ndarray:
    return _as_recorded(176, 2)


def camera_of_1975() -> np.ndarray:
    return _as_recorded(100, 256)


def photo_of_today() -> np.ndarray:
    return _as_recorded(528, 256)


def same_gray_twice() -> np.ndarray:
    """Two squares of level 128, on a dark and on a light ground."""
    pixels = np.full((200, 480), 40, np.uint8)
    pixels[:, 240:] = 215
    pixels[65:135, 85:155] = pixels[65:135, 325:395] = 128
    return pixels


def retina_clear() -> np.ndarray:
    return clahe(demo("demo_6"), 3.0)


def page_in_black_and_white() -> np.ndarray:
    page = demo("demo_9")
    return otsu_threshold(_even_light(page, 20.0), 2)


def _histogram(image: np.ndarray) -> np.ndarray:
    """Bars for the 256 levels, two pixels wide, in groups of four levels."""
    counts = np.bincount(as_gray(image).ravel(), minlength=256).reshape(64, 4).sum(axis=1)
    heights = np.round(counts / counts.max() * 180).astype(int)
    rows = np.arange(200)[::-1, None]
    bars = np.repeat(rows < heights, 8, axis=1)
    bars[:, 7::8] = False
    return np.where(bars, 60, 225).astype(np.uint8)


def table_histogram() -> np.ndarray:
    return _histogram(demo("demo_1"))


def table_brighter_histogram() -> np.ndarray:
    return _histogram(table_brighter())


def _even_light(image: np.ndarray, sigma: float) -> np.ndarray:
    """Without the slow changes of the light, which a very wide blur shows."""
    light = gaussian_blur(image, 2 * int(np.ceil(1.9 * sigma)) - 1, sigma).astype(int)
    return np.clip(image.astype(int) - light + 100, 0, 255).astype(np.uint8)


def coins_even_light() -> np.ndarray:
    return _even_light(demo("demo_7"), 40.0)


def _pieces(image: np.ndarray, min_area: int) -> np.ndarray:
    """Blurred and split by one threshold, every piece in its own colour."""
    return label_components(otsu_threshold(gaussian_blur(image, 13, 2.0), 2), 8, 128, min_area)


def coins_split() -> np.ndarray:
    """In the photo as it is, the bright corner takes three coins with it."""
    return _pieces(demo("demo_7"), 1)


def coins_split_well() -> np.ndarray:
    """The same after the light was evened out, without small pieces."""
    return _pieces(coins_even_light(), 300)


def _spectrum_of_blur(shape: tuple[int, int]) -> np.ndarray:
    """What a Gaussian blur with sigma 2 leaves of each frequency."""
    down, across = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None]
    return np.exp(-2 * (np.pi * 2) ** 2 * (down**2 + across**2))


def _restored(balance: float) -> np.ndarray:
    blurred = camera_blurred()
    left = _spectrum_of_blur(blurred.shape)
    spectrum = np.fft.rfft2(blurred) * left / (left**2 + balance)
    return np.clip(np.round(np.fft.irfft2(spectrum, blurred.shape)), 0, 255).astype(np.uint8)


def camera_sharp() -> np.ndarray:
    return demo("demo_8")[:384, :384]


def camera_blurred() -> np.ndarray:
    """Blurred with sigma 2, with a little noise of deviation 2."""
    sharp = camera_sharp()
    soft = np.fft.irfft2(np.fft.rfft2(sharp) * _spectrum_of_blur(sharp.shape), sharp.shape)
    noise = np.random.default_rng(0).normal(0, 2, sharp.shape)
    return np.clip(np.round(soft + noise), 0, 255).astype(np.uint8)


def camera_divided() -> np.ndarray:
    """The blur undone by division alone."""
    return _restored(0.0)


def camera_restored() -> np.ndarray:
    return _restored(0.01)


def noisy_cat_soft() -> np.ndarray:
    return gaussian_blur(demo("demo_10"), 11, 1.5)


def noisy_cat_edges() -> np.ndarray:
    return canny(gaussian_blur(demo("demo_10"), 5, 0.5), 1.4, 8, 40)


def noisy_cat_soft_edges() -> np.ndarray:
    return canny(noisy_cat_soft(), 1.4, 8, 40)
