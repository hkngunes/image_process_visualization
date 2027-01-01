"""Pictures for the lessons about the Gaussian blur."""

import numpy as np

from gaussian_blur import gaussian_blur
from gaussian_blur.gaussian_blur import _blur_sideways, _blur_up_and_down, _gaussian_weights
from webgui.lessons import demo


def _passes(number: int) -> np.ndarray:
    """A rectangle with a hole after 0, 1 or 2 passes with size 37 and sigma 6."""
    pixels = demo("demo_11")[16:144, 250:460, None].astype(float)
    weights = _gaussian_weights(37, 6.0)
    for blur in (_blur_sideways, _blur_up_and_down)[:number]:
        pixels = blur(pixels, weights)
    return np.round(pixels[..., 0]).astype(np.uint8)


def pass_0() -> np.ndarray:
    return _passes(0)


def pass_1() -> np.ndarray:
    return _passes(1)


def pass_2() -> np.ndarray:
    return _passes(2)


def _rings() -> np.ndarray:
    """Rings that get finer outwards: r / 480 waves per pixel at a distance of r pixels."""
    y, x = np.ogrid[-150:151, -150:151]
    return np.round(127.5 + 127.5 * np.cos(np.pi * (x * x + y * y) / 480)).astype(np.uint8)


def _inner(image: np.ndarray) -> np.ndarray:
    return image[30:-30, 30:-30]  # without the influence of the border


def rings() -> np.ndarray:
    return _inner(_rings())


def rings_average() -> np.ndarray:
    """Plain average over 9 x 9 pixels: a bell much wider than the kernel has equal weights."""
    return _inner(gaussian_blur(_rings(), 9, 1000.0))


def rings_gauss() -> np.ndarray:
    """Gaussian with the same spread: the variance of 9 equal weights is (9 * 9 - 1) / 12."""
    return _inner(gaussian_blur(_rings(), 17, (80 / 12) ** 0.5))


def border_repeated() -> np.ndarray:
    return gaussian_blur(demo("demo_8"), 51, 8.0)[:200, :200]


def border_black() -> np.ndarray:
    """The same blur with black pixels outside the image."""
    return gaussian_blur(np.pad(demo("demo_8"), 25), 51, 8.0)[25:225, 25:225]
