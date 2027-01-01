"""Gaussian blur, the classic example of a convolution.

Convolution means: lay a small grid of weights (the kernel) over a pixel,
multiply every pixel under it by the weight on top of it, and add up the
products. The sum is the new pixel. Then move the kernel to the next pixel.
Other weights give other effects, such as sharpening or finding edges.

(Strictly speaking, convolution flips the kernel first. A Gaussian kernel is
symmetric, so flipping changes nothing.)

The weights of a Gaussian blur follow a bell curve: the pixel itself counts
most and far neighbours count little. That softens the image.

1. Compute the weights and scale them to add up to 1, so that the image gets
   neither brighter nor darker.
2. Blur every row sideways: each pixel becomes the weighted average of its
   neighbours to the left and right.
3. Blur the result up and down in the same way.

Why two passes are enough: the 2-D bell curve is the product of two 1-D ones,
``exp(-(x*x + y*y) / s) = exp(-x*x / s) * exp(-y*y / s)``. The weight of a
pixel in the 2-D kernel is therefore its sideways weight times its up-and-down
weight, and applying these one after the other gives the same sum. For a
21x21 kernel that takes 21 + 21 = 42 multiplications per pixel, not 441.

At the border, the kernel hangs over the edge. The missing pixels are filled
in by repeating the nearest border pixel.
"""

from __future__ import annotations

import numpy as np


def _gaussian_weights(size: int, sigma: float) -> np.ndarray:
    """The bell curve at ``size`` whole-pixel distances, adding up to 1."""
    distance = np.arange(size) - size // 2
    weights = np.exp(-(distance**2) / (2 * sigma**2))
    return weights / weights.sum()


def _blur_sideways(pixels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Replace each pixel by the weighted average along its row."""
    height, width, _ = pixels.shape
    size = len(weights)
    radius = size // 2
    padded = np.pad(pixels, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    # Column x lists the pixels of a padded row that the kernel covers at x.
    under_kernel = np.arange(size)[:, None] + np.arange(width)

    blurred = np.zeros_like(pixels)
    for y in range(height):
        neighbours = padded[y][under_kernel]  # size x width x colours
        products = neighbours * weights[:, None, None]
        blurred[y] = products.sum(axis=0)
    return blurred


def _blur_up_and_down(pixels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Replace each pixel by the weighted average along its column."""
    height = pixels.shape[0]
    size = len(weights)
    radius = size // 2
    padded = np.pad(pixels, ((radius, radius), (0, 0), (0, 0)), mode="edge")

    blurred = np.zeros_like(pixels)
    for y in range(height):
        neighbours = padded[y:y + size]  # size x width x colours
        products = neighbours * weights[:, None, None]
        blurred[y] = products.sum(axis=0)
    return blurred


def gaussian_blur(image: np.ndarray, size: int = 31, sigma: float = 5.0) -> np.ndarray:
    """Blur ``image`` with a Gaussian kernel.

    Args:
        image: ``uint8`` grayscale or RGB array.
        size: Width and height of the kernel in pixels, an odd number so that
            it has a middle. About ``6 * sigma + 1`` holds the whole bell.
        sigma: Width of the bell curve in pixels. Larger blurs more.

    Returns:
        A ``uint8`` array with the same shape as ``image``.
    """
    if image.dtype != np.uint8:
        raise TypeError("gaussian_blur expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if size < 1 or size % 2 != 1:
        raise ValueError("size must be a positive odd number")
    if not sigma >= 0.1:
        raise ValueError("sigma must be at least 0.1")

    weights = _gaussian_weights(size, sigma)
    height, width = image.shape[:2]
    pixels = image.reshape(height, width, -1).astype(float)  # gray has 1 colour
    sideways = _blur_sideways(pixels, weights)
    both = _blur_up_and_down(sideways, weights)
    return np.round(both).astype(np.uint8).reshape(image.shape)


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m gaussian_blur", description="Blur an image with a Gaussian kernel.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--size", type=int, default=31, help="Kernel size, an odd number")
    parser.add_argument("--sigma", type=float, default=5.0)
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = gaussian_blur(image, args.size, args.sigma)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
