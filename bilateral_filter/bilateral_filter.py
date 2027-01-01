"""Bilateral filter: smooths noise but keeps edges sharp.

Like a Gaussian blur, every pixel becomes a weighted average of the pixels
around it. Here a neighbour's weight depends on two things:

    spatial weight = exp(-distance^2 / (2 * spatial_sigma^2))
    colour weight  = exp(-colour difference^2 / (2 * colour_sigma^2))

Across an edge the colour difference is large, so the weight drops to almost
nothing and the two sides do not mix.

1. List the offsets of the window, a disc around the pixel, from the centre
   outwards.
2. Pad the image by repeating its border pixels, so that every pixel has all
   its neighbours.
3. For one offset at a time, look at that neighbour of every pixel at once
   and measure how much its colour differs.
4. Multiply the spatial weight and the colour weight.
5. Move the average of each pixel towards its neighbour. The step is the new
   weight divided by the sum of all weights so far, which gives exactly the
   weighted average of the neighbours seen up to then.
"""

from __future__ import annotations

import math

import numpy as np


def _window_offsets(spatial_sigma: float) -> np.ndarray:
    """Offsets (dy, dx) within two sigmas of the centre, the nearest first."""
    # Farther out the spatial weight is below 0.14 and only costs time.
    radius = int(np.ceil(2 * spatial_sigma))
    dy, dx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    offsets = np.stack([dy.ravel(), dx.ravel()], axis=1)
    distance2 = np.sum(offsets**2, axis=1)
    order = np.argsort(distance2, kind="stable")
    inside = distance2[order] <= radius**2
    return offsets[order][inside]


def _colour_difference2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared colour difference per pixel, averaged over the channels.

    One value for all channels, so red, green and blue get the same weight and
    no false colours appear at edges. The mean makes a sigma act equally on
    gray and RGB images.
    """
    difference = a - b
    return np.einsum("chw,chw->hw", difference, difference) / len(a)


def _weighted_average(channels: np.ndarray, offsets: np.ndarray,
                      spatial_sigma: float, colour_sigma: float) -> np.ndarray:
    """Average each pixel with its neighbours, one offset at a time."""
    _, height, width = channels.shape
    radius = int(offsets.max())
    padded = np.pad(channels, ((0, 0), (radius, radius), (radius, radius)), mode="edge")

    average = channels.copy()
    weight_sum = np.zeros((height, width), dtype=np.float32)
    for dy, dx in offsets.tolist():
        top, left = radius + dy, radius + dx
        neighbour = padded[:, top:top + height, left:left + width]
        spatial_weight = math.exp(-(dy**2 + dx**2) / (2 * spatial_sigma**2))
        difference2 = _colour_difference2(neighbour, channels)
        colour_weight = np.exp(-difference2 / (2 * colour_sigma**2))
        weight = spatial_weight * colour_weight
        weight_sum += weight
        average += (neighbour - average) * (weight / weight_sum)
    return average


def bilateral_filter(
    image: np.ndarray,
    spatial_sigma: float = 3.0,
    colour_sigma: float = 40.0,
) -> np.ndarray:
    """Smooth ``image`` without blurring its edges.

    Args:
        image: ``uint8`` grayscale or RGB array.
        spatial_sigma: Reach of the filter in pixels. The window is a disc
            with a radius of two sigmas, rounded up.
        colour_sigma: How different a neighbour may be, in levels (0-255),
            and still count. Large values approach a plain Gaussian blur.

    Returns:
        A ``uint8`` array with the same shape as ``image``.
    """
    if image.dtype != np.uint8:
        raise TypeError("bilateral_filter expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if not (0.1 <= spatial_sigma < np.inf and 0.1 <= colour_sigma < np.inf):
        raise ValueError("spatial_sigma and colour_sigma must be at least 0.1")

    # Channels first: (1 or 3, height, width).
    pixels = image[..., None] if image.ndim == 2 else image
    channels = np.moveaxis(pixels, 2, 0).astype(np.float32)

    offsets = _window_offsets(spatial_sigma)
    average = _weighted_average(channels, offsets, spatial_sigma, colour_sigma)

    out = np.clip(np.round(average), 0, 255).astype(np.uint8)
    return np.moveaxis(out, 0, 2).reshape(image.shape)


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m bilateral_filter", description="Smooth an image but keep its edges.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--spatial-sigma", type=float, default=3.0)
    parser.add_argument("--colour-sigma", type=float, default=40.0)
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = bilateral_filter(image, args.spatial_sigma, args.colour_sigma)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
