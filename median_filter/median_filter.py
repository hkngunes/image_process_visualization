"""Median filter: removes specks but keeps edges sharp.

Every pixel is replaced by the middle one of the sorted values around it:

1. Pad the image by repeating its border pixels, so that every pixel has a
   full window around it.
2. Go through the image row by row. Collect the size x size values in the
   window of every pixel of the row.
3. Sort the values of each window.
4. Take the middle one, the median, as the new pixel.

A black or white speck ends up at one end of the sorted values, never in the
middle, as long as specks fill less than half of the window. An average would
mix the speck into its neighbours instead. An edge stays sharp because the
median is always a value that really occurs on one of its sides.

Red, green and blue are sorted separately, so a new pixel can combine values
of different neighbours.
"""

from __future__ import annotations

import numpy as np


def _median_row(band: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """New values for one row. ``band`` holds the rows its windows cover."""
    width, size = columns.shape
    picked = band[:, columns]  # (window row, pixel, window column, channel)
    # Put the values of each window next to each other: (pixel, channel, value).
    windows = picked.transpose(1, 3, 0, 2).reshape(width, -1, size * size)
    ordered = np.sort(windows, axis=2)
    return ordered[:, :, size * size // 2]


def median_filter(image: np.ndarray, size: int = 5) -> np.ndarray:
    """Replace every pixel of ``image`` by the median of its window.

    Args:
        image: ``uint8`` grayscale or RGB array. Colour channels are filtered
            separately.
        size: Width and height of the window, an odd number. 1 changes nothing.

    Returns:
        A ``uint8`` array with the same shape as ``image``.
    """
    if image.dtype != np.uint8:
        raise TypeError("median_filter expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if size < 1 or size % 2 != 1:
        raise ValueError("size must be a positive odd number")

    height, width = image.shape[:2]
    radius = size // 2
    pixels = image.reshape(height, width, -1)  # gray becomes one channel
    padded = np.pad(pixels, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    # NumPy sorts many short lists of 16-bit numbers several times faster.
    padded = padded.astype(np.int16)
    # Row x lists the padded columns that the window of pixel x covers.
    columns = np.arange(width)[:, None] + np.arange(size)

    out = pixels.copy()
    for y in range(height):
        out[y] = _median_row(padded[y:y + size], columns)
    return out.reshape(image.shape)


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m median_filter", description="Remove specks from an image with a median filter.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--size", type=int, default=5, help="Odd width of the window in pixels")
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    Image.fromarray(median_filter(image, args.size)).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
