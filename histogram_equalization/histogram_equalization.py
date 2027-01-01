"""Histogram equalization.

Spreads the levels of an image so that all of them are used about equally
often. That brings out detail in dark, bright or low-contrast images:

1. Count how often each level (0-255) occurs.
2. Add the counts up from dark to bright. The cumulative count of a level is
   the number of pixels at or below it.
3. Turn each cumulative count into a new level:

       new level = 255 * (cumulative - darkest) / (pixels - darkest)

   where "darkest" is the count of the darkest level in the image. That level
   becomes 0 and the brightest becomes 255. Levels with many pixels move far
   apart from the next one, rare levels move close together.
4. Replace every pixel through this map.

An image with a single level has nothing to spread and stays as it is.
"""

from __future__ import annotations

import numpy as np

LEVELS = 256


def _luma(image: np.ndarray) -> np.ndarray:
    """Brightness of an RGB image as uint8. Grayscale passes through."""
    if image.ndim == 2:
        return image
    y = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    return np.round(y).astype(np.uint8)


def _level_map(histogram: np.ndarray) -> np.ndarray:
    """Find the new level for each level."""
    cumulative = np.cumsum(histogram)
    pixels = cumulative[-1]
    darkest = histogram[histogram > 0][0]

    # Start with "no change", then settle the levels from dark to bright.
    mapping = np.arange(LEVELS)
    if darkest == pixels:
        return mapping  # a single level, and the formula would divide by zero
    for level in range(LEVELS):
        # Below the darkest level the cumulative count is still 0.
        pixels_below = max(cumulative[level] - darkest, 0)
        share = pixels_below / (pixels - darkest)
        mapping[level] = round(share * (LEVELS - 1))
    return mapping


def _equalize_channel(channel: np.ndarray, strength: float) -> np.ndarray:
    """Equalize one uint8 channel."""
    histogram = np.bincount(channel.ravel(), minlength=LEVELS)
    mapping = _level_map(histogram)

    equalized = mapping[channel]
    out = (1 - strength) * channel + strength * equalized
    return np.round(out).astype(np.uint8)


def equalize_histogram(
    image: np.ndarray,
    mode: str = "luma",
    strength: float = 1.0,
) -> np.ndarray:
    """Spread the histogram of ``image`` over all levels.

    Args:
        image: ``uint8`` grayscale or RGB array.
        mode: ``"luma"`` equalizes brightness only and keeps the hue, but
            strongly brightened colours look paler. ``"rgb"`` equalizes red,
            green and blue separately, which also shifts the colours.
            Grayscale images ignore this.
        strength: 0 keeps the input, 1 applies the full equalization.

    Returns:
        A ``uint8`` array with the same shape as ``image``.
    """
    if image.dtype != np.uint8:
        raise TypeError("equalize_histogram expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if mode not in ("luma", "rgb"):
        raise ValueError("mode must be 'luma' or 'rgb'")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")

    if image.ndim == 2:
        return _equalize_channel(image, strength)

    if mode == "luma":
        y = _luma(image)
        y_new = _equalize_channel(y, strength)
        # Shifting R, G and B equally changes brightness but not hue.
        shift = y_new.astype(np.int16) - y
        out = image + shift[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)

    out = image.copy()
    for c in range(3):
        out[..., c] = _equalize_channel(image[..., c], strength)
    return out


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m histogram_equalization", description="Spread an image's histogram over all levels.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--mode", choices=["luma", "rgb"], default="luma")
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = equalize_histogram(image, args.mode, args.strength)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
