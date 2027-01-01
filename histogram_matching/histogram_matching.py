"""Histogram matching (also called histogram specification).

Changes the levels of an image so that its histogram follows the histogram of
a target image:

1. Count how often each level (0-255) occurs in the input and in the target.
2. Turn both counts into cumulative shares: the fraction of pixels at or
   below each level.
3. For each input level, find the first target level whose share is at least
   as large. That gives a map from input levels to target levels.
4. Replace every pixel through the map.

Plain histogram equalization is the special case where the target histogram
is flat.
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


def _level_map(source_hist: np.ndarray, target_hist: np.ndarray) -> np.ndarray:
    """Find the target level that corresponds to each source level."""
    source_share = np.cumsum(source_hist) / np.sum(source_hist)
    target_share = np.cumsum(target_hist) / np.sum(target_hist)

    # Start with "no change", then settle the levels from dark to bright.
    mapping = np.arange(LEVELS)
    match = 0
    for level in range(LEVELS):
        # Shares only grow, so the search continues where it last stopped.
        while target_share[match] < source_share[level]:
            match += 1
        mapping[level] = match
    return mapping


def _match_channel(source: np.ndarray, target: np.ndarray, strength: float) -> np.ndarray:
    """Match one uint8 channel to another."""
    source_hist = np.bincount(source.ravel(), minlength=LEVELS)
    target_hist = np.bincount(target.ravel(), minlength=LEVELS)
    mapping = _level_map(source_hist, target_hist)

    matched = mapping[source]
    out = (1 - strength) * source + strength * matched
    return np.round(out).astype(np.uint8)


def match_histogram(
    image: np.ndarray,
    target: np.ndarray,
    mode: str = "rgb",
    strength: float = 1.0,
) -> np.ndarray:
    """Give ``image`` the histogram of ``target``.

    Args:
        image: ``uint8`` grayscale or RGB array.
        target: ``uint8`` grayscale or RGB array of any size.
        mode: ``"rgb"`` matches red, green and blue separately, so colours
            follow the target too. ``"luma"`` matches brightness only. If
            either image is grayscale, brightness is matched.
        strength: 0 keeps the input, 1 applies the full match.

    Returns:
        A ``uint8`` array with the same shape as ``image``.
    """
    for a in (image, target):
        if a.dtype != np.uint8:
            raise TypeError("match_histogram expects uint8 images")
        if a.size == 0 or not (a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 3)):
            raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if mode not in ("rgb", "luma"):
        raise ValueError("mode must be 'rgb' or 'luma'")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")

    if image.ndim == 2:
        return _match_channel(image, _luma(target), strength)

    if mode == "luma" or target.ndim == 2:
        y = _luma(image)
        y_new = _match_channel(y, _luma(target), strength)
        # Shifting R, G and B equally changes brightness but not colour.
        shift = y_new.astype(np.int16) - y
        out = image + shift[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)

    out = image.copy()
    for c in range(3):
        out[..., c] = _match_channel(image[..., c], target[..., c], strength)
    return out


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m histogram_matching", description="Match an image's histogram to a target image.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("target", help="Image whose histogram to copy")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--mode", choices=["rgb", "luma"], default="rgb")
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args()

    def load(path: str) -> np.ndarray:
        img = Image.open(path)
        if img.mode.startswith(("I", "F")):
            parser.error("only images with 8 bits per channel can be used")
        return np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))

    result = match_histogram(load(args.input), load(args.target), args.mode, args.strength)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
