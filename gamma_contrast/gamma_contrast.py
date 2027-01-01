"""Contrast stretch and gamma correction.

Changes brightness with one curve that maps every input level (0-255) to an
output level:

1. Count how often each brightness level occurs.
2. Find the black point: walk up from level 0 and cut levels off as long as no
   more than ``low_cut`` percent of the pixels are lost. Find the white point
   the same way, down from level 255 with ``high_cut``.
3. Build the curve level by level. The contrast stretch gives the position
   between the black point (0) and the white point (1). Gamma then bends the
   curve without moving its two ends:

       out = in ** (1 / gamma)        (in and out between 0 and 1)

   A gamma above 1 brightens, below 1 darkens, and 1 keeps a straight line.
4. Replace every pixel through the curve.

Cutting off a few pixels matters because a single black and a single white
pixel would otherwise be enough to prevent any stretch.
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


def _find_black(hist: np.ndarray, low_cut: float) -> int:
    """Highest level with at most ``low_cut`` percent of the pixels below it."""
    allowed = np.sum(hist) * low_cut / 100
    black = 0
    lost = hist[0]  # pixels at or below black, lost if black moves up
    while lost <= allowed:
        black += 1
        lost += hist[black]
    return black


def _find_white(hist: np.ndarray, high_cut: float) -> int:
    """Lowest level with at most ``high_cut`` percent of the pixels above it."""
    allowed = np.sum(hist) * high_cut / 100
    white = LEVELS - 1
    lost = hist[white]
    while lost <= allowed:
        white -= 1
        lost += hist[white]
    return white


def _build_curve(black: int, white: int, gamma: float) -> np.ndarray:
    """The output level for each input level."""
    curve = np.arange(LEVELS)  # start with "no change"
    for level in range(LEVELS):
        position = (level - black) / (white - black)
        position = min(max(position, 0), 1)
        curve[level] = round(255 * position ** (1 / gamma))
    return curve


def gamma_contrast(
    image: np.ndarray,
    gamma: float = 1.3,
    low_cut: float = 1.0,
    high_cut: float = 1.0,
) -> np.ndarray:
    """Stretch the contrast of ``image`` and adjust its midtones.

    Args:
        image: ``uint8`` grayscale or RGB array. For RGB the cuts come from the
            brightness, and all three channels go through the same curve.
            A curve per channel would remove or add a colour cast.
        gamma: Above 1 brightens, below 1 darkens, 1 changes nothing.
        low_cut: Percent of the pixels that may turn black, 0 to below 100.
            With 0 the darkest level in the image is the black point.
        high_cut: Percent of the pixels that may turn white, likewise.

    Returns:
        A ``uint8`` array with the same shape as ``image``. If the cuts leave
        no range to stretch, as in an image of a single level, only gamma is
        applied.
    """
    if image.dtype != np.uint8:
        raise TypeError("gamma_contrast expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if not 0 < gamma < np.inf:
        raise ValueError("gamma must be above 0")
    if not (0 <= low_cut < 100 and 0 <= high_cut < 100):
        raise ValueError("low_cut and high_cut must be from 0 to below 100")

    hist = np.bincount(_luma(image).ravel(), minlength=LEVELS)
    black = _find_black(hist, low_cut)
    white = _find_white(hist, high_cut)
    if black >= white:
        black, white = 0, LEVELS - 1  # nothing to stretch, keep the full range

    curve = _build_curve(black, white, gamma)
    return curve[image].astype(np.uint8)


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m gamma_contrast", description="Stretch contrast and adjust gamma.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--gamma", type=float, default=1.3, help="above 1 brightens, below 1 darkens")
    parser.add_argument("--low-cut", type=float, default=1.0, help="percent of pixels that may turn black")
    parser.add_argument("--high-cut", type=float, default=1.0, help="percent of pixels that may turn white")
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = gamma_contrast(image, args.gamma, args.low_cut, args.high_cut)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
