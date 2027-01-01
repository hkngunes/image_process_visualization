"""Sobel edge detection.

Shows where the brightness of an image changes, how much, and which way:

1. Slide a 3x3 kernel over the image that subtracts the left neighbours of
   each pixel from the right ones. The result is the horizontal derivative:
   zero in flat areas, positive where it gets brighter to the right, negative
   where it gets darker.
2. Do the same from top to bottom with the kernel turned on its side.
3. Combine both into the edge strength, the length of the arrow (dx, dy).
4. Set strengths below the threshold to zero.
5. Show the strength as brightness, or colour each edge by the direction in
   which the image gets brighter.

Sliding a kernel over the image is the same as shifting the whole image by one
pixel at a time and adding the copies up, each times one weight of the kernel.
"""

from __future__ import annotations

import numpy as np

# The middle row counts double, because it is closest to the pixel.
KERNEL_X = np.array([[-1, 0, 1],
                     [-2, 0, 2],
                     [-1, 0, 1]])
KERNEL_Y = KERNEL_X.T

# The positive weights of a kernel add up to 4. Dividing by it gives strengths
# in gray levels: a straight border between areas 50 levels apart has 50.
WEIGHT_SUM = 4

# Most edges are much weaker than 255, so strengths are doubled for display.
# From 128 levels on, an edge is shown at full brightness.
DISPLAY_GAIN = 2


def _luma(image: np.ndarray) -> np.ndarray:
    """Brightness as floats. Grayscale keeps its values."""
    if image.ndim == 2:
        return image.astype(float)
    return 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]


def _derivative(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Weighted sum of the 3x3 neighbours of every pixel."""
    h, w = gray.shape
    padded = np.pad(gray, 1, "edge")  # repeat the border pixels
    total = np.zeros((h, w))
    for cell in range(9):
        row, col = divmod(cell, 3)  # the nine kernel cells, row by row
        neighbour = padded[row:row + h, col:col + w]
        total += kernel[row, col] * neighbour
    # Rounding removes tiny calculation errors, so flat areas are exactly 0.
    return np.round(total / WEIGHT_SUM, 6)


def _direction_colours(dx: np.ndarray, dy: np.ndarray, brightness: np.ndarray) -> np.ndarray:
    """Colour of the direction (dx, dy), as bright as ``brightness`` (0-255).

    The colours go around the colour circle: red points right, then clockwise
    yellow-green down, cyan left and violet up.
    """
    sixth = np.arctan2(dy, dx) / (2 * np.pi) * 6  # position on the circle, 6 is a full turn
    colours = np.zeros((*dx.shape, 3))
    for channel in range(3):
        # Red, green and blue peak a third of the circle apart, and fade out
        # with the distance from their peak.
        distance = np.abs((sixth - 2 * channel + 3) % 6 - 3)
        colours[..., channel] = np.clip(2 - distance, 0, 1) * brightness
    return colours


def sobel(image: np.ndarray, threshold: float = 10.0, output: str = "strength") -> np.ndarray:
    """Find the edges of ``image``.

    Args:
        image: ``uint8`` grayscale or RGB array. Colour images are reduced to
            their brightness first.
        threshold: Edges weaker than this become black. Measured in gray
            levels: a straight border between areas 50 levels apart has
            strength 50. 0 keeps everything.
        output: ``"strength"`` shows stronger edges brighter, at twice their
            strength and at most 255. ``"direction"`` also gives them a colour
            for the direction in which the image gets brighter.

    Returns:
        A ``uint8`` array of the same height and width, grayscale for
        ``"strength"`` and RGB for ``"direction"``.
    """
    if image.dtype != np.uint8:
        raise TypeError("sobel expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if not 0 <= threshold < np.inf:
        raise ValueError("threshold must be 0 or more")
    if output not in ("strength", "direction"):
        raise ValueError("output must be 'strength' or 'direction'")

    gray = _luma(image)
    dx = _derivative(gray, KERNEL_X)
    dy = _derivative(gray, KERNEL_Y)
    strength = np.sqrt(dx**2 + dy**2)

    kept = np.where(strength >= threshold, strength, 0)
    shown = np.minimum(kept * DISPLAY_GAIN, 255)
    if output == "direction":
        shown = _direction_colours(dx, dy, shown)
    return np.round(shown).astype(np.uint8)


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m sobel", description="Find the edges of an image with the Sobel kernels.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--threshold", type=float, default=10.0, help="weakest edge to keep")
    parser.add_argument("--show", choices=["strength", "direction"], default="strength")
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = sobel(image, args.threshold, args.show)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
