"""Canny edge detection.

Turns an image into thin, clean outlines, white on black:

1. Blur the brightness with a Gaussian, so that noise does not count as edges.
2. Measure the gradient: how fast, and in which direction, brightness changes
   at every pixel. Its length is the edge strength.
3. Thin the edges. A pixel stays only if it is stronger than its two
   neighbours along the gradient, which leaves lines one pixel wide.
4. Apply two thresholds. Pixels at or above ``high`` are strong and are edges
   for certain. Pixels between ``low`` and ``high`` are weak: they may be edges.
5. Track the edges. Starting from the strong pixels, weak pixels that touch an
   edge join it, round after round. Weak pixels never reached are dropped.

Two thresholds keep a faint stretch of a real outline, because it connects to
a strong one, while equally faint specks of noise disappear.
"""

from __future__ import annotations

import numpy as np

# The gradient direction is rounded to one of four lines through the pixel:
# 0, 45, 90 or 135 degrees. For each: the step (down, right) to the next pixel.
STEPS = ((0, 1), (1, 1), (1, 0), (1, -1))


def _luma(image: np.ndarray) -> np.ndarray:
    """Brightness as floats. Grayscale keeps its values."""
    if image.ndim == 2:
        return image.astype(float)
    return 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]


def _gaussian_kernel(sigma: float) -> np.ndarray:
    """Bell-shaped weights that add up to 1."""
    if sigma == 0:
        return np.ones(1)
    radius = int(np.ceil(3 * sigma))
    distance = np.arange(-radius, radius + 1)
    kernel = np.exp(-(distance**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)


def _blur(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Weighted average of the neighbours, first sideways, then up and down."""
    h, w = gray.shape
    radius = len(kernel) // 2

    padded = np.pad(gray, ((0, 0), (radius, radius)), "edge")
    sideways = np.zeros((h, w))
    for i in range(len(kernel)):
        sideways += kernel[i] * padded[:, i:i + w]

    padded = np.pad(sideways, ((radius, radius), (0, 0)), "edge")
    blurred = np.zeros((h, w))
    for i in range(len(kernel)):
        blurred += kernel[i] * padded[i:i + h]
    return blurred


def _gradient(blurred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Brightness change to the right, downwards, and its total strength."""
    padded = np.pad(blurred, 1, "edge")

    # Sobel: the difference of the two neighbours, averaged over three rows
    # (or columns) with weights 1, 2, 1.
    change = padded[:, 2:] - padded[:, :-2]
    grad_x = (change[:-2] + 2 * change[1:-1] + change[2:]) / 4
    change = padded[2:] - padded[:-2]
    grad_y = (change[:, :-2] + 2 * change[:, 1:-1] + change[:, 2:]) / 4

    # Rounding removes tiny calculation errors, so equal strengths compare equal.
    strength = np.round(np.hypot(grad_x, grad_y), 6)
    return grad_x, grad_y, strength


def _thin(strength: np.ndarray, grad_x: np.ndarray, grad_y: np.ndarray) -> np.ndarray:
    """Keep a pixel only where strength peaks along the gradient."""
    h, w = strength.shape
    angle = np.degrees(np.arctan2(grad_y, grad_x))
    nearest = np.round(angle / 45).astype(int) % len(STEPS)

    padded = np.pad(strength, 1)  # outside the image there is no edge
    thin = strength.copy()
    for direction in range(len(STEPS)):
        down, right = STEPS[direction]
        ahead = padded[1 + down:1 + down + h, 1 + right:1 + right + w]
        behind = padded[1 - down:1 - down + h, 1 - right:1 - right + w]
        # ">" on one side only: of two equal neighbours exactly one stays.
        peak = (strength > behind) & (strength >= ahead)
        thin[(nearest == direction) & ~peak] = 0
    return thin


def _threshold(thin: np.ndarray, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """Split the thinned pixels into strong and weak ones."""
    strong = (thin > 0) & (thin >= high)
    weak = (thin > 0) & (thin >= low) & ~strong
    return strong, weak


def _track(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
    """Grow the strong edges through the weak pixels that touch them."""
    # An empty border means every pixel has eight neighbours.
    edges = np.pad(strong, 1)
    waiting = np.pad(weak, 1)

    # Pixels are numbered row by row, so the neighbours of pixel n are n - 1,
    # n + 1, and the three around n - width and n + width.
    width = edges.shape[1]
    around = np.array([-width - 1, -width, -width + 1, -1,
                       1, width - 1, width, width + 1])

    newest = np.flatnonzero(edges)
    while newest.size > 0:
        neighbours = np.ravel(newest[:, None] + around)
        touched = neighbours[waiting.flat[neighbours]]
        newest = np.unique(touched)
        edges.flat[newest] = True
        waiting.flat[newest] = False
    return edges[1:-1, 1:-1]


def canny(
    image: np.ndarray,
    sigma: float = 1.4,
    low: float = 8.0,
    high: float = 40.0,
) -> np.ndarray:
    """Find the edges of ``image``.

    Args:
        image: ``uint8`` grayscale or RGB array. Colour images are reduced to
            their brightness first.
        sigma: Width of the blur in pixels. 0 turns the blur off.
        low: Edge strength a pixel needs to continue an edge.
        high: Edge strength a pixel needs to start an edge. Strength is
            measured in gray levels: without blur, a straight border between
            areas 50 levels apart has strength 50. A ``low`` above ``high``
            counts as equal to ``high``.

    Returns:
        A ``uint8`` grayscale array of the same height and width: 255 on edges,
        0 elsewhere.
    """
    if image.dtype != np.uint8:
        raise TypeError("canny expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if not 0 <= sigma < np.inf:
        raise ValueError("sigma must be 0 or more")
    if not (0 <= low < np.inf and 0 <= high < np.inf):
        raise ValueError("low and high must be 0 or more")

    gray = _luma(image)
    kernel = _gaussian_kernel(sigma)
    blurred = _blur(gray, kernel)
    grad_x, grad_y, strength = _gradient(blurred)
    thin = _thin(strength, grad_x, grad_y)
    strong, weak = _threshold(thin, min(low, high), high)
    edges = _track(strong, weak)
    return np.where(edges, 255, 0).astype(np.uint8)


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m canny", description="Find the edges of an image with the Canny method.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--sigma", type=float, default=1.4, help="blur width in pixels")
    parser.add_argument("--low", type=float, default=8.0, help="strength needed to continue an edge")
    parser.add_argument("--high", type=float, default=40.0, help="strength needed to start an edge")
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = canny(image, args.sigma, args.low, args.high)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
