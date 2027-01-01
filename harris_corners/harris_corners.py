"""Harris corner detector.

Imagine looking at the image through a small window. If the window moves a
little and the content stays the same, the area is flat. If it changes in one
direction only, there is an edge. If it changes in every direction, there is
a corner.

1. Measure how the brightness changes from left to right (x) and from top to
   bottom (y) at every pixel.
2. Multiply the changes: x * x, y * y and x * y.
3. Add up each product over a window around the pixel. Near pixels count more
   than far ones (Gaussian weights). The sums form a 2x2 matrix
   ``[[xx, xy], [xy, yy]]`` that describes the change in every direction.
4. Score = determinant - k * trace^2. It is positive at corners, negative
   along edges and close to zero in flat areas.
5. Keep pixels that have the highest score in their neighbourhood and reach
   the threshold. Mark them on the image, strongest first.
"""

from __future__ import annotations

import numpy as np

MAX_CORNERS = 300     # textured images could give thousands
MIN_SCORE = 1.0       # so that rounding errors in a flat image are not corners
MARKER_COLOUR = (255, 40, 40)


def _luma(image: np.ndarray) -> np.ndarray:
    """Brightness as float."""
    if image.ndim == 2:
        return image.astype(float)
    return 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]


def _gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Brightness change per pixel, left to right and top to bottom (Sobel)."""
    p = np.pad(gray, 1, mode="edge")
    right = p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]
    left = p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2]
    below = p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
    above = p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:]
    return (right - left) / 8, (below - above) / 8


def _window_weights(sigma: float) -> np.ndarray:
    """Gaussian weights that add up to 1."""
    radius = int(np.ceil(3 * sigma))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-(offsets**2) / (2 * sigma**2))
    return weights / weights.sum()


def _window_sum(product: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted sum over a window around every pixel.

    A 2-D Gaussian window can be split into a vertical and a horizontal pass.
    Each round adds one offset of the window, for all pixels at once.
    """
    height, width = product.shape
    radius = len(weights) // 2

    p = np.pad(product, ((radius, radius), (0, 0)), mode="edge")
    vertical = np.zeros_like(product)
    for i in range(len(weights)):
        vertical += weights[i] * p[i:i + height]

    p = np.pad(vertical, ((0, 0), (radius, radius)), mode="edge")
    total = np.zeros_like(product)
    for i in range(len(weights)):
        total += weights[i] * p[:, i:i + width]
    return total


def _corner_score(sum_xx: np.ndarray, sum_yy: np.ndarray, sum_xy: np.ndarray, k: float) -> np.ndarray:
    """Positive at corners, negative along edges, near zero in flat areas."""
    determinant = sum_xx * sum_yy - sum_xy * sum_xy
    trace = sum_xx + sum_yy
    return determinant - k * trace**2


def _highest_nearby(score: np.ndarray, reach: int) -> np.ndarray:
    """The highest score in the square around every pixel."""
    height, width = score.shape
    p = np.pad(score, reach, constant_values=-np.inf)
    rows = p[:height]
    for i in range(1, 2 * reach + 1):
        rows = np.maximum(rows, p[i:i + height])
    highest = rows[:, :width]
    for i in range(1, 2 * reach + 1):
        highest = np.maximum(highest, rows[:, i:i + width])
    return highest


def _pick_corners(score: np.ndarray, threshold: float, reach: int) -> list[tuple[int, int]]:
    """Positions (y, x) of the corners, strongest first."""
    limit = max(threshold * score.max(), MIN_SCORE)
    peaks = (score == _highest_nearby(score, reach)) & (score >= limit)
    peak_y, peak_x = np.nonzero(peaks)
    order = np.argsort(-score[peak_y, peak_x], kind="stable")

    # Neighbouring pixels can share the same highest score. Only the first
    # one counts, so every corner blocks the area around it.
    blocked = np.zeros(score.shape, dtype=bool)
    corners = []
    for i in order:
        y, x = int(peak_y[i]), int(peak_x[i])
        if blocked[y, x]:
            continue
        corners.append((y, x))
        blocked[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1] = True
        if len(corners) == MAX_CORNERS:
            break
    return corners


def _draw_marker(out: np.ndarray, y: int, x: int) -> None:
    """Draw a ring around a corner."""
    height, width = out.shape[:2]
    radius = max(5, min(height, width) // 50)
    top, left = max(0, y - radius - 1), max(0, x - radius - 1)
    area = out[top:y + radius + 2, left:x + radius + 2]
    rows = np.arange(area.shape[0])[:, None] + top - y
    cols = np.arange(area.shape[1]) + left - x
    area[np.abs(np.hypot(rows, cols) - radius) <= 1] = MARKER_COLOUR


def harris_corners(
    image: np.ndarray,
    k: float = 0.05,
    threshold: float = 0.03,
    sigma: float = 1.5,
) -> np.ndarray:
    """Mark the corners found in ``image``.

    Args:
        image: ``uint8`` grayscale or RGB array.
        k: How strictly edges are rejected, from 0 up to (not including)
            0.25, where no score can be positive any more.
        threshold: Lowest score that counts, as a share of the best score.
        sigma: Size of the window (standard deviation in pixels).

    Returns:
        A ``uint8`` RGB copy of ``image`` with a red ring around each corner,
        at most ``MAX_CORNERS``.
    """
    if image.dtype != np.uint8:
        raise TypeError("harris_corners expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if not 0 <= k < 0.25:
        raise ValueError("k must be at least 0 and below 0.25")
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be above 0 and at most 1")
    if not 0.3 <= sigma <= 50:
        raise ValueError("sigma must be between 0.3 and 50")

    change_x, change_y = _gradients(_luma(image))
    weights = _window_weights(sigma)
    sum_xx = _window_sum(change_x * change_x, weights)
    sum_yy = _window_sum(change_y * change_y, weights)
    sum_xy = _window_sum(change_x * change_y, weights)
    score = _corner_score(sum_xx, sum_yy, sum_xy, k)
    corners = _pick_corners(score, threshold, reach=int(np.ceil(2 * sigma)))

    out = image.copy() if image.ndim == 3 else np.stack([image] * 3, axis=-1)
    for y, x in corners:
        _draw_marker(out, y, x)
    return out


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m harris_corners", description="Mark the corners found in an image.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--k", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=0.03)
    parser.add_argument("--sigma", type=float, default=1.5)
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = harris_corners(image, args.k, args.threshold, args.sigma)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
