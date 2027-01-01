"""Hough transform: finds straight lines by letting edge points vote.

A line is described by the angle of its normal and its distance from the
image centre: ``x * cos(angle) + y * sin(angle) = distance``. This works for
every direction, upright lines included.

1. Find edge points: smooth the image, measure how fast the brightness
   changes, and keep the strong, thinned edges.
2. Every edge point votes for all lines that could pass through it, one per
   angle. In the vote space (distance down, angle across) that is a curve.
   The curves of points on the same line cross in one cell.
3. The cell with the most votes is the clearest line. Draw it.
4. The points on that line take their votes back, so that the same line is
   not found twice. Repeat from step 3 until too few votes are left.

Gaps in a line do no harm: the votes add up no matter where on the line the
points are. The transform does not tell where a line ends, so lines are drawn
across the whole image.
"""

from __future__ import annotations

import numpy as np

SMOOTH_PASSES = 2
EDGE_SHARE = 0.2      # edges are at least this strong, relative to the strongest
BAND_ROWS = 4         # image rows that vote together
ON_LINE = 3           # points this close to a line (pixels) belong to it
LINE_COLOUR = (255, 40, 40)


def _luma(image: np.ndarray) -> np.ndarray:
    """Brightness as float."""
    if image.ndim == 2:
        return image.astype(float)
    return 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]


def _smooth(gray: np.ndarray) -> np.ndarray:
    """Average with the neighbours (weights 1 2 1) to calm noise."""
    for _ in range(SMOOTH_PASSES):
        p = np.pad(gray, 1, mode="edge")
        rows = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        gray = (rows[:, :-2] + 2 * rows[:, 1:-1] + rows[:, 2:]) / 4
    return gray


def _edge_strength(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Brightness change from left to right and from top to bottom (Sobel)."""
    p = np.pad(gray, 1, mode="edge")
    right = p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]
    left = p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2]
    below = p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
    above = p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:]
    return right - left, below - above


def _find_edges(gray: np.ndarray) -> np.ndarray:
    """True where a strong edge runs, one pixel wide."""
    smooth = _smooth(gray)
    change_x, change_y = _edge_strength(smooth)
    strength = np.hypot(change_x, change_y)

    # A wide edge would vote for many almost equal lines, so keep only the
    # strongest pixel across it.
    p = np.pad(strength, 1)
    ridge_x = (strength >= p[1:-1, :-2]) & (strength > p[1:-1, 2:])
    ridge_y = (strength >= p[:-2, 1:-1]) & (strength > p[2:, 1:-1])
    ridge = np.where(np.abs(change_x) >= np.abs(change_y), ridge_x, ridge_y)

    # At least 1, so that rounding errors in a flat image are not edges.
    limit = max(EDGE_SHARE * strength.max(), 1.0)
    return ridge & (strength >= limit)


def _vote(votes: np.ndarray, x: np.ndarray, y: np.ndarray, angles: np.ndarray, amount: int) -> None:
    """Add ``amount`` to every line through the points, one per angle."""
    reach = votes.shape[0] // 2
    distance = np.outer(x, np.cos(angles)) + np.outer(y, np.sin(angles))
    row = np.rint(distance).astype(int) + reach  # distances can be negative
    cell = row * len(angles) + np.arange(len(angles))
    counts = np.bincount(cell.ravel(), minlength=votes.size)
    votes += amount * counts.reshape(votes.shape)


def _collect_votes(x: np.ndarray, y: np.ndarray, angles: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Let all edge points vote, from the top of the image to the bottom."""
    height, width = shape
    reach = int(np.ceil(np.hypot(height, width) / 2)) + 1
    votes = np.zeros((2 * reach + 1, len(angles)), dtype=int)
    for top in range(0, height, BAND_ROWS):
        row = y + height // 2
        band = (row >= top) & (row < top + BAND_ROWS)
        _vote(votes, x[band], y[band], angles, 1)
    return votes


def _draw_line(out: np.ndarray, angle: float, distance: int) -> None:
    """Colour all pixels close to the line."""
    height, width = out.shape[:2]
    x = np.arange(width) - width // 2
    y = np.arange(height)[:, None] - height // 2
    away = np.abs(x * np.cos(angle) + y * np.sin(angle) - distance)
    half_width = max(1.0, min(height, width) / 320)
    out[away <= half_width] = LINE_COLOUR


def hough_lines(
    image: np.ndarray,
    vote_threshold: int = 80,
    angle_step: float = 1.0,
    max_lines: int = 12,
) -> np.ndarray:
    """Draw the straight lines found in ``image``.

    Args:
        image: ``uint8`` grayscale or RGB array.
        vote_threshold: Votes a line needs, which is the number of edge
            points on it.
        angle_step: Degrees between the angles that are tried.
        max_lines: Stop after this many lines, clearest first.

    Returns:
        A ``uint8`` RGB copy of ``image`` with the lines in red.
    """
    if image.dtype != np.uint8:
        raise TypeError("hough_lines expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if vote_threshold < 1:
        raise ValueError("vote_threshold must be at least 1")
    if not 0.1 <= angle_step <= 90:
        raise ValueError("angle_step must be between 0.1 and 90 degrees")
    if max_lines < 1:
        raise ValueError("max_lines must be at least 1")

    height, width = image.shape[:2]
    edges = _find_edges(_luma(image))
    y, x = np.nonzero(edges)
    y, x = y - height // 2, x - width // 2  # measured from the centre
    angles = np.deg2rad(np.arange(0, 180, angle_step))
    votes = _collect_votes(x, y, angles, (height, width))

    out = image.copy() if image.ndim == 3 else np.stack([image] * 3, axis=-1)
    for found in range(max_lines):
        best_row, best_col = np.unravel_index(np.argmax(votes), votes.shape)
        best_votes = votes[best_row, best_col]
        if best_votes < vote_threshold:
            break
        angle, distance = angles[best_col], best_row - votes.shape[0] // 2
        _draw_line(out, angle, distance)

        on_line = np.abs(x * np.cos(angle) + y * np.sin(angle) - distance) <= ON_LINE
        _vote(votes, x[on_line], y[on_line], angles, -1)
        x, y = x[~on_line], y[~on_line]
    return out


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m hough_lines", description="Draw the straight lines found in an image.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--vote-threshold", type=int, default=80)
    parser.add_argument("--angle-step", type=float, default=1.0, help="In degrees")
    parser.add_argument("--max-lines", type=int, default=12)
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = hough_lines(image, args.vote_threshold, args.angle_step, args.max_lines)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
