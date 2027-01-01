"""Marker-based watershed segmentation.

Reads the image as a landscape in which edges are ridges and flat areas are
valleys, then floods it. Every region is the area filled by one spring:

1. Smooth the brightness, so that noise and texture do not become ridges.
2. Measure how steeply the brightness changes at each pixel. This edge
   strength, in percent of the strongest edge, is the height of the landscape.
3. Mark the low ground: connected pixels at or below the marker threshold form
   one marker, and each marker gets its own number.
4. Let the water rise one level at a time. Pixels at the new level that touch
   water join it, and the water spreads on, ring by ring, over ground that is
   not higher than the level.
5. Where water from two markers meets, neither can pass. That is a border.
6. Tint every region with its own colour and draw the borders in white.
"""

from __future__ import annotations

import numpy as np

TOP = 100   # height of the strongest edge
DRY = 0     # not reached by water yet
WALL = -1   # frame around the image that keeps the water in


def _luma(image: np.ndarray) -> np.ndarray:
    """Brightness of an RGB image as float. Grayscale passes through."""
    if image.ndim == 2:
        return image.astype(np.float32)
    y = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    return y.astype(np.float32)


def _blur(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur, first along the rows and then along the columns."""
    if sigma == 0:
        return gray
    radius = int(np.ceil(3 * sigma))
    distance = np.arange(-radius, radius + 1)
    kernel = np.exp(-(distance**2) / (2 * sigma**2))
    kernel = (kernel / kernel.sum()).astype(np.float32)

    h, w = gray.shape
    padded = np.pad(gray, ((0, 0), (radius, radius)), mode="edge")
    across = np.zeros_like(gray)
    for k in range(kernel.size):
        across += kernel[k] * padded[:, k:k + w]

    padded = np.pad(across, ((radius, radius), (0, 0)), mode="edge")
    smooth = np.zeros_like(gray)
    for k in range(kernel.size):
        smooth += kernel[k] * padded[k:k + h]
    return smooth


def _edge_height(smooth: np.ndarray) -> np.ndarray:
    """Steepness of the brightness, in percent of the strongest edge."""
    padded = np.pad(smooth, 1, mode="edge")
    dx = padded[1:-1, 2:] - padded[1:-1, :-2]
    dy = padded[2:, 1:-1] - padded[:-2, 1:-1]
    steepness = np.sqrt(dx**2 + dy**2)
    # Rounding errors of the blur must not turn a flat image into a landscape.
    strongest = max(steepness.max(), 1.0)
    return np.round(steepness * TOP / strongest).astype(np.int32)


def _number_markers(is_marker: np.ndarray) -> np.ndarray:
    """Number the connected groups of marker pixels 1, 2, 3, ...

    Every pixel points to a pixel of its group, at first to itself. Groups that
    touch are joined until each one points to a single pixel, its root.
    """
    h, w = is_marker.shape
    pixels = np.flatnonzero(is_marker)
    root = np.arange(h * w)
    grid = root.reshape(h, w)  # the same numbers, seen as an image
    beside = is_marker[:, :-1] & is_marker[:, 1:]
    below = is_marker[:-1] & is_marker[1:]

    joined = False
    while not joined:
        before = root[pixels]
        for a, b, touch in (
            (grid[:, :-1], grid[:, 1:], beside),
            (grid[:-1], grid[1:], below),
        ):
            first, second = a[touch], b[touch]
            # The larger root now points to the smaller one.
            np.minimum.at(root, np.maximum(first, second), np.minimum(first, second))
            while np.any(root[root] != root):
                root[:] = root[root]
        joined = np.array_equal(before, root[pixels])

    numbers = np.zeros(h * w, np.int32)
    is_root = root[pixels] == pixels
    numbers[pixels[is_root]] = np.arange(1, np.count_nonzero(is_root) + 1)
    labels = np.zeros(h * w, np.int32)
    labels[pixels] = numbers[root[pixels]]
    return labels.reshape(h, w)


def _flood(height: np.ndarray, markers: np.ndarray, low: int) -> np.ndarray:
    """Raise the water from ``low`` until every pixel belongs to a marker."""
    # Flat arrays with a frame: a neighbour is then a fixed offset away.
    labels = np.pad(markers, 1, constant_values=WALL)
    water = labels.ravel()  # the same labels in one long row
    ground = np.pad(height, 1, constant_values=TOP + 1).ravel()
    stride = labels.shape[1]
    neighbours = np.array([-stride, -1, 1, stride])

    by_height = np.argsort(ground, kind="stable")
    level_end = np.cumsum(np.bincount(ground))

    for level in range(low + 1, TOP + 1):
        shore = by_height[level_end[level - 1]:level_end[level]]
        shore = shore[water[shore] == DRY]
        while shore.size:
            # Where two markers arrive together, the higher number wins.
            touching = water[shore[:, None] + neighbours].max(axis=1)
            wet = touching > DRY
            shore = shore[wet]
            water[shore] = touching[wet]
            # The new water may open the way to lower ground further on.
            around = (shore[:, None] + neighbours).ravel()
            shore = np.unique(around[(water[around] == DRY) & (ground[around] <= level)])
    return labels[1:-1, 1:-1]


def _find_borders(labels: np.ndarray) -> np.ndarray:
    """True where the pixel to the right or below belongs to another region."""
    border = np.zeros(labels.shape, bool)
    border[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    border[:-1] |= labels[:-1] != labels[1:]
    return border


def _region_colours(count: int) -> np.ndarray:
    """One vivid colour per region. Entry 0 is unused."""
    # Steps of the golden ratio keep the hues of consecutive numbers apart.
    hue = np.arange(count + 1) * 0.618034 % 1
    distance = np.abs((hue[:, None] - np.array([0, 1 / 3, 2 / 3]) + 0.5) % 1 - 0.5)
    return np.clip(2 - 6 * distance, 0, 1) * 255


def _paint(image: np.ndarray, labels: np.ndarray, border: np.ndarray) -> np.ndarray:
    """Mix the image with the region colours and draw the borders."""
    rgb = image if image.ndim == 3 else image[..., None]
    colours = _region_colours(int(labels.max())).astype(np.float32)
    out = np.round(0.5 * rgb + 0.5 * colours[labels]).astype(np.uint8)
    out[border] = 255
    return out


def watershed(image: np.ndarray, threshold: int = 20, smoothing: float = 3.0) -> np.ndarray:
    """Split ``image`` into regions that are separated by its edges.

    Args:
        image: ``uint8`` grayscale or RGB array.
        threshold: Edge strength, in percent of the strongest edge in the image,
            up to which a pixel counts as flat and belongs to a marker. If
            nothing is that flat, the flattest pixels become the markers.
        smoothing: Standard deviation of the Gaussian blur in pixels. 0 turns
            it off. More smoothing usually gives fewer and larger regions.

    Returns:
        A ``uint8`` RGB array with the height and width of ``image``: every
        region tinted in its own colour, borders in white.
    """
    if image.dtype != np.uint8:
        raise TypeError("watershed expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if not 0 <= threshold <= TOP:
        raise ValueError("threshold must be between 0 and 100")
    if not (smoothing >= 0 and np.isfinite(smoothing)):
        raise ValueError("smoothing must be 0 or more")

    gray = _luma(image)
    smooth = _blur(gray, smoothing)
    height = _edge_height(smooth)

    low = int(max(threshold, height.min()))
    is_marker = height <= low
    markers = _number_markers(is_marker)
    labels = _flood(height, markers, low)

    border = _find_borders(labels)
    return _paint(image, labels, border)


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m watershed", description="Split an image into regions with the watershed method.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--threshold", type=int, default=20)
    parser.add_argument("--smoothing", type=float, default=3.0)
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = watershed(image, args.threshold, args.smoothing)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
