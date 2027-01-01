"""Morphology: shrinking and growing the bright shapes of an image.

A small pattern of pixels, the structuring element, is placed on every pixel.
The new value depends on all pixels the element covers:

1. Build the element: a square, disc or cross of an odd size.
2. List its offsets, the steps from its centre to each of its pixels.
3. Erosion takes the darkest covered pixel, so bright shapes shrink. Dilation
   takes the brightest one, so they grow. Instead of visiting every pixel, the
   whole image is shifted by one offset at a time and a running minimum or
   maximum is kept.
4. Combine the two:
   opening  = erosion, then dilation: removes bright details smaller than the
              element, and larger shapes get their size back
   closing  = dilation, then erosion: does the same for dark details
   gradient = dilation minus erosion: leaves the outlines

On a black and white image this is the classic binary morphology. Gray images
work the same way, and colour images are treated channel by channel.
"""

from __future__ import annotations

import numpy as np

OPERATIONS = ("erode", "dilate", "open", "close", "gradient")
SHAPES = ("square", "disc", "cross")


def _build_element(shape: str, size: int) -> np.ndarray:
    """Structuring element as a size x size array, True where it has a pixel."""
    radius = size // 2
    steps = np.arange(size) - radius
    dy, dx = steps[:, None], steps[None, :]
    if shape == "square":
        return np.ones((size, size), dtype=bool)
    if shape == "cross":
        return (dy == 0) | (dx == 0)
    # Half a pixel more than the radius gives a rounder disc.
    return dy ** 2 + dx ** 2 <= (radius + 0.5) ** 2


def _list_offsets(element: np.ndarray) -> np.ndarray:
    """Steps (dy, dx) from the centre to every pixel of the element."""
    radius = element.shape[0] // 2
    offsets = np.argwhere(element) - radius
    # The order does not change the result. From the centre outwards, shapes
    # shrink and grow evenly while the loop runs.
    distance = np.sum(offsets ** 2, axis=1)
    return offsets[np.argsort(distance, kind="stable")]


def _pad(image: np.ndarray, radius: int, value: int) -> np.ndarray:
    """Add a border of one value around the image."""
    height, width = image.shape[:2]
    padded_shape = (height + 2 * radius, width + 2 * radius) + image.shape[2:]
    padded = np.full(padded_shape, value, dtype=np.uint8)
    padded[radius:radius + height, radius:radius + width] = image
    return padded


def _erode(image: np.ndarray, element: np.ndarray) -> np.ndarray:
    """Darkest pixel under the element, for every position."""
    height, width = image.shape[:2]
    radius = element.shape[0] // 2
    # A white border never wins the minimum, so it has no influence.
    padded = _pad(image, radius, 255)
    offsets = _list_offsets(element)
    result = image.copy()
    for dy, dx in offsets.tolist():
        top, left = radius + dy, radius + dx
        shifted = padded[top:top + height, left:left + width]
        result = np.minimum(result, shifted)
    return result


def _dilate(image: np.ndarray, element: np.ndarray) -> np.ndarray:
    """Brightest pixel under the element, for every position."""
    height, width = image.shape[:2]
    radius = element.shape[0] // 2
    # A black border never wins the maximum, so it has no influence.
    padded = _pad(image, radius, 0)
    offsets = _list_offsets(element)
    result = image.copy()
    for dy, dx in offsets.tolist():
        top, left = radius + dy, radius + dx
        shifted = padded[top:top + height, left:left + width]
        result = np.maximum(result, shifted)
    return result


def morphology(
    image: np.ndarray,
    operation: str = "open",
    shape: str = "disc",
    size: int = 9,
) -> np.ndarray:
    """Shrink, grow, clean or outline the bright shapes of ``image``.

    Args:
        image: ``uint8`` grayscale or RGB array.
        operation: ``"erode"``, ``"dilate"``, ``"open"``, ``"close"`` or
            ``"gradient"``.
        shape: Structuring element: ``"square"``, ``"disc"`` or ``"cross"``.
        size: Width and height of the element, an odd number. 1 changes
            nothing (the gradient is then black).

    Returns:
        A ``uint8`` array with the same shape as ``image``.
    """
    if image.dtype != np.uint8:
        raise TypeError("morphology expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if operation not in OPERATIONS:
        raise ValueError(f"operation must be one of {OPERATIONS}")
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}")
    if size < 1 or size % 2 != 1:
        raise ValueError("size must be a positive odd number")

    element = _build_element(shape, size)
    if operation == "erode":
        return _erode(image, element)
    if operation == "dilate":
        return _dilate(image, element)
    if operation == "open":
        eroded = _erode(image, element)
        return _dilate(eroded, element)
    if operation == "close":
        dilated = _dilate(image, element)
        return _erode(dilated, element)
    dilated = _dilate(image, element)
    eroded = _erode(image, element)
    return dilated - eroded  # never negative: the maximum is at least the minimum


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m morphology", description="Erode, dilate, open, close or outline an image.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--operation", choices=OPERATIONS, default="open")
    parser.add_argument("--shape", choices=SHAPES, default="disc")
    parser.add_argument("--size", type=int, default=9, help="Odd width of the element in pixels")
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = morphology(image, args.operation, args.shape, args.size)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
