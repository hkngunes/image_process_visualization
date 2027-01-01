"""Unsharp masking.

Sharpens an image with the help of a blurred copy of it:

1. Take the brightness of the image and blur it. The blur removes fine detail.
2. Subtract the blurred copy from the brightness. The difference is exactly
   the detail that was lost: positive on the bright side of an edge, negative
   on the dark side, and zero in flat areas.
3. Leave out differences that are not larger than the threshold. They are
   mostly noise.
4. Add the rest, multiplied by the amount, to the image. Bright sides of edges
   become brighter and dark sides darker, which the eye reads as sharper.

Red, green and blue all get the same change. Sharpening them one by one would
exaggerate small colour differences at edges into coloured fringes.
"""

from __future__ import annotations

import numpy as np

BLOCKS = 40  # the image is sharpened in about this many blocks of rows


def _luma(image: np.ndarray) -> np.ndarray:
    """Brightness of an RGB image as float. Grayscale passes through."""
    if image.ndim == 2:
        return image.astype(np.float32)
    y = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    return y.astype(np.float32)


def _gaussian_kernel(sigma: float) -> np.ndarray:
    """Weights of a Gaussian blur, cut off at three sigma. They sum to 1."""
    reach = int(np.ceil(3 * sigma))
    distance = np.arange(-reach, reach + 1)
    kernel = np.exp(-(distance**2) / (2 * sigma**2))
    return (kernel / kernel.sum()).astype(np.float32)


def _blur(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Weighted sum of shifted copies, first along the rows, then the columns."""
    h, w = gray.shape
    reach = kernel.size // 2

    padded = np.pad(gray, ((0, 0), (reach, reach)), mode="edge")
    across = np.zeros_like(gray)
    for k in range(kernel.size):
        across += kernel[k] * padded[:, k:k + w]

    padded = np.pad(across, ((reach, reach), (0, 0)), mode="edge")
    blurred = np.zeros_like(gray)
    for k in range(kernel.size):
        blurred += kernel[k] * padded[k:k + h]
    return blurred


def unsharp_mask(
    image: np.ndarray,
    amount: float = 2.0,
    radius: float = 2.0,
    threshold: float = 2.0,
) -> np.ndarray:
    """Sharpen ``image`` by adding back what a blur removes.

    Args:
        image: ``uint8`` grayscale or RGB array.
        amount: How much of the difference to add. 0 returns the image unchanged.
        radius: Standard deviation of the Gaussian blur in pixels. Larger values
            sharpen coarser detail and widen the halos along edges.
        threshold: Differences up to and including this many brightness levels
            are ignored. 0 sharpens everything.

    Returns:
        A ``uint8`` array with the same shape as ``image``.
    """
    if image.dtype != np.uint8:
        raise TypeError("unsharp_mask expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if not (amount >= 0 and np.isfinite(amount)):
        raise ValueError("amount must be 0 or more")
    if not (radius > 0 and np.isfinite(radius)):
        raise ValueError("radius must be more than 0")
    if not threshold >= 0:
        raise ValueError("threshold must be 0 or more")

    gray = _luma(image)
    kernel = _gaussian_kernel(radius)
    blurred = _blur(gray, kernel)

    h = image.shape[0]
    block = max(1, round(h / BLOCKS))
    difference = np.zeros_like(gray)
    for top in range(0, h, block):
        rows = slice(top, top + block)
        difference[rows] = gray[rows] - blurred[rows]

    out = image.copy()
    for top in range(0, h, block):
        rows = slice(top, top + block)
        detail = difference[rows]
        change = np.where(np.abs(detail) > threshold, amount * detail, 0)
        if image.ndim == 3:
            change = change[..., None]  # the same change for red, green and blue
        # Rounding and clipping come before uint8, which would wrap around.
        out[rows] = np.clip(np.round(image[rows] + change), 0, 255)
    return out


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m unsharp_mask", description="Sharpen an image with an unsharp mask.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--amount", type=float, default=2.0)
    parser.add_argument("--radius", type=float, default=2.0)
    parser.add_argument("--threshold", type=float, default=2.0)
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = unsharp_mask(image, args.amount, args.radius, args.threshold)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
