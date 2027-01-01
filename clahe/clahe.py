"""Contrast Limited Adaptive Histogram Equalization (CLAHE).

A from-scratch NumPy implementation of CLAHE (Zuiderveld, 1994):

1. Split the image into a grid of non-overlapping tiles.
2. Compute a histogram for each tile.
3. Clip each histogram at ``clip_limit`` and redistribute the excess
   uniformly across all bins (this limits noise amplification).
4. Build a mapping (scaled CDF) for each tile.
5. Map each pixel by bilinearly interpolating the mappings of the four
   nearest tile centres, which removes blocking artifacts at tile borders.

The ``clip_limit`` follows OpenCV's convention: it is a multiple of the
average bin height. With many pixels per bin, ``clip_limit=1`` gives (almost)
no equalization. Larger values give stronger contrast enhancement.
"""

from __future__ import annotations

import numpy as np


def _clip_histogram(hist: np.ndarray, limit: int) -> np.ndarray:
    """Clip a histogram at ``limit`` and redistribute the excess counts."""
    hist = hist.astype(np.int64).copy()
    n_bins = hist.size
    excess = int(np.sum(np.maximum(hist - limit, 0)))
    hist = np.minimum(hist, limit)

    # Spread the excess evenly over all bins...
    increment, residual = divmod(excess, n_bins)
    hist += increment

    # ...and the remainder over evenly spaced bins, so that the running sum
    # is never more than half a count away from an even spread.
    if residual > 0:
        hist[(2 * np.arange(residual) + 1) * n_bins // (2 * residual)] += 1
    return hist


def _tile_lut(tile: np.ndarray, n_bins: int, clip_limit: float) -> np.ndarray:
    """Compute the clipped-CDF lookup table for one tile."""
    n_pixels = tile.size
    hist = np.bincount(tile.ravel(), minlength=n_bins)

    if clip_limit > 0:
        limit = max(int(clip_limit * n_pixels / n_bins), 1)
        hist = _clip_histogram(hist, limit)

    cdf = np.cumsum(hist)
    scale = (n_bins - 1) / n_pixels
    return np.clip(np.round(cdf * scale), 0, n_bins - 1).astype(np.int32)


def clahe_gray(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    n_bins: int = 256,
) -> np.ndarray:
    """Apply CLAHE to a single-channel uint8 image.

    Args:
        image: 2-D ``uint8`` array.
        clip_limit: Contrast limit as a multiple of the mean bin height.
            Values <= 0 disable clipping (plain adaptive HE).
        tile_grid_size: Number of tiles as ``(rows, cols)``.
        n_bins: Number of histogram bins (256 for uint8).

    Returns:
        The equalized ``uint8`` image with the same shape as the input.
    """
    if image.ndim != 2:
        raise ValueError("clahe_gray expects a 2-D (grayscale) image")
    if image.dtype != np.uint8:
        raise TypeError("clahe_gray expects a uint8 image")

    h, w = image.shape
    grid_r, grid_c = tile_grid_size
    if grid_r < 1 or grid_c < 1:
        raise ValueError("tile_grid_size values must be >= 1")

    # Pad (reflect) so the image divides evenly into tiles.
    tile_h = -(-h // grid_r)
    tile_w = -(-w // grid_c)
    pad_h = tile_h * grid_r - h
    pad_w = tile_w * grid_c - w
    padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode="reflect") if (pad_h or pad_w) else image

    # Lookup table for every tile: shape (grid_r, grid_c, n_bins).
    luts = np.empty((grid_r, grid_c, n_bins), dtype=np.int32)
    for i in range(grid_r):
        for j in range(grid_c):
            tile = padded[i * tile_h:(i + 1) * tile_h, j * tile_w:(j + 1) * tile_w]
            luts[i, j] = _tile_lut(tile, n_bins, clip_limit)

    # Bilinear interpolation between the four nearest tile centres.
    # Position of each pixel in "tile-centre" coordinates.
    y = (np.arange(h) + 0.5) / tile_h - 0.5
    x = (np.arange(w) + 0.5) / tile_w - 0.5

    y0 = np.clip(np.floor(y).astype(int), 0, grid_r - 1)
    x0 = np.clip(np.floor(x).astype(int), 0, grid_c - 1)
    y1 = np.clip(y0 + 1, 0, grid_r - 1)
    x1 = np.clip(x0 + 1, 0, grid_c - 1)
    wy = np.clip(y - y0, 0.0, 1.0)[:, None]  # (h, 1)
    wx = np.clip(x - x0, 0.0, 1.0)[None, :]  # (1, w)

    Y0, X0 = y0[:, None], x0[None, :]
    Y1, X1 = y1[:, None], x1[None, :]
    v = image.astype(np.intp)

    top_left = luts[Y0, X0, v]
    top_right = luts[Y0, X1, v]
    bot_left = luts[Y1, X0, v]
    bot_right = luts[Y1, X1, v]

    top = (1 - wx) * top_left + wx * top_right
    bot = (1 - wx) * bot_left + wx * bot_right
    out = (1 - wy) * top + wy * bot
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE to a grayscale or RGB uint8 image.

    For RGB images, CLAHE is applied to the luma (Y) channel of the YCbCr
    representation so that colours are preserved.
    """
    if image.ndim == 2:
        return clahe_gray(image, clip_limit, tile_grid_size)
    if image.ndim == 3 and image.shape[2] == 3:
        rgb = image.astype(np.float64)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b

        y_eq = clahe_gray(np.clip(np.round(y), 0, 255).astype(np.uint8),
                          clip_limit, tile_grid_size).astype(np.float64)

        r2 = y_eq + 1.402 * (cr - 128)
        g2 = y_eq - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
        b2 = y_eq + 1.772 * (cb - 128)
        out = np.stack([r2, g2, b2], axis=-1)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m clahe", description="Apply CLAHE to an image.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--clip-limit", type=float, default=2.0)
    parser.add_argument("--grid", type=int, nargs=2, default=(8, 8), metavar=("ROWS", "COLS"))
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = clahe(image, args.clip_limit, tuple(args.grid))
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
