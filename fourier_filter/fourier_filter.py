"""Filtering an image in the frequency domain with the Fourier transform.

Any image is a sum of waves. Slow waves carry the large areas of light and
dark, fast waves carry edges, fine texture and noise. The Fourier transform
finds the strength of every wave, so whole groups of them can be removed:

1. Build a mask that says how much of each wave to keep. A low pass keeps the
   slow waves (blurs), a high pass keeps the fast ones (leaves the edges).
2. Pad the image with its own mirror image until its sides are powers of two.
3. Transform the columns, then the rows. The result is the spectrum: one
   complex number per wave, holding its strength and its position.
4. Move the slowest wave to the centre, so that distance from the centre
   means speed.
5. Multiply the spectrum by the mask.
6. Transform back and cut the padding off.

The transform is the radix-2 fast Fourier transform (FFT). It starts from
pieces of length 1 and keeps merging pairs of pieces into one twice as long,
so a length of 512 takes 9 stages instead of 512 x 512 multiplications.
"""

from __future__ import annotations

import numpy as np

FORWARD = -1  # sign of the exponent: image to spectrum
BACK = 1      # spectrum to image
MID_GRAY = 128
MARGIN = 16   # smallest padding on each side, in pixels


def _power_of_two(length: int) -> int:
    """Smallest power of two that is at least ``length``."""
    size = 1
    while size < length:
        size *= 2
    return size


def _build_mask(height: int, width: int, filter_type: str, cutoff: float,
                soft_edge: float) -> np.ndarray:
    """How much of each wave to keep (0-1), with the slowest in the centre."""
    # 100 is the fastest wave a row or column can hold: light, dark, light...
    row_speed = 100 * np.abs(np.arange(height) - height // 2) / (height / 2)
    col_speed = 100 * np.abs(np.arange(width) - width // 2) / (width / 2)
    radius = np.sqrt(row_speed[:, None] ** 2 + col_speed[None, :] ** 2)

    if soft_edge == 0:
        mask = (radius <= cutoff).astype(np.float32)
    else:
        # Half a cosine wave leads smoothly from 1 at the cutoff down to 0.
        fade = np.clip((radius - cutoff) / soft_edge, 0, 1)
        mask = (0.5 + 0.5 * np.cos(np.pi * fade)).astype(np.float32)

    if filter_type == "high":
        mask = 1 - mask
    return mask


def _bit_reversed_order(length: int) -> np.ndarray:
    """Input order that lets every merge work on two neighbouring pieces."""
    order = np.zeros(1, dtype=int)
    while len(order) < length:
        # Even positions go to the first half, odd ones to the second.
        order = np.concatenate([2 * order, 2 * order + 1])
    return order


def _transform_columns(values: np.ndarray, sign: int) -> np.ndarray:
    """Radix-2 FFT of all columns at the same time."""
    length, count = values.shape
    order = _bit_reversed_order(length)
    data = values[order].astype(np.complex64, order="C")

    size = 1
    while size < length:
        half = size
        size = 2 * half
        turns = np.arange(half) / size
        twiddle = np.exp(sign * 2j * np.pi * turns).astype(np.complex64)

        # A view into data, so writing to pieces changes data.
        pieces = data.reshape(length // size, size, count)
        odd = pieces[:, half:] * twiddle[:, None]
        even = pieces[:, :half].copy()
        pieces[:, :half] = even + odd
        pieces[:, half:] = even - odd
    return data


def _transform_image(values: np.ndarray, sign: int) -> np.ndarray:
    """2-D transform: all columns, then all rows."""
    columns_done = _transform_columns(values, sign)
    rows_done = _transform_columns(columns_done.T, sign)
    return rows_done.T


def _swap_halves(spectrum: np.ndarray) -> np.ndarray:
    """Move the slowest wave from the corner to the centre, or back again."""
    height, width = spectrum.shape
    return np.roll(spectrum, (height // 2, width // 2), axis=(0, 1))


def _filter_channel(channel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Send one channel through the mask. Returns unrounded values."""
    height, width = channel.shape
    full_height, full_width = mask.shape
    # The transform treats the image as endlessly repeating. Mirrored padding
    # on all sides avoids a hard jump where one copy meets the next.
    top = (full_height - height) // 2
    left = (full_width - width) // 2
    padding = ((top, full_height - height - top), (left, full_width - width - left))
    padded = np.pad(channel, padding, mode="symmetric")

    spectrum = _transform_image(padded, FORWARD)
    centred = _swap_halves(spectrum)
    masked = centred * mask
    waves = _transform_image(_swap_halves(masked), BACK)

    # Going there and back multiplies by the number of pixels. The imaginary
    # part is only rounding error, because the mask is symmetric.
    filtered = waves.real / mask.size
    return filtered[top:top + height, left:left + width]


def fourier_filter(
    image: np.ndarray,
    filter_type: str = "low",
    cutoff: float = 30.0,
    soft_edge: float = 10.0,
) -> np.ndarray:
    """Remove the fast or the slow waves of an image.

    Args:
        image: ``uint8`` grayscale or RGB array. Colour channels are filtered
            separately.
        filter_type: ``"low"`` keeps waves slower than the cutoff. ``"high"``
            keeps the faster ones, drawn around mid-gray because they swing
            both above and below zero.
        cutoff: Radius of the mask, in percent of the fastest wave a row or
            column can hold.
        soft_edge: Width of the fade that starts at the cutoff, in the same
            unit. 0 cuts hard, which causes ripples next to edges.

    Returns:
        A ``uint8`` array with the same shape as ``image``.
    """
    if image.dtype != np.uint8:
        raise TypeError("fourier_filter expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if filter_type not in ("low", "high"):
        raise ValueError("filter_type must be 'low' or 'high'")
    if not 0 <= cutoff <= 150:
        raise ValueError("cutoff must be between 0 and 150")
    if not 0 <= soft_edge <= 150:
        raise ValueError("soft_edge must be between 0 and 150")

    full_height = _power_of_two(image.shape[0] + 2 * MARGIN)
    full_width = _power_of_two(image.shape[1] + 2 * MARGIN)
    mask = _build_mask(full_height, full_width, filter_type, cutoff, soft_edge)
    offset = MID_GRAY if filter_type == "high" else 0

    if image.ndim == 2:
        filtered = _filter_channel(image, mask) + offset
        return np.clip(np.round(filtered), 0, 255).astype(np.uint8)

    out = image.copy()
    for c in range(3):
        filtered = _filter_channel(image[..., c], mask) + offset
        out[..., c] = np.clip(np.round(filtered), 0, 255)
    return out


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m fourier_filter", description="Low-pass or high-pass filter an image with the FFT.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--filter-type", choices=["low", "high"], default="low")
    parser.add_argument("--cutoff", type=float, default=30.0, help="Mask radius in percent")
    parser.add_argument("--soft-edge", type=float, default=10.0, help="Width of the fade in percent")
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = fourier_filter(image, args.filter_type, args.cutoff, args.soft_edge)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
