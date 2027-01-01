"""K-means segmentation.

Finds a palette of k colours that represents the image well, and replaces
every pixel by its nearest palette colour. The palette colours are called
centres:

1. Take a regular grid of pixels, so that large images stay fast.
2. Choose k starting centres that are far apart: first the pixel closest to
   the average colour, then always the pixel farthest from all centres so far.
3. Assign: give every pixel to its nearest centre.
4. Update: move every centre to the average colour of its pixels.
5. Repeat 3 and 4 until no centre moves, or until the rounds are used up.
   Neither step can raise the total error, the sum of the squared distances
   between the pixels and their centres.
6. Assign all pixels of the full image and paint them in their centre's colour.
"""

from __future__ import annotations

import numpy as np

MAX_SAMPLES = 150_000  # pixels used to find the centres


def _distance(pixels: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Squared colour distance of every pixel to a centre."""
    difference = pixels - centre
    return np.einsum("yxc,yxc->yx", difference, difference)  # sum over the channels


def _choose_start(pixels: np.ndarray, k: int) -> np.ndarray:
    """Pick up to ``k`` pixel colours that lie far apart."""
    average = pixels.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    nearest = _distance(pixels, average)
    chosen = np.unravel_index(np.argmin(nearest), nearest.shape)  # row, column
    start = pixels[chosen][None]
    nearest = _distance(pixels, start[0])
    while len(start) < k:
        chosen = np.unravel_index(np.argmax(nearest), nearest.shape)
        if nearest[chosen] == 0:
            break  # the image has fewer than k different colours
        start = np.vstack([start, pixels[chosen]])
        nearest = np.minimum(nearest, _distance(pixels, start[-1]))
    return start


def _assign(pixels: np.ndarray, centres: np.ndarray, labels: np.ndarray) -> float:
    """Move pixels to a nearer centre, if there is one. Returns the total error."""
    nearest = _distance(pixels, centres[labels])
    for c in range(len(centres)):
        distance = _distance(pixels, centres[c])
        closer = distance < nearest
        labels[closer] = c
        nearest[closer] = distance[closer]
    return float(nearest.sum(dtype=np.float64))


def _update(pixels: np.ndarray, centres: np.ndarray, labels: np.ndarray) -> None:
    """Move every centre to the average of its pixels."""
    for c in range(len(centres)):
        member = labels == c
        if member.any():  # a centre without pixels stays where it is
            centres[c] = pixels[member].mean(axis=0, dtype=np.float64)


def kmeans_segmentation(image: np.ndarray, k: int = 4, max_rounds: int = 30) -> np.ndarray:
    """Reduce ``image`` to ``k`` colours chosen by k-means.

    Args:
        image: ``uint8`` grayscale or RGB array.
        k: Number of colours. An image with fewer different colours keeps them.
        max_rounds: Upper limit for the number of assign and update rounds.

    Returns:
        A ``uint8`` array with the same shape as ``image``.
    """
    if image.dtype != np.uint8:
        raise TypeError("kmeans_segmentation expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if k < 1:
        raise ValueError("k must be at least 1")
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")

    h, w = image.shape[:2]
    channels = 1 if image.ndim == 2 else 3
    stride = 1
    while len(range(0, h, stride)) * len(range(0, w, stride)) > MAX_SAMPLES:
        stride += 1
    all_pixels = image.reshape(h, w, channels).astype(np.float32)
    pixels = all_pixels[::stride, ::stride]

    start = _choose_start(pixels, k)
    centres = start.copy()
    labels = np.zeros(pixels.shape[:2], np.int32)
    errors = np.zeros(max_rounds)
    for r in range(max_rounds):
        before = centres.copy()
        errors[r] = _assign(pixels, centres, labels)
        _update(pixels, centres, labels)
        if np.array_equal(centres, before):
            break

    # Every pixel starts with the centre of its grid pixel.
    all_labels = labels.repeat(stride, axis=0).repeat(stride, axis=1)[:h, :w]
    _assign(all_pixels, centres, all_labels)

    palette = np.round(centres).astype(np.uint8)
    return palette[all_labels].reshape(image.shape)


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m kmeans_segmentation", description="Reduce an image to k colours with k-means.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--max-rounds", type=int, default=30)
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = kmeans_segmentation(image, args.k, args.max_rounds)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
