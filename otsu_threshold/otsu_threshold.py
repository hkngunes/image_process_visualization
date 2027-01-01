"""Otsu's method: finding the threshold that separates dark from bright.

A threshold splits the pixels into a dark and a bright class. The best one
makes the two classes differ as much as possible:

1. Count how often each brightness level (0-255) occurs.
2. Add the counts up from dark to bright. The number of pixels and their mean
   brightness are then known at once for any range of levels.
3. Try every level as the threshold and compute the between-class variance:
   the squared distance of each class mean from the overall mean, weighted by
   the class's share of the pixels.
4. Keep the threshold with the highest variance and give each class one shade.

With three or four classes, trying every combination of thresholds would take
up to 2.7 million tries. Dynamic programming finds the same answer without
them. Before the sweep, the best split of the levels 0 to ``end`` is worked out
for every ``end``. The sweep then only has to place the highest threshold,
because the best way to split everything below it is already known.
"""

from __future__ import annotations

import numpy as np

LEVELS = 256


def _luma(image: np.ndarray) -> np.ndarray:
    """Brightness of an RGB image as uint8. Grayscale passes through."""
    if image.ndim == 2:
        return image
    y = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    return np.round(y).astype(np.uint8)


def _add_class(
    score: np.ndarray, pixels_up_to: np.ndarray, sum_up_to: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Split the levels 0 to ``end`` into one class more than ``score`` has.

    Returns the best score for every ``end``, and the threshold that gives it.
    """
    new_score = np.zeros(LEVELS)
    last_threshold = np.zeros(LEVELS, dtype=int)
    for end in range(LEVELS):
        # The new class takes the levels above a threshold, up to end.
        # All possible thresholds are compared at once.
        pixels = pixels_up_to[end] - pixels_up_to[:end + 1]
        total = sum_up_to[end] - sum_up_to[:end + 1]
        candidates = score[:end + 1] + total**2 / np.maximum(pixels, 1)
        # The highest of equally good thresholds, so that a class nobody needs
        # stays empty instead of taking the darkest shade.
        last_threshold[end] = end - np.argmax(candidates[::-1])
        new_score[end] = candidates[last_threshold[end]]
    return new_score, last_threshold


def _sweep(
    score: np.ndarray, pixels_up_to: np.ndarray, sum_up_to: np.ndarray
) -> tuple[int, np.ndarray]:
    """Try every level as the highest threshold and return the best."""
    all_pixels, all_sum = pixels_up_to[-1], sum_up_to[-1]
    mean = all_sum / all_pixels

    variance = np.zeros(LEVELS)
    best, best_variance = 0, -1.0
    for threshold in range(LEVELS - 1):
        # The brightest class takes everything above the threshold.
        pixels = all_pixels - pixels_up_to[threshold]
        total = all_sum - sum_up_to[threshold]
        bright_score = total**2 / max(pixels, 1)
        variance[threshold] = (score[threshold] + bright_score) / all_pixels - mean**2
        if variance[threshold] > best_variance:
            best, best_variance = threshold, variance[threshold]
    return best, variance


def _find_thresholds(hist: np.ndarray, classes: int) -> list[int]:
    """The thresholds, from dark to bright, that separate the classes best."""
    pixels_up_to = np.cumsum(hist).astype(float)
    sum_up_to = np.cumsum(hist * np.arange(LEVELS)).astype(float)

    # A class scores (sum of its levels)^2 / (its pixels). The between-class
    # variance is the total score per pixel minus the squared overall mean, so
    # the highest score gives the highest variance.
    score = sum_up_to**2 / np.maximum(pixels_up_to, 1)  # levels 0 to end as one class
    lower_thresholds = []
    for _ in range(classes - 2):
        score, last_threshold = _add_class(score, pixels_up_to, sum_up_to)
        lower_thresholds.append(last_threshold)

    best, variance = _sweep(score, pixels_up_to, sum_up_to)

    # Walk back: each threshold tells where the one below it belongs.
    thresholds = [best]
    for last_threshold in reversed(lower_thresholds):
        thresholds.insert(0, int(last_threshold[thresholds[0]]))
    return thresholds


def _paint(gray: np.ndarray, thresholds: list[int]) -> np.ndarray:
    """Give each class one shade, evenly spaced from black to white."""
    class_index = np.zeros(gray.shape, dtype=int)
    for threshold in thresholds:
        class_index += gray > threshold
    return np.round(class_index * 255 / len(thresholds)).astype(np.uint8)


def otsu_threshold(image: np.ndarray, classes: int = 2) -> np.ndarray:
    """Separate ``image`` into classes of similar brightness.

    Args:
        image: ``uint8`` grayscale or RGB array. Colour images are reduced to
            their brightness first.
        classes: Number of classes, 2 to 4. 2 gives black and white.

    Returns:
        A ``uint8`` grayscale array of the same height and width, with one
        shade per class. An image with fewer levels than ``classes`` leaves
        some shades unused.
    """
    if image.dtype != np.uint8:
        raise TypeError("otsu_threshold expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if classes not in (2, 3, 4):
        raise ValueError("classes must be 2, 3 or 4")

    gray = _luma(image)
    hist = np.bincount(gray.ravel(), minlength=LEVELS)
    thresholds = _find_thresholds(hist, classes)
    return _paint(gray, thresholds)


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m otsu_threshold", description="Separate an image by brightness with Otsu's method.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--classes", type=int, choices=[2, 3, 4], default=2)
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = otsu_threshold(image, args.classes)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
