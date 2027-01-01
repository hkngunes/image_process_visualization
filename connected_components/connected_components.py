"""Connected component labelling.

Finds the separate bright regions of an image and gives each its own colour:

1. Pixels at least as bright as the threshold are foreground, the rest is
   background.
2. Split each row into runs: unbroken stretches of foreground pixels.
3. First pass, from top to bottom: a run that touches a labelled run in the
   row above takes over its label. A run that touches nothing gets a new one.
4. A run can touch several labels at once, for example where the two arms of
   a "U" meet. Collect these links between labels.
5. Merge linked labels until each region has one root label, the smallest.
6. Second pass: replace every label by its root and count the pixels of each
   region. Regions below the minimum area are dropped.
7. Colour the remaining regions one by one, the largest first.

Two pixels are neighbours if they share a side (4-connectivity), or a side or
a corner (8-connectivity).
"""

from __future__ import annotations

import numpy as np

# With more regions than this, several are coloured per round.
MAX_COLOUR_ROUNDS = 200


def _luma(image: np.ndarray) -> np.ndarray:
    """Brightness of an RGB image as uint8. Grayscale passes through."""
    if image.ndim == 2:
        return image
    y = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    return np.round(y).astype(np.uint8)


def _find_runs(foreground: np.ndarray) -> np.ndarray:
    """Number the runs of each row 1, 2, 3... from the left. Background is 0."""
    left_neighbour = np.pad(foreground, ((0, 0), (1, 0)))[:, :-1]
    run_starts = foreground & ~left_neighbour
    return np.cumsum(run_starts, axis=1) * foreground


def _label_rows(runs: np.ndarray, reach: int) -> tuple[np.ndarray, int]:
    """First pass: give every run a label. Also returns the number of labels."""
    height, width = runs.shape
    # An empty border on three sides, so that every pixel has neighbours above.
    labels = np.zeros((height + 1, width + 2), dtype=np.int64)
    # Columns of the 1 or 3 neighbours above each pixel.
    offsets = np.arange(-reach, reach + 1)[:, None]
    columns_above = np.arange(1, width + 1) + offsets

    label_count = 0
    for row in range(height):
        # labels[row] is the row above, because the border shifts all rows by 1.
        # Background pixels must not take over a label, so theirs becomes 0.
        label_above = labels[row][columns_above].max(axis=0) * (runs[row] > 0)
        label_of_run = np.zeros(runs[row].max() + 1, dtype=np.int64)
        np.maximum.at(label_of_run, runs[row], label_above)
        new_runs = np.flatnonzero(label_of_run == 0)[1:]  # number 0 is the background
        label_of_run[new_runs] = label_count + 1 + np.arange(new_runs.size)
        label_count += new_runs.size
        labels[row + 1, 1:-1] = label_of_run[runs[row]]
    return labels, label_count


def _find_links(labels: np.ndarray, reach: int) -> np.ndarray:
    """Pairs of different labels that touch, as an array of shape (2, pairs)."""
    lower = labels[1:, 1:-1]
    width = lower.shape[1]
    links = np.zeros((2, 0), dtype=np.int64)
    for offset in range(-reach, reach + 1):
        upper = labels[:-1, 1 + offset:1 + offset + width]
        touching = (lower > 0) & (upper > 0) & (lower != upper)
        found = np.stack([lower[touching], upper[touching]])
        links = np.concatenate([links, found], axis=1)
    return links


def _merge_labels(links: np.ndarray, label_count: int) -> np.ndarray:
    """Find the root of every label: the smallest label it is linked to."""
    root = np.arange(label_count + 1)
    while True:
        root_a, root_b = root[links[0]], root[links[1]]
        if np.array_equal(root_a, root_b):
            return root
        # Hang the larger root of each link below the smaller one.
        np.minimum.at(root, np.maximum(root_a, root_b), np.minimum(root_a, root_b))
        # That can leave chains such as 9 -> 5 -> 2. Shorten them to 9 -> 2.
        while not np.array_equal(root, root[root]):
            root = root[root]


def _distinct_colours(count: int) -> np.ndarray:
    """Bright colours. Steps of the golden ratio keep successive hues apart."""
    hue = (np.arange(count) * 0.618034) % 1.0
    channel_shift = np.array([0.0, 2 / 3, 1 / 3])
    distance = np.abs((hue[:, None] + channel_shift) % 1.0 - 0.5)
    strength = np.clip(distance * 6 - 1, 0, 1)
    return np.round(70 + 185 * strength).astype(np.uint8)


def _colour_regions(regions: np.ndarray, sizes: np.ndarray, min_area: int) -> np.ndarray:
    """Second pass: colour the regions that are large enough."""
    kept = np.flatnonzero(sizes >= min_area)
    kept = kept[np.argsort(-sizes[kept], kind="stable")]
    colours = _distinct_colours(kept.size)
    per_round = -(-kept.size // MAX_COLOUR_ROUNDS)  # rounded up

    # One colour per label. Whatever is not filled in stays black.
    palette = np.zeros((sizes.size, 3), dtype=np.uint8)
    for coloured in range(0, kept.size, max(1, per_round)):
        batch = slice(coloured, coloured + per_round)
        palette[kept[batch]] = colours[batch]
    return palette[regions]


def label_components(
    image: np.ndarray,
    connectivity: int = 8,
    threshold: int = 128,
    min_area: int = 50,
) -> np.ndarray:
    """Give every connected bright region of ``image`` its own colour.

    Args:
        image: ``uint8`` grayscale or RGB array.
        connectivity: 4 joins pixels that share a side, 8 also joins pixels
            that share only a corner.
        threshold: Pixels at least this bright (0-255) belong to a region.
        min_area: Regions with fewer pixels than this are dropped.

    Returns:
        A ``uint8`` RGB array with the same height and width as ``image``.
        Background is black.
    """
    if image.dtype != np.uint8:
        raise TypeError("label_components expects a uint8 image")
    if image.size == 0 or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")
    if min_area < 1:
        raise ValueError("min_area must be at least 1")

    brightness = _luma(image)
    foreground = brightness >= threshold
    # How far to the side a neighbour in the row above may be.
    reach = 1 if connectivity == 8 else 0

    runs = _find_runs(foreground)
    labels, label_count = _label_rows(runs, reach)
    links = _find_links(labels, reach)
    root = _merge_labels(links, label_count)

    regions = root[labels[1:, 1:-1]]
    sizes = np.bincount(regions.ravel(), minlength=label_count + 1)
    sizes[0] = 0  # the background is not a region
    return _colour_regions(regions, sizes, min_area)


def main() -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="python -m connected_components", description="Colour the connected bright regions of an image.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--connectivity", type=int, choices=[4, 8], default=8)
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--min-area", type=int, default=50)
    args = parser.parse_args()

    img = Image.open(args.input)
    if img.mode.startswith(("I", "F")):
        parser.error("only images with 8 bits per channel can be used")
    image = np.asarray(img.convert("L" if img.mode in ("1", "L", "LA") else "RGB"))
    result = label_components(image, args.connectivity, args.threshold, args.min_area)
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
