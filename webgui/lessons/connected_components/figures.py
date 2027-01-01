"""In-between results for the lessons about connected components."""

import numpy as np

from connected_components import label_components
from connected_components.connected_components import (
    _distinct_colours, _find_links, _find_runs, _label_rows, _merge_labels)
from webgui.lessons import demo

COIN = (slice(90, 150), slice(238, 302))  # second row, fifth coin


def _coin_labels() -> tuple[np.ndarray, np.ndarray]:
    """Labels around one coin after the first pass, and the root of every label."""
    labels, count = _label_rows(_find_runs(demo("demo_7") >= 128), 1)
    root = _merge_labels(_find_links(labels, 1), count)
    return labels[1:, 1:-1][COIN], root


def _paint(labels: np.ndarray) -> np.ndarray:
    numbers, index = np.unique(labels, return_inverse=True)
    colours = _distinct_colours(numbers.size)
    colours[0] = 0  # the background
    return colours[index.reshape(labels.shape)]


def first_labels() -> np.ndarray:
    return _paint(_coin_labels()[0])


def merged_labels() -> np.ndarray:
    labels, root = _coin_labels()
    return _paint(root[labels])


def ink() -> np.ndarray:
    """The dark writing of the Text demo, found in the inverted image."""
    return label_components(255 - demo("demo_9"), threshold=160, min_area=20)
