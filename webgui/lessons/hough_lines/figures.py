"""Pictures for the lessons about Hough lines."""

from functools import lru_cache

import numpy as np

from hough_lines.hough_lines import ON_LINE, _collect_votes, _find_edges, _luma, _vote
from webgui.lessons import demo

ANGLES = np.deg2rad(np.arange(0, 180))


def _edges(id_):
    return _find_edges(_luma(demo(id_)))


@lru_cache(maxsize=None)
def _votes(id_, lines=0):
    """The vote space after the points of the ``lines`` clearest lines took their votes back."""
    edges = _edges(id_)
    height, width = edges.shape
    y, x = np.nonzero(edges)
    y, x = y - height // 2, x - width // 2
    votes = _collect_votes(x, y, ANGLES, edges.shape)
    for _ in range(lines):
        row, col = np.unravel_index(np.argmax(votes), votes.shape)
        away = x * np.cos(ANGLES[col]) + y * np.sin(ANGLES[col]) - (row - len(votes) // 2)
        on_line = np.abs(away) <= ON_LINE
        _vote(votes, x[on_line], y[on_line], ANGLES, -1)
        x, y = x[~on_line], y[~on_line]
    return votes


def _shown(votes, most):
    """White is the most votes. The power keeps faint curves visible."""
    return np.rint(255 * (votes / most) ** .7).astype(np.uint8)


def road_edges():
    return (255 * _edges("demo_13")).astype(np.uint8)


def shapes_edges():
    return (255 * _edges("demo_11")).astype(np.uint8)


def shapes_votes():
    """Angles across, distances from -150 to 151 down. Two distances share a row, the higher count is kept."""
    votes = _votes("demo_11")
    middle = len(votes) // 2
    pairs = votes[middle - 150:middle + 152].reshape(151, 2, -1).max(axis=1)
    return _shown(pairs, votes.max()).repeat(2, axis=0).repeat(2, axis=1)


def _road_cells(lines):
    """Close-up on the left side line of the road: angles 38 to 62, distances -36 to -14."""
    votes, middle = _votes("demo_13", lines), len(_votes("demo_13")) // 2
    part = votes[middle - 36:middle - 13, 38:63]
    return _shown(part, _votes("demo_13").max()).repeat(14, axis=0).repeat(14, axis=1)


def road_cells_0():
    return _road_cells(0)


def road_cells_1():
    return _road_cells(1)


def road_cells_3():
    return _road_cells(3)
