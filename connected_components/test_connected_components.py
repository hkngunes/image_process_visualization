import numpy as np
import pytest

from connected_components import label_components
from connected_components.connected_components import MAX_COLOUR_ROUNDS, _find_links, _find_runs, _label_rows, _merge_labels

SIDES = ((-1, 0), (1, 0), (0, -1), (0, 1))
CORNERS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _regions(foreground, connectivity):
    """The region numbers the algorithm finds, before any colouring."""
    reach = 1 if connectivity == 8 else 0
    labels, count = _label_rows(_find_runs(foreground), reach)
    return _merge_labels(_find_links(labels, reach), count)[labels[1:, 1:-1]]


def _flood_fill(foreground, connectivity):
    """Independent reference: grow each region pixel by pixel."""
    neighbours = SIDES + CORNERS if connectivity == 8 else SIDES
    out = np.zeros(foreground.shape, int)
    count = 0
    for start in zip(*np.nonzero(foreground)):
        if out[start]:
            continue
        count += 1
        out[start] = count
        todo = [start]
        while todo:
            y, x = todo.pop()
            for dy, dx in neighbours:
                p = y + dy, x + dx
                if 0 <= p[0] < out.shape[0] and 0 <= p[1] < out.shape[1] and foreground[p] and not out[p]:
                    out[p] = count
                    todo.append(p)
    return out


def _in_reading_order(regions):
    """Renumber regions by their first pixel, so that two results can be compared."""
    ids, first, inverse = np.unique(regions, return_index=True, return_inverse=True)
    rank = np.zeros(ids.size, int)
    foreground = ids > 0
    rank[foreground] = np.argsort(np.argsort(first[foreground])) + 1
    return rank[inverse].reshape(regions.shape)


def _colours(out):
    return {tuple(c) for c in out.reshape(-1, 3).tolist()} - {(0, 0, 0)}


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("share", [0.2, 0.4, 0.5, 0.6, 0.8])
def test_same_regions_as_flood_fill(connectivity, share):
    for seed, shape in enumerate([(40, 50), (1, 60), (60, 1), (7, 31), (30, 30)]):
        foreground = np.random.default_rng(seed).random(shape) < share
        expected = _flood_fill(foreground, connectivity)
        np.testing.assert_array_equal(_in_reading_order(_regions(foreground, connectivity)), expected)


@pytest.mark.parametrize("connectivity", [4, 8])
def test_long_winding_regions(connectivity):
    comb = np.zeros((41, 81), bool)
    comb[:, ::2] = True      # separate teeth...
    comb[-1] = True          # ...that only meet in the last row
    spiral = np.zeros((31, 31), bool)
    y, x, dy, dx = 0, 0, 0, 1
    for length in [30, 30, 30] + [n for n in range(28, 1, -2) for _ in range(2)]:
        for _ in range(length):
            spiral[y, x] = True
            y, x = y + dy, x + dx
        dy, dx = dx, -dy
    for foreground in (comb, spiral, spiral.T, comb[::-1]):
        regions = _regions(foreground, connectivity)
        np.testing.assert_array_equal(regions, foreground.astype(int))


def test_output_matches_flood_fill_with_minimum_area():
    image = np.random.default_rng(3).integers(0, 256, (40, 50), dtype=np.uint8)
    expected = _flood_fill(image >= 150, 4)
    sizes = np.bincount(expected.ravel())
    sizes[0] = 0
    out = label_components(image, 4, 150, 5)
    np.testing.assert_array_equal(out.any(axis=2), sizes[expected] >= 5)
    colours = [np.unique(out[expected == k], axis=0) for k in np.flatnonzero(sizes >= 5)]
    assert all(len(c) == 1 for c in colours)  # one colour per region...
    assert len(_colours(out)) == len(colours)  # ...and no colour used twice


def test_corners_join_only_with_8_connectivity():
    diagonal = np.eye(6, dtype=np.uint8) * 255
    for image in (diagonal, diagonal[::-1]):
        assert len(_colours(label_components(image, 8, 128, 1))) == 1
        assert len(_colours(label_components(image, 4, 128, 1))) == 6
        assert not label_components(image, 4, 128, 2).any()


def test_threshold_and_minimum_area_are_inclusive():
    image = np.array([[100, 100, 100, 0, 99, 99]], np.uint8)
    np.testing.assert_array_equal(label_components(image, 8, 100, 3).any(axis=2), image == 100)
    assert not label_components(image, 8, 100, 4).any()
    assert not label_components(image, 8, 101, 1).any()


def test_more_regions_than_colour_rounds():
    image = np.zeros((60, 60), np.uint8)
    image[::2, ::2] = 255
    assert (image > 0).sum() > MAX_COLOUR_ROUNDS
    np.testing.assert_array_equal(label_components(image, 8, 128, 1).any(axis=2), image > 0)


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (6, 5)])
def test_black_and_white(shape):
    assert not label_components(np.zeros(shape, np.uint8), 8, 1, 1).any()
    for connectivity in (4, 8):
        out = label_components(np.zeros((*shape, 3), np.uint8), connectivity, 0, 1)
        assert out.shape == (*shape, 3) and out.dtype == np.uint8
        assert len(_colours(out)) == 1 and out.any(axis=2).all()


def test_rgb_uses_brightness_and_input_is_kept():
    gray = np.random.default_rng(0).integers(0, 256, (20, 30), dtype=np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    before = rgb.copy()
    np.testing.assert_array_equal(label_components(rgb, min_area=1), label_components(gray, min_area=1))
    np.testing.assert_array_equal(rgb, before)


def test_rejects_bad_input():
    good = np.zeros((5, 5), np.uint8)
    with pytest.raises(TypeError):
        label_components(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            label_components(bad)
    for params in ({"connectivity": 6}, {"threshold": -1}, {"threshold": 256}, {"min_area": 0}):
        with pytest.raises(ValueError):
            label_components(good, **params)
