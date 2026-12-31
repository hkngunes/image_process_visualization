import sys

import numpy as np
import pytest

from watershed import watershed

# "watershed.watershed" as an attribute is the function, so get the module here.
module = sys.modules["watershed.watershed"]


def _image(shape, seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _neighbours(y, x, shape):
    for ny, nx in ((y - 1, x), (y, x - 1), (y, x + 1), (y + 1, x)):
        if 0 <= ny < shape[0] and 0 <= nx < shape[1]:
            yield ny, nx


def _naive_markers(mask):
    """Number the groups with a plain search from every unvisited pixel."""
    labels, count = np.zeros(mask.shape, int), 0
    for start in zip(*np.nonzero(mask)):
        if labels[start]:
            continue
        count += 1
        labels[start], stack = count, [start]
        while stack:
            for n in _neighbours(*stack.pop(), mask.shape):
                if mask[n] and not labels[n]:
                    labels[n] = count
                    stack.append(n)
    return labels


def _naive_flood(height, markers):
    """Rescan the whole image for every ring of every level."""
    labels = markers.copy()
    for level in range(module.TOP + 1):
        changed = True
        while changed:
            before, changed = labels.copy(), False
            for p in np.ndindex(height.shape):
                if before[p] == 0 and height[p] <= level:
                    labels[p] = max((before[n] for n in _neighbours(*p, height.shape)), default=0)
                    changed |= bool(labels[p])
    return labels


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("share", [0.2, 0.55, 0.9])
def test_markers_match_a_plain_search(seed, share):
    mask = np.random.default_rng(seed).random((23, 31)) < share
    np.testing.assert_array_equal(module._number_markers(mask), _naive_markers(mask))


def test_markers_follow_a_spiral():
    mask = np.zeros((9, 9), bool)
    mask[0], mask[:, 8], mask[8], mask[2:, 0], mask[2, :7], mask[2:7, 6], mask[6, 2:7] = (True,) * 7
    assert module._number_markers(mask).max() == _naive_markers(mask).max() == 1


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("top", [4, 100])  # 4: many plateaus and ties
def test_flood_matches_a_naive_loop(seed, top):
    height = np.random.default_rng(seed).integers(0, top + 1, (14, 17))
    low = top // 8
    markers = _naive_markers(height <= low)
    np.testing.assert_array_equal(module._flood(height, markers, low), _naive_flood(height, markers))


def test_basins_meet_on_the_ridge():
    height = np.array([[0, 20, 60, 90, 40, 10, 0]])
    markers = np.array([[1, 0, 0, 0, 0, 0, 2]])
    labels = module._flood(height, markers, 0)
    np.testing.assert_array_equal(labels[0, [0, 1, 2, 4, 5, 6]], [1, 1, 1, 2, 2, 2])


def test_water_runs_down_behind_a_low_pass():
    # The right-hand valley has no marker: it fills once the pass at 30 is under water.
    height = np.array([[0, 30, 5, 5, 80, 0]])
    markers = np.array([[1, 0, 0, 0, 0, 2]])
    np.testing.assert_array_equal(module._flood(height, markers, 0)[0, :4], 1)


@pytest.mark.parametrize("sigma", [0.5, 2.0])
def test_blur_matches_the_2d_definition(sigma):
    gray = _image((12, 15)).astype(np.float32)
    r = int(np.ceil(3 * sigma))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    padded = np.pad(gray, r, mode="edge")
    expected = np.zeros(gray.shape)
    for i, j in np.ndindex(gray.shape):
        expected[i, j] = np.sum(padded[i:i + 2 * r + 1, j:j + 2 * r + 1] * kernel)
    np.testing.assert_allclose(module._blur(gray, sigma), expected, atol=1e-2)


def test_two_halves_become_two_regions():
    image = np.full((20, 30), 40, np.uint8)
    image[:, 15:] = 200
    out = watershed(image, smoothing=1)
    white = np.all(out == 255, axis=2)
    columns = np.flatnonzero(white.any(axis=0))
    assert columns.size == 1 and abs(columns[0] - 14.5) <= 1 and white[:, columns[0]].all()
    left, right = out[:, :columns[0]], out[:, columns[0] + 1:]
    assert len(np.unique(left.reshape(-1, 3), axis=0)) == 1
    assert len(np.unique(right[:, 1:].reshape(-1, 3), axis=0)) == 1
    assert not np.array_equal(left[0, 0], right[0, -1])


@pytest.mark.parametrize("value", [0, 77, 255])
def test_flat_image_is_one_region(value):
    out = watershed(np.full((12, 9), value, np.uint8))
    assert len(np.unique(out.reshape(-1, 3), axis=0)) == 1


def test_highest_threshold_gives_one_region():
    height = module._edge_height(_image((20, 20)).astype(np.float32))
    assert module._number_markers(height <= 100).max() == 1
    assert not np.any(np.all(watershed(_image((20, 20)) // 2, threshold=100) == 255, axis=2))


def test_gray_and_equal_rgb_agree():
    gray = _image((30, 40))
    np.testing.assert_array_equal(watershed(gray), watershed(np.repeat(gray[..., None], 3, axis=2)))


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1, 3), (2, 2), (33, 20, 3)])
@pytest.mark.parametrize("threshold, smoothing", [(0, 0), (0, 8), (100, 0), (20, 3)])
def test_shapes_and_extremes(shape, threshold, smoothing):
    image = _image(shape)
    before = image.copy()
    out = watershed(image, threshold, smoothing)
    assert out.shape == (*shape[:2], 3) and out.dtype == np.uint8
    np.testing.assert_array_equal(image, before)


def test_rejects_bad_input():
    good = _image((8, 8))
    with pytest.raises(TypeError):
        watershed(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            watershed(bad)
    for params in ({"threshold": -1}, {"threshold": 101}, {"smoothing": -1}, {"smoothing": float("nan")}):
        with pytest.raises(ValueError):
            watershed(good, **params)
