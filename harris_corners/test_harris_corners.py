import numpy as np
import pytest

from harris_corners import harris_corners
from harris_corners.harris_corners import (MARKER_COLOUR, MAX_CORNERS, _corner_score, _gradients,
                                           _highest_nearby, _pick_corners, _window_sum, _window_weights)


def _score(gray, k=0.05, sigma=1.5):
    dx, dy = _gradients(gray.astype(float))
    w = _window_weights(sigma)
    return _corner_score(_window_sum(dx * dx, w), _window_sum(dy * dy, w), _window_sum(dx * dy, w), k)


def _corners(gray, k=0.05, threshold=0.03, sigma=1.5):
    return _pick_corners(_score(gray, k, sigma), threshold, int(np.ceil(2 * sigma)))


def _rectangle():
    image = np.full((90, 120), 30, np.uint8)
    image[20:70, 30:95] = 220
    return image


def _near(found, expected, distance=2):
    """Every expected corner is found once, and nothing else."""
    return len(found) == len(expected) and all(
        min(np.hypot(y - ey, x - ex) for y, x in found) <= distance for ey, ex in expected)


def test_score_matches_a_naive_loop():
    """Sobel, a full 2-D window and eigenvalues, pixel by pixel."""
    image = np.random.default_rng(0).integers(0, 256, (9, 11)).astype(float)
    k, sigma = 0.06, 0.8
    h, w = image.shape
    at = lambda a, y, x: a[min(max(y, 0), h - 1), min(max(x, 0), w - 1)]
    sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    dx, dy = np.zeros((h, w)), np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            for i in range(3):
                for j in range(3):
                    dx[y, x] += sobel[i, j] * at(image, y + i - 1, x + j - 1)
                    dy[y, x] += sobel[j, i] * at(image, y + i - 1, x + j - 1)

    r = int(np.ceil(3 * sigma))
    expected = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            matrix, total = np.zeros((2, 2)), 0.0
            for i in range(-r, r + 1):
                for j in range(-r, r + 1):
                    weight = np.exp(-(i * i + j * j) / (2 * sigma**2))
                    change = np.array([at(dx, y + i, x + j), at(dy, y + i, x + j)])
                    matrix += weight * np.outer(change, change)
                    total += weight
            a, b = np.linalg.eigvalsh(matrix / total)
            expected[y, x] = a * b - k * (a + b) ** 2
    np.testing.assert_allclose(_score(image, k, sigma), expected, rtol=1e-9, atol=1e-6)


def test_highest_nearby_matches_a_naive_loop():
    a = np.random.default_rng(1).normal(size=(8, 13))
    expected = [[a[max(0, y - 2):y + 3, max(0, x - 2):x + 3].max() for x in range(13)] for y in range(8)]
    np.testing.assert_array_equal(_highest_nearby(a, 2), expected)


@pytest.mark.parametrize("sigma", [0.5, 1.5, 3.0])
def test_rectangle_has_exactly_four_corners(sigma):
    expected = [(19.5, 29.5), (19.5, 94.5), (69.5, 29.5), (69.5, 94.5)]
    assert _near(_corners(_rectangle(), sigma=sigma), expected, distance=1 + sigma)
    assert _near(_corners(255 - _rectangle(), sigma=sigma), expected, distance=1 + sigma)


def test_score_sign_tells_corner_edge_and_flat_apart():
    score = _score(_rectangle())
    assert score[20, 30] > 1000
    assert score[45, 30] < -1000 and score[20, 60] < -1000
    assert abs(score[45, 60]) < 1e-9 and abs(score[5, 5]) < 1e-9


@pytest.mark.parametrize("angle", [0, 20, 45, 77, 90, 135])
def test_straight_edge_has_no_corners(angle):
    y, x = np.indices((100, 100)) - 50
    side = x * np.cos(np.deg2rad(angle)) + y * np.sin(np.deg2rad(angle)) + 0.3
    image = np.round(30 + 200 * np.clip(side + 0.5, 0, 1)).astype(np.uint8)
    assert _corners(image) == []
    np.testing.assert_array_equal(harris_corners(image), np.stack([image] * 3, axis=-1))


def test_chessboard_crossings():
    image = (np.indices((100, 120)) // 20).sum(axis=0) % 2 * 200 + 20
    crossings = [(y - 0.5, x - 0.5) for y in range(20, 100, 20) for x in range(20, 120, 20)]
    assert _near(_corners(image.astype(np.uint8)), crossings, distance=1)


def test_corners_come_strongest_first_and_apart():
    image = np.random.default_rng(0).integers(0, 256, (80, 80), dtype=np.uint8)
    score, corners = _score(image), _corners(image, threshold=0.05)
    values = [score[c] for c in corners]
    assert len(corners) > 10 and values == sorted(values, reverse=True)
    for i, (y, x) in enumerate(corners):
        assert all(max(abs(y - v), abs(x - u)) > 3 for v, u in corners[:i])


def test_parameters():
    image = _rectangle()
    image[69, 94] = image[68, 94] = image[69, 93] = 30  # blunt, so weaker than the others
    assert len(_corners(image, threshold=1.0)) < len(_corners(image, threshold=0.03)) == 4
    noise = np.random.default_rng(0).integers(0, 256, (100, 100), dtype=np.uint8)
    assert 0 < (_score(noise, k=0.2) > 0).sum() < (_score(noise, k=0.02) > 0).sum()


def test_number_of_corners_is_limited():
    noise = np.random.default_rng(0).integers(0, 256, (300, 300), dtype=np.uint8)
    assert len(_corners(noise)) == MAX_CORNERS


def test_markers_surround_the_corners():
    marked = np.all(harris_corners(_rectangle()) == MARKER_COLOUR, axis=-1)
    y, x = np.nonzero(marked)
    away = np.min([np.hypot(y - cy, x - cx) for cy, cx in _corners(_rectangle())], axis=0)
    assert marked.any() and 4 <= away.min() and away.max() <= 6


def test_colour_equals_gray_and_input_is_kept():
    rgb = np.stack([_rectangle()] * 3, axis=-1)
    before = rgb.copy()
    np.testing.assert_array_equal(harris_corners(rgb), harris_corners(_rectangle()))
    np.testing.assert_array_equal(rgb, before)


@pytest.mark.parametrize("shape", [(1, 1), (1, 30), (30, 1, 3), (2, 3)])
@pytest.mark.parametrize("value", [0, 255])
def test_flat_and_tiny_images_have_no_corners(shape, value):
    out = harris_corners(np.full(shape, value, np.uint8), 0, 0.01, 5)
    assert out.shape == shape[:2] + (3,) and out.dtype == np.uint8
    assert (out == value).all()


def test_rejects_bad_input():
    good = np.zeros((9, 9), np.uint8)
    with pytest.raises(TypeError):
        harris_corners(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            harris_corners(bad)
    for params in ({"k": -0.1}, {"k": 0.25}, {"threshold": 0}, {"threshold": 1.1}, {"sigma": 0}):
        with pytest.raises(ValueError):
            harris_corners(good, **params)
