import itertools

import numpy as np
import pytest

from otsu_threshold import otsu_threshold
from otsu_threshold.otsu_threshold import LEVELS, _find_thresholds, _sweep


def _hist(image):
    return np.bincount(np.asarray(image).ravel(), minlength=LEVELS)


def _variance(pixels, thresholds):
    """Between-class variance straight from the definition."""
    edges = [-1, *thresholds, 255]
    result = 0.0
    for low, high in zip(edges, edges[1:]):
        group = pixels[(pixels > low) & (pixels <= high)]
        if group.size:
            result += group.size / pixels.size * (group.mean() - pixels.mean()) ** 2
    return result


def _paint(image, thresholds):
    shade = np.searchsorted(thresholds, image, side="left")
    return np.round(shade * 255 / len(thresholds)).astype(np.uint8)


@pytest.mark.parametrize("classes", [2, 3, 4])
@pytest.mark.parametrize("seed", range(4))
def test_matches_brute_force_over_all_combinations(classes, seed):
    rng = np.random.default_rng(seed)
    # 14 different levels, unevenly spaced and unevenly frequent.
    levels = np.sort(rng.choice(256, 14, replace=False)).astype(np.uint8)
    image = rng.choice(levels, (25, 40), p=rng.dirichlet(np.ones(14)))
    used = np.unique(image).tolist()

    # A threshold between two used levels splits the pixels like the lower one does.
    scores = {t: _variance(image, t) for t in itertools.combinations(used[:-1], classes - 1)}
    best = max(scores, key=scores.get)
    found = _find_thresholds(_hist(image), classes)
    assert _variance(image, found) == pytest.approx(scores[best])
    np.testing.assert_array_equal(otsu_threshold(image, classes), _paint(image, best))


def test_three_classes_on_all_256_levels():
    image = np.random.default_rng(0).integers(0, 256, 3000, dtype=np.uint8)
    hist, level = _hist(image).astype(float), np.arange(256)
    n, s = np.cumsum(hist), np.cumsum(hist * level)
    low, high = np.triu_indices(255, 1)  # every pair low < high
    score = (s[low]**2 / np.maximum(n[low], 1)
             + (s[high] - s[low])**2 / np.maximum(n[high] - n[low], 1)
             + (s[-1] - s[high])**2 / np.maximum(n[-1] - n[high], 1))
    best = np.argmax(score)
    assert _find_thresholds(_hist(image), 3) == [low[best], high[best]]


def test_variance_curve_matches_the_definition():
    image = np.random.default_rng(1).integers(30, 200, 500, dtype=np.uint8)
    n, s = np.cumsum(_hist(image)).astype(float), np.cumsum(_hist(image) * np.arange(256)).astype(float)
    best, curve = _sweep(s**2 / np.maximum(n, 1), n, s)
    expected = [_variance(image, [t]) for t in range(255)]
    np.testing.assert_allclose(curve[:255], expected, atol=1e-8)
    assert expected[best] == pytest.approx(max(expected))


@pytest.mark.parametrize("classes, centres", [(2, (60, 180)), (3, (40, 120, 210)), (4, (30, 95, 160, 230))])
def test_separates_clear_groups(classes, centres):
    rng = np.random.default_rng(0)
    truth = rng.integers(0, classes, (40, 50))
    image = (np.array(centres)[truth] + rng.integers(-12, 13, truth.shape)).astype(np.uint8)
    expected = np.round(truth * 255 / (classes - 1)).astype(np.uint8)
    np.testing.assert_array_equal(otsu_threshold(image, classes), expected)


@pytest.mark.parametrize("classes", [2, 3, 4])
def test_two_levels_become_black_and_white(classes):
    image = np.array([[90, 91], [91, 90]], np.uint8)
    np.testing.assert_array_equal(otsu_threshold(image, classes), [[0, 255], [255, 0]])


@pytest.mark.parametrize("classes", [2, 3, 4])
@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1, 3)])
@pytest.mark.parametrize("level, expected", [(0, 0), (77, 255), (255, 255)])
def test_flat_images(classes, shape, level, expected):
    out = otsu_threshold(np.full(shape, level, np.uint8), classes)
    assert out.shape == shape[:2] and out.dtype == np.uint8 and (out == expected).all()


def test_colour_uses_brightness_and_input_is_kept():
    gray = np.random.default_rng(0).integers(0, 256, (20, 30), dtype=np.uint8)
    rgb = np.stack([gray] * 3, axis=-1)
    before = rgb.copy()
    np.testing.assert_array_equal(otsu_threshold(rgb), otsu_threshold(gray))
    np.testing.assert_array_equal(rgb, before)


def test_rejects_bad_input():
    good = np.zeros((5, 5), np.uint8)
    with pytest.raises(TypeError):
        otsu_threshold(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            otsu_threshold(bad)
    for classes in (1, 5, 2.5):
        with pytest.raises(ValueError):
            otsu_threshold(good, classes)
