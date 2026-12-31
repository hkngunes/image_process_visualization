import math

import numpy as np
import pytest

from gamma_contrast import gamma_contrast
from gamma_contrast.gamma_contrast import _build_curve, _find_black, _find_white

RAMP = np.arange(256, dtype=np.uint8).reshape(16, 16)  # every level once


def _image(low=0, high=256, shape=(30, 41), seed=0):
    return np.random.default_rng(seed).integers(low, high, shape, dtype=np.uint8)


def _hist(image):
    return np.bincount(image.ravel(), minlength=256)


@pytest.mark.parametrize("gamma", [0.1, 0.5, 1, 1.3, 5])
@pytest.mark.parametrize("black, white", [(0, 255), (40, 180), (99, 100)])
def test_curve_matches_the_formula(gamma, black, white):
    curve = _build_curve(black, white, gamma)
    level = np.arange(256)
    expected = 255 * np.clip((level - black) / (white - black), 0, 1) ** (1 / gamma)
    assert np.abs(curve - expected).max() <= 0.5 + 1e-9
    assert (curve[:black + 1] == 0).all() and (curve[white:] == 255).all()
    assert (np.diff(curve) >= 0).all()


@pytest.mark.parametrize("cut", [0, 0.5, 1, 10, 33.3, 50, 99])
@pytest.mark.parametrize("seed", range(4))
def test_cuts_match_a_naive_count(cut, seed):
    rng = np.random.default_rng(seed)
    image = np.clip(rng.normal(120, 25, 777), 0, 255).astype(np.uint8)
    allowed = image.size * cut / 100
    black = max(v for v in range(256) if sum(p < v for p in image.tolist()) <= allowed)
    white = min(v for v in range(256) if sum(p > v for p in image.tolist()) <= allowed)
    assert _find_black(_hist(image), cut) == black
    assert _find_white(_hist(image), cut) == white


def test_cuts_on_a_known_image():
    image = np.repeat(np.array([10, 20, 30, 40, 50], np.uint8), 20)  # 20 percent each
    assert [_find_black(_hist(image), c) for c in (0, 19.9, 20, 40)] == [10, 10, 20, 30]
    assert [_find_white(_hist(image), c) for c in (0, 19.9, 20, 40)] == [50, 50, 40, 30]


def test_stretch_without_cuts_uses_the_full_range():
    image = _image(90, 131)
    out = gamma_contrast(image, 1, 0, 0)
    np.testing.assert_array_equal(out, np.round((image - 90.0) * 255 / 40))
    assert out.min() == 0 and out.max() == 255


def test_cut_ignores_a_few_extreme_pixels():
    image = _image(100, 150, (100, 100))
    image[0, 0], image[0, 1] = 0, 255
    assert gamma_contrast(image, 1, 0, 0).std() < 20  # two pixels prevent the stretch
    assert gamma_contrast(image, 1, 1, 1).std() > 60


def test_gamma_above_one_brightens():
    np.testing.assert_array_equal(gamma_contrast(RAMP, 1, 0, 0), RAMP)
    inner = RAMP.ravel()[1:-1]
    brighter = gamma_contrast(RAMP, 2, 0, 0).ravel()
    darker = gamma_contrast(RAMP, 0.5, 0, 0).ravel()
    assert (brighter[1:-1] > inner).mean() > 0.95 and (brighter[1:-1] >= inner).all()
    assert (darker[1:-1] < inner).mean() > 0.95 and (darker[1:-1] <= inner).all()
    assert brighter[64] == round(255 * math.sqrt(64 / 255))
    assert [brighter[0], brighter[-1], darker[0], darker[-1]] == [0, 255, 0, 255]


def test_colour_channels_share_the_curve_of_the_brightness():
    image = _image(30, 120, (20, 25, 3))
    luma = np.round(image @ [0.299, 0.587, 0.114]).astype(np.uint8)
    curve = _build_curve(_find_black(_hist(luma), 2), _find_white(_hist(luma), 3), 1.4)
    np.testing.assert_array_equal(gamma_contrast(image, 1.4, 2, 3), curve[image])


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1, 3)])
@pytest.mark.parametrize("level", [0, 77, 255])
def test_flat_images_only_get_gamma(shape, level):
    image = np.full(shape, level, np.uint8)
    np.testing.assert_array_equal(gamma_contrast(image, 1), image)
    assert (gamma_contrast(image, 2) == round(255 * math.sqrt(level / 255))).all()


def test_crossing_cuts_only_get_gamma():
    for image in (RAMP, _image(50, 60)):
        for cuts in ((50, 50), (90, 30), (99.9, 99.9)):
            np.testing.assert_array_equal(gamma_contrast(image, 1, *cuts), image)


def test_input_is_not_modified():
    image = _image(shape=(10, 11, 3))
    before = image.copy()
    gamma_contrast(image)
    np.testing.assert_array_equal(image, before)


def test_rejects_bad_input():
    good = _image()
    with pytest.raises(TypeError):
        gamma_contrast(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            gamma_contrast(bad)
    for params in ({"gamma": 0}, {"gamma": -1}, {"gamma": math.nan}, {"gamma": math.inf},
                   {"low_cut": -1}, {"low_cut": 100}, {"high_cut": 100}, {"high_cut": math.nan}):
        with pytest.raises(ValueError):
            gamma_contrast(good, **params)
