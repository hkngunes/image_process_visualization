import colorsys

import numpy as np
import pytest

from histogram_equalization import equalize_histogram
from histogram_equalization.histogram_equalization import _level_map


def _image(low, high, shape=(30, 40), seed=0):
    return np.random.default_rng(seed).integers(low, high, shape, dtype=np.uint8)


def _naive(channel):
    """The formula, counting the pixels for every pixel anew."""
    pixels = channel.ravel().tolist()
    darkest = pixels.count(min(pixels))
    out = [round(255 * (sum(q <= p for q in pixels) - darkest) / (len(pixels) - darkest)) for p in pixels]
    return np.array(out).reshape(channel.shape)


@pytest.mark.parametrize("low, high", [(20, 90), (0, 256), (200, 256), (100, 102)])
def test_matches_naive_count(low, high):
    image = _image(low, high)
    np.testing.assert_array_equal(equalize_histogram(image), _naive(image))


def test_known_answer():
    # Cumulative counts 1, 3, 4, 5, so shares 0, 2/4, 3/4, 4/4.
    image = np.array([[50, 60, 60, 70, 80]], np.uint8)
    np.testing.assert_array_equal(equalize_histogram(image), [[0, 128, 128, 191, 255]])


def test_mapping_never_reverses_levels():
    for seed in range(5):
        histogram = np.random.default_rng(seed).integers(0, 50, 256) * (np.arange(256) > 30 * seed)
        mapping = _level_map(histogram)
        assert (np.diff(mapping) >= 0).all()
        assert mapping[np.flatnonzero(histogram)[0]] == 0 and mapping[255] == 255


def test_histogram_becomes_flat():
    narrow = np.clip(np.random.default_rng(0).normal(100, 12, (200, 200)), 0, 255).astype(np.uint8)
    share_below = np.cumsum(np.bincount(equalize_histogram(narrow).ravel(), minlength=256)) / narrow.size
    even = np.arange(1, 257) / 256
    assert np.abs(share_below - even).max() < 0.05


@pytest.mark.parametrize("level", [0, 137, 255])
@pytest.mark.parametrize("shape", [(1, 1), (6, 7), (6, 7, 3)])
@pytest.mark.parametrize("mode", ["luma", "rgb"])
def test_flat_image_is_unchanged(level, shape, mode):
    image = np.full(shape, level, np.uint8)
    np.testing.assert_array_equal(equalize_histogram(image, mode), image)


@pytest.mark.parametrize("mode", ["luma", "rgb"])
def test_strength(mode):
    image = _image(0, 80, (40, 50, 3))
    before = image.copy()
    np.testing.assert_array_equal(equalize_histogram(image, mode, 0), image)
    half, full = equalize_histogram(image, mode, 0.5), equalize_histogram(image, mode)
    assert image.mean() < half.mean() < full.mean()
    np.testing.assert_array_equal(image, before)


def test_rgb_mode_treats_channels_separately():
    image = _image(30, 100, (30, 40, 3))
    out = equalize_histogram(image, "rgb")
    for c in range(3):
        np.testing.assert_array_equal(out[..., c], _naive(image[..., c]))


def test_luma_mode_keeps_hue():
    image = _image(60, 120, (30, 40, 3))
    out = equalize_histogram(image, "luma")
    unclipped = ((out > 0) & (out < 255)).all(axis=2)
    assert unclipped.mean() > 0.5
    hue = lambda pixels: [colorsys.rgb_to_hsv(*p)[0] for p in (pixels / 255).tolist()]
    np.testing.assert_allclose(hue(out[unclipped]), hue(image[unclipped]), atol=1e-9)


def test_gray_and_equal_channels_agree():
    gray = _image(40, 90)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    for mode in ("luma", "rgb"):
        out = equalize_histogram(rgb, mode)
        assert (out == equalize_histogram(gray)[..., None]).all()


def test_rejects_bad_input():
    good = _image(0, 256)
    with pytest.raises(TypeError):
        equalize_histogram(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            equalize_histogram(bad)
    with pytest.raises(ValueError):
        equalize_histogram(good, mode="hsv")
    for strength in (-0.1, 2, float("nan")):
        with pytest.raises(ValueError):
            equalize_histogram(good, strength=strength)
