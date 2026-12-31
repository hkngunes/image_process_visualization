import numpy as np
import pytest

from histogram_matching import match_histogram


def _image(low, high, shape=(60, 80), seed=0):
    return np.random.default_rng(seed).integers(low, high, shape, dtype=np.uint8)


def _shares(a):
    return np.cumsum(np.bincount(a.ravel(), minlength=256)) / a.size


def test_matches_the_direct_definition():
    image, target = _image(20, 90), _image(100, 250, (31, 47), seed=1)
    mapping = np.searchsorted(_shares(target), _shares(image))
    np.testing.assert_array_equal(match_histogram(image, target), mapping[image])


def test_output_histogram_follows_target():
    image = _image(0, 256, (200, 200))
    target = _image(0, 256, (200, 200), seed=1) // 2 + 100
    assert np.abs(_shares(match_histogram(image, target)) - _shares(target)).max() < 0.01


@pytest.mark.parametrize("mode", ["rgb", "luma"])
def test_own_histogram_changes_nothing(mode):
    image = _image(0, 256, (40, 50, 3))
    np.testing.assert_array_equal(match_histogram(image, image, mode), image)


def test_rgb_mode_treats_channels_separately():
    image, target = _image(0, 100, (40, 50, 3)), _image(50, 256, (30, 30, 3), seed=1)
    out = match_histogram(image, target)
    for c in range(3):
        np.testing.assert_array_equal(out[..., c], match_histogram(image[..., c], target[..., c]))


def test_strength():
    image, target = _image(0, 50), _image(200, 256, seed=1)
    np.testing.assert_array_equal(match_histogram(image, target, strength=0), image)
    full, half = match_histogram(image, target), match_histogram(image, target, strength=0.5)
    assert image.mean() < half.mean() < full.mean()


@pytest.mark.parametrize("shape, target_shape", [((20, 30), (9, 9, 3)), ((20, 30, 3), (9, 9)), ((1, 1), (1, 1))])
def test_mixed_gray_and_colour(shape, target_shape):
    out = match_histogram(_image(0, 256, shape), _image(0, 256, target_shape))
    assert out.shape == shape and out.dtype == np.uint8


def test_rejects_bad_input():
    good = _image(0, 256)
    with pytest.raises(TypeError):
        match_histogram(good.astype(float), good)
    with pytest.raises(ValueError):
        match_histogram(good, good[None, None])
    with pytest.raises(ValueError):
        match_histogram(good, good, mode="hsv")
    with pytest.raises(ValueError):
        match_histogram(good, good, strength=2)
