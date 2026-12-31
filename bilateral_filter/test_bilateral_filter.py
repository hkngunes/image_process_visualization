import math

import numpy as np
import pytest

from bilateral_filter import bilateral_filter
from bilateral_filter.bilateral_filter import _weighted_average, _window_offsets


def _random(shape, seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _naive(image, spatial_sigma, colour_sigma):
    """The definition, one pixel and one neighbour at a time, not rounded."""
    pixels = image.reshape(*image.shape[:2], -1).astype(float)
    h, w, _ = pixels.shape
    radius = math.ceil(2 * spatial_sigma)
    out = np.zeros_like(pixels)
    for y in range(h):
        for x in range(w):
            total, weights = 0, 0
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dy * dy + dx * dx > radius * radius:
                        continue
                    # Outside the image, the nearest border pixel is repeated.
                    other = pixels[min(max(y + dy, 0), h - 1), min(max(x + dx, 0), w - 1)]
                    difference2 = np.mean((other - pixels[y, x]) ** 2)
                    weight = math.exp(-(dy * dy + dx * dx) / (2 * spatial_sigma**2)
                                      - difference2 / (2 * colour_sigma**2))
                    total = total + weight * other
                    weights += weight
            out[y, x] = total / weights
    return out


@pytest.mark.parametrize("shape", [(13, 17), (12, 9, 3), (1, 1), (1, 12), (12, 1, 3), (3, 4)])
@pytest.mark.parametrize("sigmas", [(1.0, 30.0), (2.3, 80.0), (0.5, 5.0)])
def test_matches_naive_loop(shape, sigmas):
    image = _random(shape)
    expected = _naive(image, *sigmas)
    channels = np.moveaxis(image.reshape(*shape[:2], -1), 2, 0).astype(np.float32)
    average = _weighted_average(channels, _window_offsets(sigmas[0]), *sigmas)
    np.testing.assert_allclose(np.moveaxis(average, 0, 2), expected, atol=0.01)
    out = bilateral_filter(image, *sigmas)
    assert out.shape == shape and out.dtype == np.uint8
    # Rounding can differ only where the exact average is about halfway.
    assert np.abs(out.reshape(expected.shape) - expected).max() < 0.51


def test_window_is_a_disc_from_the_centre_outwards():
    offsets = _window_offsets(1.0)
    assert len(offsets) == 13 and offsets[0].tolist() == [0, 0]
    assert (np.diff((offsets**2).sum(axis=1)) >= 0).all()


def test_large_colour_sigma_is_a_gaussian_blur():
    image = np.zeros((15, 15), np.uint8)
    image[7, 7] = 255
    out = bilateral_filter(image, 1.0, 1e6)
    y, x = np.mgrid[-7:8, -7:8]
    kernel = np.exp(-(x**2 + y**2) / 2) * (x**2 + y**2 <= 4)
    np.testing.assert_array_equal(out, np.round(255 * kernel / kernel.sum()))


def test_keeps_an_edge_and_removes_noise():
    clean = np.full((40, 40), 60.0)
    clean[:, 20:] = 190
    noisy = np.clip(clean + np.random.default_rng(0).normal(0, 10, clean.shape), 0, 255).astype(np.uint8)
    error = np.abs(bilateral_filter(noisy, 3, 40) - clean)
    assert error.mean() < 0.35 * np.abs(noisy - clean).mean()
    assert error[:, 19:21].max() < 20  # a Gaussian blur is off by about 60 here


def test_clean_step_is_unchanged():
    image = np.zeros((20, 20), np.uint8)
    image[:, 10:] = 255
    np.testing.assert_array_equal(bilateral_filter(image, 3, 20), image)


def test_gray_and_equal_channels_agree():
    gray = _random((20, 30))
    before = gray.copy()
    out = bilateral_filter(np.repeat(gray[..., None], 3, axis=2))
    np.testing.assert_allclose(out[..., 0].astype(int), bilateral_filter(gray).astype(int), atol=1)
    assert (out == out[..., :1]).all()
    np.testing.assert_array_equal(gray, before)


@pytest.mark.parametrize("level", [0, 137, 255])
def test_flat_image_is_unchanged(level):
    image = np.full((9, 11, 3), level, np.uint8)
    np.testing.assert_array_equal(bilateral_filter(image, 5, 0.1), image)


def test_rejects_bad_input():
    good = _random((5, 5))
    with pytest.raises(TypeError):
        bilateral_filter(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            bilateral_filter(bad)
    for sigmas in ((0, 10), (3, 0), (-1, 10), (3, float("nan")), (float("inf"), 10)):
        with pytest.raises(ValueError):
            bilateral_filter(good, *sigmas)
