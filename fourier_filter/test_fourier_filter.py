import numpy as np
import pytest

from fourier_filter import fourier_filter
from fourier_filter.fourier_filter import (
    BACK, FORWARD, _build_mask, _transform_columns, _transform_image)


def _image(shape=(40, 50), seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _wave(period, shape=(96, 96)):
    """Vertical stripes around 128 that repeat every ``period`` pixels."""
    x = np.arange(shape[1]) + 0.5
    row = 128 + 60 * np.cos(2 * np.pi * x / period)
    return np.tile(np.round(row), (shape[0], 1)).astype(np.uint8)


@pytest.mark.parametrize("length", [1, 2, 8, 64])
@pytest.mark.parametrize("sign", [FORWARD, BACK])
def test_transform_matches_the_direct_sum(length, sign):
    values = np.random.default_rng(0).normal(size=(length, 3))
    expected = np.zeros((length, 3), complex)
    for k in range(length):
        for n in range(length):
            expected[k] += values[n] * np.exp(sign * 2j * np.pi * k * n / length)
    np.testing.assert_allclose(_transform_columns(values, sign), expected, atol=1e-4)


def test_image_transform_matches_numpy():
    values = _image((32, 128)).astype(float)
    expected = np.fft.fft2(values)
    np.testing.assert_allclose(_transform_image(values, FORWARD), expected,
                               atol=1e-5 * np.abs(expected).max())


@pytest.mark.parametrize("filter_type", ["low", "high"])
@pytest.mark.parametrize("cutoff, soft_edge", [(30, 10), (5, 0), (60, 40)])
def test_filter_matches_numpy_fft(filter_type, cutoff, soft_edge):
    image = _image((40, 100))
    size = (128, 256)  # next powers of two with a margin of 16 on each side
    top, left = (128 - 40) // 2, (256 - 100) // 2
    padded = np.pad(image.astype(float), ((top, 128 - 40 - top), (left, 256 - 100 - left)), "symmetric")
    fy, fx = np.fft.fftfreq(size[0])[:, None], np.fft.fftfreq(size[1])[None]
    radius = 200 * np.hypot(fy, fx)
    if soft_edge:
        keep = 0.5 + 0.5 * np.cos(np.pi * np.clip((radius - cutoff) / soft_edge, 0, 1))
    else:
        keep = (radius <= cutoff).astype(float)
    if filter_type == "high":
        keep = 1 - keep
    expected = np.fft.ifft2(np.fft.fft2(padded) * keep).real[top:top + 40, left:left + 100]
    expected = np.clip(expected + (128 if filter_type == "high" else 0), 0, 255)
    out = fourier_filter(image, filter_type, cutoff, soft_edge)
    assert np.abs(out - expected).max() < 0.51


def test_mask():
    low = _build_mask(64, 128, "low", 30, 10)
    assert low[32, 64] == 1 and low[0, 0] == 0  # centre kept, corner removed
    np.testing.assert_allclose(low + _build_mask(64, 128, "high", 30, 10), 1)
    assert set(np.unique(_build_mask(64, 128, "low", 30, 0))) == {0, 1}
    # Rows 32 and columns 64 apart are both the fastest wave: half way is 50 %.
    hard = _build_mask(64, 128, "low", 50, 0)
    assert hard[48, 64] == 1 and hard[49, 64] == 0
    assert hard[32, 96] == 1 and hard[32, 97] == 0


@pytest.mark.parametrize("shape", [(40, 50), (64, 64), (33, 20, 3)])
def test_keeping_every_wave_changes_nothing(shape):
    np.testing.assert_array_equal(fourier_filter(_image(shape), "low", 150), _image(shape))


@pytest.mark.parametrize("value", [0, 100, 255])
def test_flat_image(value):
    flat = np.full((20, 30), value, np.uint8)
    np.testing.assert_array_equal(fourier_filter(flat, "low"), flat)
    np.testing.assert_array_equal(fourier_filter(flat, "high"), 128)


def test_slow_waves_pass_low_and_fast_waves_pass_high():
    # A period of 4 pixels is 50 % of the fastest wave, 32 pixels is 6 %.
    # Both repeat exactly in the mirrored padding.
    slow, fast = _wave(32), _wave(4)
    assert np.abs(fourier_filter(slow, "low", 20, 5).astype(int) - slow).max() <= 1
    assert np.abs(fourier_filter(fast, "low", 20, 5).astype(int) - 128).max() <= 1
    assert np.abs(fourier_filter(slow, "high", 20, 5).astype(int) - 128).max() <= 1
    assert np.abs(fourier_filter(fast, "high", 20, 5).astype(int) - fast).max() <= 1


def test_opposite_borders_do_not_mix():
    image = np.zeros((64, 64), np.uint8)
    image[:, 32:] = 255
    out = fourier_filter(image, "low", 30, 30)
    assert out[:, 0].max() <= 2 and out[:, -1].min() >= 253


def test_colour_channels_are_separate():
    image = _image((30, 40, 3))
    before = image.copy()
    out = fourier_filter(image)
    np.testing.assert_array_equal(image, before)
    for c in range(3):
        np.testing.assert_array_equal(out[..., c], fourier_filter(image[..., c]))


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1, 3), (7, 5)])
@pytest.mark.parametrize("filter_type", ["low", "high"])
def test_tiny_images(shape, filter_type):
    out = fourier_filter(_image(shape), filter_type, 1, 0)
    assert out.shape == shape and out.dtype == np.uint8


def test_rejects_bad_input():
    good = _image()
    with pytest.raises(TypeError):
        fourier_filter(good.astype(float))
    for bad in (good[None, None], good[:0], _image((5, 5, 4))):
        with pytest.raises(ValueError):
            fourier_filter(bad)
    for params in ({"filter_type": "band"}, {"cutoff": -1}, {"cutoff": float("nan")}, {"soft_edge": 200}):
        with pytest.raises(ValueError):
            fourier_filter(good, **params)
