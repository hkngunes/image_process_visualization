import math

import numpy as np
import pytest

from sobel import sobel
from sobel.sobel import KERNEL_X, KERNEL_Y, _derivative


def _noise(shape=(17, 23), seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _naive_derivatives(image):
    h, w = image.shape
    kernel = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    dx, dy = np.zeros((h, w)), np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            for j in range(3):
                for i in range(3):
                    value = int(image[min(max(y + j - 1, 0), h - 1), min(max(x + i - 1, 0), w - 1)])
                    dx[y, x] += kernel[j][i] * value / 4
                    dy[y, x] += kernel[i][j] * value / 4
    return dx, dy


def _slope(right, down, size=9, middle=128):
    """An image that gets brighter by these amounts per pixel."""
    y, x = np.mgrid[:size, :size] - size // 2
    return (middle + right * x + down * y).astype(np.uint8)


@pytest.mark.parametrize("shape", [(17, 23), (1, 8), (8, 1), (1, 1), (2, 2)])
def test_matches_a_naive_loop(shape):
    image = _noise(shape)
    dx, dy = _naive_derivatives(image)
    np.testing.assert_array_equal(_derivative(image.astype(float), KERNEL_X), dx)
    np.testing.assert_array_equal(_derivative(image.astype(float), KERNEL_Y), dy)
    for threshold in (0, 60):
        strength = np.hypot(dx, dy)
        expected = np.where(strength >= threshold, np.minimum(2 * strength, 255), 0)
        out = sobel(image, threshold)
        assert out.dtype == np.uint8 and out.ndim == 2
        assert np.abs(out - expected).max() <= 0.5 + 1e-9


@pytest.mark.parametrize("right, down", [(3, 0), (0, 3), (-3, 4), (5, -5), (-2, -1)])
def test_slopes(right, down):
    image = _slope(right, down).astype(float)
    # Left and right neighbour are two pixels apart, hence twice the slope.
    assert (_derivative(image, KERNEL_X)[1:-1, 1:-1] == 2 * right).all()
    assert (_derivative(image, KERNEL_Y)[1:-1, 1:-1] == 2 * down).all()
    out = sobel(_slope(right, down), 0)
    assert (out[1:-1, 1:-1] == round(4 * math.hypot(right, down))).all()


def test_strength_of_a_border_is_its_height():
    image = np.zeros((6, 10), np.uint8)
    image[:, 5:] = 50
    out = sobel(image, 50)
    assert (out[:, 4:6] == 100).all()  # shown at twice the strength
    assert not out[:, :4].any() and not out[:, 6:].any()
    assert not sobel(image, 50.5).any()


def test_threshold_zero_keeps_the_faintest_edge():
    image = np.full((5, 6), 100, np.uint8)
    image[:, 3:] = 101
    assert (sobel(image, 0)[:, 2:4] == 2).all()


# Direction towards the brighter side, and the hue it should get.
@pytest.mark.parametrize("right, down, hue", [
    (4, 0, 0), (4, 4, 45), (0, 4, 90), (-4, 4, 135),
    (-4, 0, 180), (-4, -4, 225), (0, -4, 270), (4, -4, 315)])
def test_direction_colours(right, down, hue):
    import colorsys
    value = min(4 * math.hypot(right, down), 255)
    expected = np.array(colorsys.hsv_to_rgb(hue / 360, 1, value / 255)) * 255
    out = sobel(_slope(right, down), 0, "direction")
    assert out.shape == (9, 9, 3)
    assert np.abs(out[1:-1, 1:-1] - expected).max() <= 0.5 + 1e-6


def test_direction_is_as_bright_as_the_strength():
    image = _noise()
    np.testing.assert_array_equal(sobel(image, 40, "direction").max(axis=2), sobel(image, 40))


def test_colour_uses_brightness_and_input_is_kept():
    gray = _noise()
    rgb = np.stack([gray] * 3, axis=-1)
    before = rgb.copy()
    np.testing.assert_array_equal(sobel(rgb), sobel(gray))
    np.testing.assert_array_equal(rgb, before)


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (5, 6, 3)])
@pytest.mark.parametrize("level", [0, 77, 255])
@pytest.mark.parametrize("output", ["strength", "direction"])
def test_flat_images_are_black(shape, level, output):
    out = sobel(np.full(shape, level, np.uint8), 0, output)
    assert out.shape[:2] == shape[:2] and out.dtype == np.uint8 and not out.any()


def test_rejects_bad_input():
    good = _noise()
    with pytest.raises(TypeError):
        sobel(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            sobel(bad)
    for params in ({"threshold": -1}, {"threshold": math.nan}, {"output": "angle"}):
        with pytest.raises(ValueError):
            sobel(good, **params)
