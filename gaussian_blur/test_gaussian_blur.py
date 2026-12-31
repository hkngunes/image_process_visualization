import numpy as np
import pytest

from gaussian_blur import gaussian_blur
from gaussian_blur.gaussian_blur import _blur_sideways, _blur_up_and_down, _gaussian_weights


def _image(shape, seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _direct(image, size, sigma):
    """One pass with the full 2-D kernel, pixel by pixel, border repeated."""
    h, w = image.shape
    r = size // 2
    out = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            total = weight_sum = 0.0
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    weight = np.exp(-(dx * dx + dy * dy) / (2 * sigma**2))
                    total += weight * image[min(max(y + dy, 0), h - 1), min(max(x + dx, 0), w - 1)]
                    weight_sum += weight
            out[y, x] = total / weight_sum
    return out


@pytest.mark.parametrize("shape", [(9, 12), (1, 8), (7, 1), (3, 4)])
@pytest.mark.parametrize("size, sigma", [(1, 2.0), (3, 0.8), (7, 1.5), (9, 20.0)])
def test_two_passes_equal_the_direct_2d_loop(shape, size, sigma):
    image = _image(shape)
    weights = _gaussian_weights(size, sigma)
    exact = _blur_up_and_down(_blur_sideways(image[..., None].astype(float), weights), weights)
    np.testing.assert_allclose(exact[..., 0], _direct(image, size, sigma), rtol=1e-12)
    np.testing.assert_array_equal(gaussian_blur(image, size, sigma), np.round(exact[..., 0]))


@pytest.mark.parametrize("size, sigma", [(1, 0.1), (3, 0.1), (5, 1), (31, 5), (51, 20), (51, 0.5)])
def test_weights(size, sigma):
    weights = _gaussian_weights(size, sigma)
    assert len(weights) == size and weights.sum() == pytest.approx(1)
    np.testing.assert_allclose(weights, weights[::-1])
    assert weights.argmax() == size // 2


def test_a_single_bright_pixel_turns_into_the_kernel():
    image = np.zeros((15, 17), np.uint8)
    image[7, 8] = 255
    weights = _gaussian_weights(7, 1.2)
    expected = np.zeros(image.shape)
    expected[4:11, 5:12] = 255 * np.outer(weights, weights)
    np.testing.assert_array_equal(gaussian_blur(image, 7, 1.2), np.round(expected))


def test_flat_images_and_mean_brightness_stay():
    flat = np.full((20, 30, 3), (10, 128, 255), np.uint8)
    np.testing.assert_array_equal(gaussian_blur(flat), flat)
    dot = np.zeros((101, 101), np.uint8)
    dot[40:60, 40:60] = 200
    assert gaussian_blur(dot, 13, 2).mean() == pytest.approx(dot.mean(), rel=0.01)


def test_more_sigma_blurs_more_and_a_small_kernel_limits_it():
    image = _image((60, 60))
    spread = [gaussian_blur(image, 31, s).std() for s in (0.5, 1, 2, 4)]
    assert spread == sorted(spread, reverse=True)
    assert gaussian_blur(image, 3, 5).std() > gaussian_blur(image, 31, 5).std()
    np.testing.assert_array_equal(gaussian_blur(image, 1, 5), image)
    # A bell much wider than the kernel is flat inside it: a plain average.
    np.testing.assert_allclose(_gaussian_weights(5, 1000), 0.2, rtol=1e-5)


def test_colours_are_blurred_separately_and_input_is_kept():
    image = _image((25, 31, 3))
    before = image.copy()
    out = gaussian_blur(image, 9, 2)
    for c in range(3):
        np.testing.assert_array_equal(out[..., c], gaussian_blur(image[..., c], 9, 2))
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize("shape", [(1, 1), (1, 30), (30, 1, 3), (2, 3)])
def test_images_smaller_than_the_kernel(shape):
    out = gaussian_blur(_image(shape), 51, 20)
    assert out.shape == shape and out.dtype == np.uint8


def test_rejects_bad_input():
    good = _image((9, 9))
    with pytest.raises(TypeError):
        gaussian_blur(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            gaussian_blur(bad)
    for params in ({"size": 4}, {"size": 0}, {"size": -3}, {"sigma": 0}, {"sigma": float("nan")}):
        with pytest.raises(ValueError):
            gaussian_blur(good, **params)
