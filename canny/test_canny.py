import math

import numpy as np
import pytest

from canny import canny
from canny.canny import _blur, _gaussian_kernel, _gradient, _thin


def _noise(shape=(24, 31), seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _naive_canny(image, sigma, low, high):
    """Pixel by pixel, straight from the definition."""
    h, w = image.shape

    def at(a, y, x):  # repeat the border
        return a[min(max(y, 0), h - 1)][min(max(x, 0), w - 1)]

    r = math.ceil(3 * sigma)
    weight = {(j, i): math.exp(-(i * i + j * j) / (2 * sigma**2)) if sigma else 1.0
              for j in range(-r, r + 1) for i in range(-r, r + 1)}
    total = sum(weight.values())
    gray = image.astype(float).tolist()
    blurred = [[sum(k * at(gray, y + j, x + i) for (j, i), k in weight.items()) / total
                for x in range(w)] for y in range(h)]

    strength, step = {}, {}
    for y in range(h):
        for x in range(w):
            gx = sum(k * (at(blurred, y + d, x + 1) - at(blurred, y + d, x - 1))
                     for d, k in ((-1, 1), (0, 2), (1, 1))) / 4
            gy = sum(k * (at(blurred, y + 1, x + d) - at(blurred, y - 1, x + d))
                     for d, k in ((-1, 1), (0, 2), (1, 1))) / 4
            strength[y, x] = round(math.hypot(gx, gy), 6)
            angle = math.degrees(math.atan2(gy, gx)) % 180
            step[y, x] = ((0, 1) if angle < 22.5 or angle >= 157.5 else (1, 1) if angle < 67.5
                          else (1, 0) if angle < 112.5 else (1, -1))

    peaks = {}
    for (y, x), s in strength.items():
        dy, dx = step[y, x]
        if s > strength.get((y - dy, x - dx), 0) and s >= strength.get((y + dy, x + dx), 0):
            peaks[y, x] = s

    out = np.zeros((h, w), np.uint8)
    stack = [p for p, s in peaks.items() if s >= high]
    while stack:
        y, x = stack.pop()
        if out[y, x]:
            continue
        out[y, x] = 255
        stack += [(y + j, x + i) for j in (-1, 0, 1) for i in (-1, 0, 1)
                  if peaks.get((y + j, x + i), -1) >= low]
    return out


@pytest.mark.parametrize("sigma, low, high", [(0, 60, 150), (1, 15, 40), (1.4, 5, 25), (2, 0, 12)])
def test_matches_a_naive_version(sigma, low, high):
    for seed in range(3):
        image = _noise(seed=seed)
        out = canny(image, sigma, low, high)
        assert 0 < (out > 0).mean() < 0.5
        np.testing.assert_array_equal(out, _naive_canny(image, sigma, low, high))


def test_blur_of_a_single_dot_is_the_gaussian():
    dot = np.zeros((21, 21))
    dot[10, 10] = 1
    y, x = np.mgrid[-10:11, -10:11]
    expected = np.exp(-(x**2 + y**2) / (2 * 1.5**2)) * (np.maximum(abs(x), abs(y)) <= 5)
    np.testing.assert_allclose(_blur(dot, _gaussian_kernel(1.5)), expected / expected.sum(), atol=1e-12)


def test_gradient_of_a_slope():
    y, x = np.mgrid[:9, :9].astype(float)
    grad_x, grad_y, strength = _gradient(3 * x + 4 * y)
    # Between the two neighbours lie two pixels, so a slope of 3 per pixel gives 6.
    np.testing.assert_allclose(grad_x[1:-1, 1:-1], 6)
    np.testing.assert_allclose(grad_y[1:-1, 1:-1], 8)
    np.testing.assert_allclose(strength[1:-1, 1:-1], 10)


@pytest.mark.parametrize("sigma", [0, 1.4, 4])
def test_a_straight_border_gives_one_thin_line(sigma):
    image = np.zeros((40, 60), np.uint8)
    image[:, 30:] = 200
    for picture in (image, image[:, ::-1], image.T):
        out = canny(picture, sigma, 5, 20)
        lines = out if picture.shape == image.shape else out.T
        assert (np.count_nonzero(lines, axis=1) == 1).all()  # one pixel in every row
        assert np.flatnonzero(lines[0])[0] in (29, 30)
        assert (lines == lines[0]).all()


def test_strength_is_the_step_height():
    image = np.zeros((9, 20), np.uint8)
    image[:, 10:] = 50
    assert canny(image, 0, 50, 50).any()
    assert not canny(image, 0, 50, 51).any()


def test_thinning_only_removes_pixels():
    blurred = _blur(_noise().astype(float), _gaussian_kernel(1))
    grad_x, grad_y, strength = _gradient(blurred)
    thin = _thin(strength, grad_x, grad_y)
    kept = thin > 0
    assert 0 < kept.mean() < 0.5
    np.testing.assert_array_equal(thin[kept], strength[kept])


def test_weak_edges_stay_only_when_connected():
    image = np.zeros((60, 60), np.uint8)
    image[:, 20:] = np.linspace(100, 20, 60)[:, None]  # a border that fades downwards
    image[40:50, 4:12] = 20                            # a faint square on its own
    out = canny(image, 0, 10, 60)
    assert (out[:, 18:22] > 0).any(axis=1).all()  # followed all the way down
    assert not out[36:54, :16].any()              # equally faint, not connected
    assert canny(image, 0, 10, 10)[36:54, :16].any()


def test_low_above_high_counts_as_equal():
    image = _noise()
    np.testing.assert_array_equal(canny(image, 1, 90, 30), canny(image, 1, 30, 30))


def test_colour_uses_brightness():
    gray = _noise()
    np.testing.assert_array_equal(canny(np.stack([gray] * 3, axis=-1), 1), canny(gray, 1))
    assert canny(_noise((20, 30, 3))).shape == (20, 30)


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (2, 2, 3)])
@pytest.mark.parametrize("level", [0, 77, 255])
@pytest.mark.parametrize("sigma", [0, 1.4, 5])
def test_flat_images_have_no_edges(shape, level, sigma):
    out = canny(np.full(shape, level, np.uint8), sigma, 0, 0)
    assert out.shape == shape[:2] and out.dtype == np.uint8 and not out.any()


def test_input_is_not_modified():
    image = _noise()
    before = image.copy()
    canny(image)
    np.testing.assert_array_equal(image, before)


def test_rejects_bad_input():
    good = _noise()
    with pytest.raises(TypeError):
        canny(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            canny(bad)
    for params in ({"sigma": -1}, {"sigma": math.nan}, {"low": -1}, {"high": -1}, {"high": math.inf}):
        with pytest.raises(ValueError):
            canny(good, **params)
