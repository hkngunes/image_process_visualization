import numpy as np
import pytest

from unsharp_mask import unsharp_mask


def _image(shape, seed=0, low=0, high=256):
    return np.random.default_rng(seed).integers(low, high, shape, dtype=np.uint8)


def _naive(image, amount, radius, threshold):
    """The formula pixel by pixel, with a 2-D blur over clamped neighbours."""
    rgb = image.astype(float)
    gray = rgb if image.ndim == 2 else rgb @ [0.299, 0.587, 0.114]
    h, w = gray.shape
    r = int(np.ceil(3 * radius))
    out = np.zeros(image.shape)
    for y, x in np.ndindex(h, w):
        total = weights = 0.0
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                weight = np.exp(-(dx**2 + dy**2) / (2 * radius**2))
                total += weight * gray[min(max(y + dy, 0), h - 1), min(max(x + dx, 0), w - 1)]
                weights += weight
        difference = gray[y, x] - total / weights
        change = amount * difference if abs(difference) > threshold else 0
        out[y, x] = np.clip(rgb[y, x] + change, 0, 255)
    return out


@pytest.mark.parametrize("shape", [(11, 14), (9, 12, 3)])
@pytest.mark.parametrize("amount, radius, threshold", [(1, 1, 0), (2.5, 0.6, 20), (0.7, 2, 5)])
def test_matches_the_direct_formula(shape, amount, radius, threshold):
    image = _image(shape)
    expected = _naive(image, amount, radius, threshold)
    # Half a level for the rounding, and a little for 32-bit floats.
    assert np.abs(unsharp_mask(image, amount, radius, threshold) - expected).max() <= 0.501


@pytest.mark.parametrize("shape", [(30, 40), (30, 40, 3)])
def test_amount_zero_changes_nothing(shape):
    image = _image(shape)
    np.testing.assert_array_equal(unsharp_mask(image, amount=0, threshold=0), image)


@pytest.mark.parametrize("value", [0, 90, 255])
def test_flat_image_stays_flat(value):
    image = np.full((20, 25, 3), value, np.uint8)
    np.testing.assert_array_equal(unsharp_mask(image, 5, 3, 0), image)


def test_edge_overshoots_on_both_sides():
    image = np.full((9, 40), 100, np.uint8)
    image[:, 20:] = 150
    row = unsharp_mask(image, 1, 2, 0)[4].astype(int)
    assert row[19] < 100 and row[20] > 150
    assert row.argmin() == 19 and row.argmax() == 20
    np.testing.assert_array_equal(row[:10], 100)
    np.testing.assert_array_equal(row[-10:], 150)
    np.testing.assert_array_equal(100 - row[:20][::-1], row[20:] - 150)  # symmetric


def test_strong_edges_clip_instead_of_wrapping_around():
    image = np.full((9, 40), 5, np.uint8)
    image[:, 20:] = 250
    out = unsharp_mask(image, 5, 2, 0)
    assert out[4, 19] == 0 and out[4, 20] == 255
    assert out[:, :20].max() <= 5 and out[:, 20:].min() >= 250


def test_threshold_keeps_weak_noise_but_not_the_edge():
    image = _image((40, 60), low=98, high=103)
    image[:, 30:] += 100
    out = unsharp_mask(image, 2, 1, 6)
    np.testing.assert_array_equal(out[:, :25], image[:, :25])
    np.testing.assert_array_equal(out[:, 35:], image[:, 35:])
    assert np.all(out[:, 29] < image[:, 29]) and np.all(out[:, 30] > image[:, 30])


def test_threshold_is_inclusive():
    """A difference of exactly the threshold is ignored."""
    module = __import__("sys").modules["unsharp_mask.unsharp_mask"]
    image = np.zeros((7, 7), np.uint8)
    image[3, 3] = 200
    gray = image.astype(np.float32)
    exact = float((gray - module._blur(gray, module._gaussian_kernel(1)))[3, 3])
    assert unsharp_mask(image, 0.2, 1, exact)[3, 3] == 200
    assert unsharp_mask(image, 0.2, 1, np.nextafter(np.float32(exact), np.float32(0)))[3, 3] > 200


def test_colour_differences_stay_the_same():
    """No fringes: red, green and blue move together wherever nothing clips."""
    image = _image((30, 40, 3), low=100, high=150)
    out = unsharp_mask(image, 1, 1.5, 0).astype(int)
    assert out.min() > 0 and out.max() < 255
    np.testing.assert_allclose(np.diff(out, axis=2), np.diff(image.astype(int), axis=2), atol=1)


def test_gray_and_equal_rgb_agree():
    gray = _image((30, 40))
    out = unsharp_mask(np.repeat(gray[..., None], 3, axis=2), 1.3, 2, 0)
    assert np.abs(out - unsharp_mask(gray, 1.3, 2, 0)[..., None].astype(int)).max() <= 1


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1, 3), (2, 2), (83, 20, 3)])
@pytest.mark.parametrize("params", [(0, 0.5, 0), (5, 10, 0), (5, 0.5, 50)])
def test_shapes_and_extremes(shape, params):
    image = _image(shape)
    before = image.copy()
    out = unsharp_mask(image, *params)
    assert out.shape == shape and out.dtype == np.uint8
    np.testing.assert_array_equal(image, before)


def test_rejects_bad_input():
    good = _image((8, 8))
    with pytest.raises(TypeError):
        unsharp_mask(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            unsharp_mask(bad)
    for params in ({"amount": -1}, {"amount": float("nan")}, {"radius": 0}, {"radius": float("inf")},
                   {"threshold": -1}, {"threshold": float("nan")}):
        with pytest.raises(ValueError):
            unsharp_mask(good, **params)
