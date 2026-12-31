import numpy as np
import pytest

from median_filter import median_filter


def _image(shape=(17, 23), seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _naive(image, size):
    """Pixel by pixel. Positions outside the image use the nearest border pixel."""
    height, width = image.shape
    radius = size // 2
    out = np.zeros_like(image)
    for y in range(height):
        for x in range(width):
            values = []
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    yy = min(max(y + dy, 0), height - 1)
                    xx = min(max(x + dx, 0), width - 1)
                    values.append(int(image[yy, xx]))
            out[y, x] = sorted(values)[len(values) // 2]
    return out


@pytest.mark.parametrize("size", [1, 3, 5, 11])
@pytest.mark.parametrize("shape", [(17, 23), (4, 6), (1, 9), (9, 1), (1, 1)])
def test_matches_a_naive_loop(size, shape):
    image = _image(shape)
    np.testing.assert_array_equal(median_filter(image, size), _naive(image, size))


@pytest.mark.parametrize("size", [3, 7])
def test_matches_numpy_median(size):
    image = _image((40, 30))
    padded = np.pad(image, size // 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    np.testing.assert_array_equal(median_filter(image, size), np.median(windows, axis=(2, 3)))


def test_known_window():
    image = np.array([[7, 1, 9], [3, 200, 4], [8, 2, 6]], np.uint8)
    # Sorted: 1 2 3 4 6 7 8 9 200
    assert median_filter(image, 3)[1, 1] == 6


@pytest.mark.parametrize("shape", [(17, 23), (17, 23, 3)])
def test_size_one_changes_nothing(shape):
    image = _image(shape)
    out = median_filter(image, 1)
    np.testing.assert_array_equal(out, image)
    assert not np.shares_memory(out, image)


def test_specks_disappear_and_the_edge_stays():
    clean = np.full((30, 40), 40, np.uint8)
    clean[:, 20:] = 210
    noisy = clean.copy()
    noisy[2::5, 1::5] = 255
    noisy[4::5, 3::5] = 0
    np.testing.assert_array_equal(median_filter(noisy, 3), clean)


def test_only_values_from_the_image():
    image = _image() // 50 * 50
    assert set(np.unique(median_filter(image, 5))) <= set(np.unique(image))


def test_inverse():
    image = _image()
    np.testing.assert_array_equal(median_filter(255 - image, 5), 255 - median_filter(image, 5))


def test_colour_channels_are_separate():
    image = _image((20, 25, 3))
    before = image.copy()
    out = median_filter(image, 5)
    np.testing.assert_array_equal(image, before)
    assert out.shape == image.shape and out.dtype == np.uint8
    for c in range(3):
        np.testing.assert_array_equal(out[..., c], median_filter(image[..., c], 5))


def test_rejects_bad_input():
    good = _image()
    with pytest.raises(TypeError):
        median_filter(good.astype(float))
    for bad in (good[None, None], good[:0], _image((5, 5, 4))):
        with pytest.raises(ValueError):
            median_filter(bad)
    for size in (0, 4, -3):
        with pytest.raises(ValueError):
            median_filter(good, size)
