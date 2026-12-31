import sys

import numpy as np
import pytest

from kmeans_segmentation import kmeans_segmentation

# As an attribute of the package this name is the function, so get the module here.
module = sys.modules["kmeans_segmentation.kmeans_segmentation"]


def _image(shape, seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _naive_start(pixels, k):
    average = pixels.mean(axis=0)
    centres = [min(pixels, key=lambda p: np.sum((p - average) ** 2))]
    while len(centres) < k:
        gaps = [min(np.sum((p - c) ** 2) for c in centres) for p in pixels]
        if max(gaps) == 0:
            break
        centres.append(pixels[int(np.argmax(gaps))])
    return np.array(centres)


def _naive_assign(pixels, centres, labels):
    """One pixel at a time. On a tie a pixel keeps the centre it has."""
    labels = labels.copy()
    for i, pixel in enumerate(pixels):
        gaps = [np.sum((pixel - c) ** 2) for c in centres]
        if min(gaps) < gaps[labels[i]]:
            labels[i] = int(np.argmin(gaps))
    return labels


def _naive_kmeans(image, k, rounds):
    pixels = image.reshape(-1, 1 if image.ndim == 2 else 3).astype(float)
    centres = _naive_start(pixels, k)
    labels = np.zeros(len(pixels), int)
    for _ in range(rounds):
        labels = _naive_assign(pixels, centres, labels)
        for c in range(len(centres)):
            if np.any(labels == c):
                centres[c] = pixels[labels == c].mean(axis=0)
    labels = _naive_assign(pixels, centres, labels)
    return np.round(centres).astype(np.uint8)[labels].reshape(image.shape)


@pytest.mark.parametrize("shape", [(13, 17), (12, 15, 3)])
@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("rounds", [1, 4, 30])
def test_matches_a_naive_loop(shape, k, rounds):
    # A tie or a mean ending in .5 can round differently in 32 bits: allow one level.
    image = _image(shape, seed=k)
    difference = kmeans_segmentation(image, k, rounds).astype(int) - _naive_kmeans(image, k, rounds)
    assert np.abs(difference).max() <= 1


@pytest.mark.parametrize("seed", range(5))
def test_total_error_never_rises(seed):
    pixels = _image((30, 30, 3), seed).astype(np.float32)
    centres = module._choose_start(pixels, 8)
    labels = np.zeros((30, 30), np.int32)
    errors = []
    for _ in range(25):
        errors.append(module._assign(pixels, centres, labels))
        module._update(pixels, centres, labels)
        errors.append(float(np.sum((pixels.astype(float) - centres[labels]) ** 2)))
    assert np.all(np.diff(errors) <= 1e-5 * errors[0])
    assert errors[-1] < 0.95 * errors[0]


def test_finds_separate_colour_groups():
    colours = np.array([[200, 40, 40], [40, 180, 60], [50, 60, 210]])
    rng = np.random.default_rng(0)
    group = rng.integers(0, 3, (40, 50))
    image = (colours[group] + rng.integers(-15, 16, (40, 50, 3))).astype(np.uint8)
    out = kmeans_segmentation(image, 3)
    for g in range(3):
        found = np.unique(out[group == g], axis=0)
        assert len(found) == 1
        np.testing.assert_allclose(found[0], image[group == g].mean(axis=0), atol=0.51)


def test_start_is_the_farthest_pixel():
    pixels = np.array([[0, 100], [110, 250]], np.float32)[..., None]
    np.testing.assert_array_equal(module._choose_start(pixels, 3).ravel(), [110, 250, 0])


def test_centre_without_pixels_stays():
    pixels = np.array([[[0], [10]]], np.float32)
    centres = np.array([[4], [200]], np.float32)
    module._update(pixels, centres, np.zeros((1, 2), np.int32))
    np.testing.assert_array_equal(centres.ravel(), [5, 200])


@pytest.mark.parametrize("k", [3, 4, 16])
def test_few_colours_are_kept(k):
    image = np.array([[0, 90, 255], [255, 90, 0]], np.uint8).repeat(5, axis=0)
    np.testing.assert_array_equal(kmeans_segmentation(image, k), image)


@pytest.mark.parametrize("k", [2, 5])
def test_never_more_than_k_colours(k):
    out = kmeans_segmentation(_image((30, 40, 3)), k)
    assert len(np.unique(out.reshape(-1, 3), axis=0)) <= k


def test_large_image_uses_nearest_centre_everywhere():
    """Beyond MAX_SAMPLES the centres come from a grid, the labels from every pixel."""
    image = _image((500, 701, 3))
    out = kmeans_segmentation(image, 4, 3)
    palette = np.unique(out.reshape(-1, 3), axis=0).astype(int)
    pixels = image.reshape(-1, 3).astype(int)
    gaps = ((pixels[:, None] - palette) ** 2).sum(axis=2)
    own = ((pixels - out.reshape(-1, 3)) ** 2).sum(axis=1)
    # The palette is rounded, so pixels between two centres may be off by a little.
    assert np.all(np.sqrt(own) - np.sqrt(gaps.min(axis=1)) < 2)


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1, 3), (2, 2, 3)])
@pytest.mark.parametrize("k, rounds", [(1, 1), (16, 50)])
def test_shapes_and_extremes(shape, k, rounds):
    image = _image(shape)
    before = image.copy()
    out = kmeans_segmentation(image, k, rounds)
    assert out.shape == shape and out.dtype == np.uint8
    np.testing.assert_array_equal(image, before)


def test_rejects_bad_input():
    good = _image((8, 8))
    with pytest.raises(TypeError):
        kmeans_segmentation(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            kmeans_segmentation(bad)
    for params in ({"k": 0}, {"max_rounds": 0}):
        with pytest.raises(ValueError):
            kmeans_segmentation(good, **params)
