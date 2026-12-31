import numpy as np
import pytest

from morphology import morphology
from morphology.morphology import OPERATIONS, SHAPES, _build_element, _list_offsets


def _image(shape=(23, 31), seed=0):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _naive(image, element, pick):
    """Pixel by pixel, looking only at covered pixels inside the image."""
    height, width = image.shape
    radius = element.shape[0] // 2
    out = np.zeros_like(image)
    for y in range(height):
        for x in range(width):
            covered = []
            for i in range(element.shape[0]):
                for j in range(element.shape[1]):
                    yy, xx = y + i - radius, x + j - radius
                    if element[i, j] and 0 <= yy < height and 0 <= xx < width:
                        covered.append(int(image[yy, xx]))
            out[y, x] = pick(covered)
    return out


def test_elements():
    assert _build_element("square", 3).tolist() == [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    assert _build_element("cross", 3).tolist() == [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    assert _build_element("disc", 5).tolist() == [
        [0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0]]
    for shape in SHAPES:
        assert _build_element(shape, 1).tolist() == [[1]]


@pytest.mark.parametrize("shape", SHAPES)
def test_offsets_cover_the_element_from_the_centre_outwards(shape):
    element = _build_element(shape, 7)
    offsets = _list_offsets(element)
    drawn = np.zeros_like(element)
    drawn[offsets[:, 0] + 3, offsets[:, 1] + 3] = True
    np.testing.assert_array_equal(drawn, element)
    assert len(offsets) == element.sum()
    assert offsets[0].tolist() == [0, 0]
    assert (np.diff((offsets ** 2).sum(axis=1)) >= 0).all()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("size", [1, 3, 7])
def test_matches_a_naive_loop(shape, size):
    image, element = _image(), _build_element(shape, size)
    eroded, dilated = _naive(image, element, min), _naive(image, element, max)
    expected = {
        "erode": eroded,
        "dilate": dilated,
        "open": _naive(eroded, element, max),
        "close": _naive(dilated, element, min),
        "gradient": dilated - eroded,
    }
    for operation in OPERATIONS:
        np.testing.assert_array_equal(morphology(image, operation, shape, size), expected[operation])


def test_known_shape():
    image = np.zeros((11, 11), np.uint8)
    image[3:8, 3:8] = 255  # a 5 x 5 square
    image[1, 9] = 255      # and a speck
    eroded = morphology(image, "erode", "square", 3)
    assert eroded[4:7, 4:7].min() == 255 and np.count_nonzero(eroded) == 9
    opened = morphology(image, "open", "square", 3)
    assert opened[3:8, 3:8].min() == 255 and np.count_nonzero(opened) == 25
    hole = image.copy()
    hole[5, 5] = 0
    np.testing.assert_array_equal(morphology(hole, "close", "square", 3)[3:8, 3:8], 255)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("picture_shape", [(23, 31), (12, 17, 3)])
def test_duality(shape, picture_shape):
    image = _image(picture_shape)
    for one, other in (("erode", "dilate"), ("open", "close")):
        np.testing.assert_array_equal(morphology(255 - image, one, shape, 5),
                                      255 - morphology(image, other, shape, 5))
    np.testing.assert_array_equal(morphology(255 - image, "gradient", shape, 5),
                                  morphology(image, "gradient", shape, 5))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("operation", ["open", "close"])
def test_open_and_close_twice_is_the_same_as_once(shape, operation):
    once = morphology(_image(), operation, shape, 5)
    np.testing.assert_array_equal(morphology(once, operation, shape, 5), once)


@pytest.mark.parametrize("shape", SHAPES)
def test_order_of_brightness(shape):
    image = _image()
    results = [morphology(image, op, shape, 5) for op in ("erode", "open")]
    results += [image] + [morphology(image, op, shape, 5) for op in ("close", "dilate")]
    for darker, brighter in zip(results, results[1:]):
        assert (darker <= brighter).all()


@pytest.mark.parametrize("operation", OPERATIONS)
def test_binary_stays_binary(operation):
    binary = np.where(_image() > 128, 255, 0).astype(np.uint8)
    assert set(np.unique(morphology(binary, operation, "disc", 3))) <= {0, 255}


@pytest.mark.parametrize("value", [0, 90, 255])
@pytest.mark.parametrize("operation", OPERATIONS)
def test_flat_image_has_no_border_effect(value, operation):
    flat = np.full((9, 14), value, np.uint8)
    expected = 0 if operation == "gradient" else value
    np.testing.assert_array_equal(morphology(flat, operation, "square", 7), expected)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_colour_channels_are_separate(operation):
    image = _image((20, 25, 3))
    before = image.copy()
    out = morphology(image, operation)
    np.testing.assert_array_equal(image, before)
    for c in range(3):
        np.testing.assert_array_equal(out[..., c], morphology(image[..., c], operation))


@pytest.mark.parametrize("image_shape", [(1, 1), (1, 9), (9, 1, 3), (7, 5)])
@pytest.mark.parametrize("operation", OPERATIONS)
def test_element_larger_than_the_image(image_shape, operation):
    image = _image(image_shape)
    out = morphology(image, operation, "square", 25)
    assert out.shape == image_shape and out.dtype == np.uint8
    if operation == "erode":
        np.testing.assert_array_equal(out, np.broadcast_to(image.min(axis=(0, 1)), image_shape))


def test_size_one_returns_a_new_array():
    image = _image()
    out = morphology(image, "open", "disc", 1)
    np.testing.assert_array_equal(out, image)
    assert not np.shares_memory(out, image)


def test_rejects_bad_input():
    good = _image()
    with pytest.raises(TypeError):
        morphology(good.astype(float))
    for bad in (good[None, None], good[:0], _image((5, 5, 4))):
        with pytest.raises(ValueError):
            morphology(bad)
    for params in ({"operation": "blur"}, {"shape": "star"}, {"size": 4}, {"size": 0}, {"size": -3}):
        with pytest.raises(ValueError):
            morphology(good, **params)
