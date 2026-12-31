import numpy as np
import pytest

from hough_lines import hough_lines
from hough_lines.hough_lines import LINE_COLOUR, _collect_votes, _find_edges


def _drawn(out):
    return np.all(out == LINE_COLOUR, axis=-1)


def _half_plane(angle, distance, shape=(160, 200)):
    """White on one side of a known line, black on the other."""
    y, x = np.indices(shape)
    a = np.deg2rad(angle)
    side = (x - shape[1] // 2) * np.cos(a) + (y - shape[0] // 2) * np.sin(a) - distance
    return np.where(side > 0, 230, 20).astype(np.uint8), np.abs(side)


def test_votes_match_a_naive_loop():
    shape = (13, 18)
    edges = np.random.default_rng(0).random(shape) < 0.3
    y, x = np.nonzero(edges)
    y, x = y - 6, x - 9
    angles = np.deg2rad(np.arange(0, 180, 7))
    votes = _collect_votes(x, y, angles, shape)

    expected = np.zeros_like(votes)
    for px, py in zip(x, y):
        for col, a in enumerate(angles):
            expected[round(px * np.cos(a) + py * np.sin(a)) + len(votes) // 2, col] += 1
    np.testing.assert_array_equal(votes, expected)
    assert (votes.sum(axis=0) == edges.sum()).all()  # one vote per point and angle


@pytest.mark.parametrize("angle, distance", [(0, 30.5), (90, -20.5), (45, 10.3), (120, -35), (179, 5)])
def test_finds_a_known_line(angle, distance):
    image, away = _half_plane(angle, distance)
    drawn = _drawn(hough_lines(image, max_lines=1))
    # The best cell can be off by a pixel, as distances are rounded.
    assert away[drawn].max() < 3.5 and away[drawn].mean() < 1.5
    assert drawn.sum() >= (away <= 0.5).sum()  # it runs from end to end


def test_the_same_line_is_found_once():
    image, _ = _half_plane(120, -35)
    np.testing.assert_array_equal(hough_lines(image, max_lines=50), hough_lines(image, max_lines=1))


def test_gaps_do_not_matter():
    image = np.zeros((150, 150), np.uint8)
    image[:, 70:] = 200
    image[40:70] = 0
    drawn = _drawn(hough_lines(image, 60, max_lines=1))
    assert drawn[:, 69:71].any(axis=1).all()


def test_rectangle_gives_four_lines_and_a_disc_none():
    image = np.zeros((200, 240), np.uint8)
    image[40:160, 50:190] = 255
    drawn = _drawn(hough_lines(image))
    rows, cols = np.nonzero(drawn.all(axis=1))[0], np.nonzero(drawn.all(axis=0))[0]
    for found, sides in ((rows, (40, 160)), (cols, (50, 190))):
        assert all(np.abs(found - s).min() <= 1 for s in sides)
        assert all(min(abs(f - s) for s in sides) <= 2 for f in found)

    y, x = np.indices((200, 200))
    disc = np.where(np.hypot(y - 100, x - 100) < 60, 255, 0).astype(np.uint8)
    assert not _drawn(hough_lines(disc)).any()


def test_parameters_limit_the_lines():
    image = np.zeros((200, 240), np.uint8)
    image[40:160, 50:190] = 255
    amounts = [_drawn(hough_lines(image, max_lines=n)).sum() for n in (1, 2, 4)]
    assert 0 < amounts[0] < amounts[1] < amounts[2]
    np.testing.assert_array_equal(hough_lines(image, 1000), np.stack([image] * 3, axis=-1))
    # Only the two sides of 140 pixels are long enough for 130 votes.
    drawn = _drawn(hough_lines(image, 130))
    assert drawn.all(axis=1).any() and not drawn.all(axis=0).any()


def test_edges_are_one_pixel_wide():
    image, _ = _half_plane(0, 10)
    assert (_find_edges(image.astype(float)).sum(axis=1) == 1).all()


def test_colour_equals_gray_and_input_is_kept():
    image, _ = _half_plane(60, 12)
    rgb = np.stack([image] * 3, axis=-1)
    before = rgb.copy()
    np.testing.assert_array_equal(hough_lines(rgb), hough_lines(image))
    np.testing.assert_array_equal(rgb, before)


@pytest.mark.parametrize("shape", [(1, 1), (1, 30), (30, 1, 3), (2, 3)])
@pytest.mark.parametrize("value", [0, 255])
def test_flat_and_tiny_images_have_no_lines(shape, value):
    out = hough_lines(np.full(shape, value, np.uint8), 1, 0.5, 50)
    assert out.shape == shape[:2] + (3,) and out.dtype == np.uint8
    assert (out == value).all()


def test_rejects_bad_input():
    good = np.zeros((9, 9), np.uint8)
    with pytest.raises(TypeError):
        hough_lines(good.astype(float))
    for bad in (good[None, None], np.zeros((0, 5), np.uint8), np.zeros((5, 5, 4), np.uint8)):
        with pytest.raises(ValueError):
            hough_lines(bad)
    for params in ({"vote_threshold": 0}, {"angle_step": 0}, {"angle_step": 91}, {"max_lines": 0}):
        with pytest.raises(ValueError):
            hough_lines(good, **params)
