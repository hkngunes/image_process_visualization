import numpy as np
import pytest

from clahe import clahe, clahe_gray
from clahe.clahe import _clip_histogram


def _low_contrast_image(h=120, w=160, seed=0):
    rng = np.random.default_rng(seed)
    base = np.linspace(100, 140, w)[None, :].repeat(h, axis=0)
    return np.clip(base + rng.normal(0, 3, (h, w)), 0, 255).astype(np.uint8)


def test_shape_and_dtype_preserved():
    img = _low_contrast_image()
    out = clahe_gray(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_increases_contrast():
    img = _low_contrast_image()
    out = clahe_gray(img, clip_limit=4.0)
    assert out.std() > img.std()


def test_higher_clip_limit_gives_more_contrast():
    img = _low_contrast_image()
    assert clahe_gray(img, clip_limit=4.0).std() > clahe_gray(img, clip_limit=1.5).std()


def test_constant_image_stays_constant():
    img = np.full((64, 64), 77, dtype=np.uint8)
    out = clahe_gray(img)
    assert np.unique(out).size == 1


def test_non_divisible_size():
    img = _low_contrast_image(h=101, w=67)
    out = clahe_gray(img, tile_grid_size=(8, 8))
    assert out.shape == img.shape


def test_rgb_input():
    gray = _low_contrast_image()
    rgb = np.stack([gray, gray, gray], axis=-1)
    out = clahe(rgb)
    assert out.shape == rgb.shape
    # A gray RGB image should stay (nearly) gray.
    assert np.abs(out[..., 0].astype(int) - out[..., 1]).max() <= 1


def test_rejects_bad_input():
    with pytest.raises(TypeError):
        clahe_gray(np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(ValueError):
        clahe(np.zeros((10, 10, 4), dtype=np.uint8))


@pytest.mark.parametrize("excess", [0, 1, 7, 128, 129, 200, 255, 256, 1000])
def test_excess_is_spread_evenly(excess):
    hist = np.zeros(256, int)
    hist[40] = 3 + excess
    spread = _clip_histogram(hist, 3)
    assert spread.sum() == hist.sum()
    spread[40] -= 3
    even = np.arange(1, 257) * excess / 256
    assert np.abs(np.cumsum(spread) - even).max() <= 0.5


def test_small_tiles_keep_the_brightness():
    img = np.random.default_rng(0).integers(40, 200, (100, 150), dtype=np.uint8)
    assert abs(clahe_gray(img, clip_limit=1.0).mean() - img.mean()) < 10
