import numpy as np
import pytest

from clahe import clahe, clahe_gray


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
