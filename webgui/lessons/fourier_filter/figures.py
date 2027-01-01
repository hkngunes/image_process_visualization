"""In-between results of the Fourier filter for its lessons."""

from functools import lru_cache

import numpy as np

from fourier_filter.fourier_filter import (BACK, FORWARD, MARGIN, _build_mask, _power_of_two,
                                           _swap_halves, _transform_image)
from webgui.algorithms.fourier_filter import _strength
from webgui.lessons import demo


def _pad(channel):
    """The channel with its mirrored padding, and where the channel is in it."""
    sides, place = [], []
    for length in channel.shape:
        full = _power_of_two(length + 2 * MARGIN)
        before = (full - length) // 2
        sides.append((before, full - length - before))
        place.append(slice(before, before + length))
    return np.pad(channel, sides, mode="symmetric"), tuple(place)


def _spectrum(pixels):
    return _swap_halves(_transform_image(pixels, FORWARD))


def _pixels(centred):
    return _transform_image(_swap_halves(centred), BACK).real / centred.size


def _round(values):
    return np.clip(np.round(values), 0, 255).astype(np.uint8)


@lru_cache(maxsize=None)
def _striped():
    """Padded red, green and blue of the striped cat as spectra."""
    image = demo("demo_18")
    return [_spectrum(_pad(image[..., c])[0]) for c in range(3)]


def _bright(centred):
    """The spectrum in gray levels as in the app, a little brighter."""
    return _round(255 * (_strength(centred) / 255) ** 0.75)


def spectrum():
    """Spectrum of the striped cat, green channel."""
    return _bright(_striped()[1])


def spectrum_low():
    """The same after the default low pass."""
    centred = _striped()[1]
    return _bright(centred * _build_mask(*centred.shape, "low", 30, 10))


def _notch_mask(shape, radius=7, fade=5):
    """Keep everything except a disc around each of the four spots of the stripes."""
    height, width = shape
    y = 200 * (np.arange(height) - height // 2)[:, None] / height
    x = 200 * (np.arange(width) - width // 2)[None] / width
    # The stripes have 0.20 waves per pixel sideways and 0.13 downwards. 200 makes percent of it.
    distance = np.hypot(np.abs(x) - 40, np.abs(y) - 26)
    return (0.5 - 0.5 * np.cos(np.pi * np.clip((distance - radius) / fade, 0, 1))).astype(np.float32)


def notch():
    """The striped cat without the waves around the four spots."""
    image = demo("demo_18")
    place = _pad(image[..., 0])[1]
    mask = _notch_mask(_striped()[0].shape)
    return np.stack([_round(_pixels(c * mask)[place]) for c in _striped()], axis=2)


def notch_spectrum():
    """The spectrum with the four holes, green channel."""
    centred = _striped()[1]
    return _bright(centred * _notch_mask(centred.shape))


def _camera(padded):
    image = demo("demo_8")
    pixels, place = _pad(image) if padded else (image, (slice(None), slice(None)))
    mask = _build_mask(*pixels.shape, "low", 2, 2)
    return _round(_pixels(_spectrum(pixels) * mask)[place])


def wrapped():
    """A strong low pass without padding: top and bottom mix."""
    return _camera(False)


def mirrored():
    """The same low pass with the mirrored padding."""
    return _camera(True)
