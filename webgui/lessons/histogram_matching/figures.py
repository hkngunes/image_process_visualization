"""Pictures of the lessons about histogram matching."""

import numpy as np

from histogram_matching import match_histogram
from webgui.lessons import demo


def _bars(image: np.ndarray) -> np.ndarray:
    """A histogram, two columns per level. The full height is 2% of the pixels."""
    share = np.bincount(image.ravel(), minlength=256) / image.size
    tall = np.round(share / 0.02 * 220).astype(int)
    rows = np.arange(220)[::-1, None]
    return np.repeat(np.where(rows < tall, 215, 32).astype(np.uint8), 2, axis=1)


def histogram_input() -> np.ndarray:
    return _bars(demo("demo_8"))


def histogram_target() -> np.ndarray:
    return _bars(demo("demo_7"))


def histogram_output() -> np.ndarray:
    return _bars(match_histogram(demo("demo_8"), demo("demo_7")))


def _saucer(image: np.ndarray) -> np.ndarray:
    return image[200:380, 150:450]


def saucer_input() -> np.ndarray:
    return _saucer(demo("demo_5"))


def saucer_channels() -> np.ndarray:
    return _saucer(match_histogram(demo("demo_5"), demo("demo_4")))


def saucer_brightness() -> np.ndarray:
    return _saucer(match_histogram(demo("demo_5"), demo("demo_4"), "luma"))
