"""Pictures for the lessons about histogram equalization."""

import numpy as np

from histogram_equalization import equalize_histogram
from histogram_equalization.histogram_equalization import _luma
from webgui.lessons import demo


def rocket_scaled():
    """The rocket with its new brightness reached by multiplying R, G and B instead of shifting them."""
    image = demo("demo_3")
    old = _luma(image)
    factor = equalize_histogram(old) / np.maximum(old, 1)
    return np.clip(np.round(image * factor[..., None]), 0, 255).astype(np.uint8)
