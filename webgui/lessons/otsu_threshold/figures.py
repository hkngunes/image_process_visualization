"""Pictures for the lessons about the Otsu threshold."""

import numpy as np

from webgui.lessons import demo


def _cut(threshold):
    return np.where(demo("demo_14") > threshold, 255, 0).astype(np.uint8)


def cut_low():
    return _cut(95)


def cut_high():
    return _cut(165)


def flattened():
    """Otsu on the text after its surroundings (a 41 x 41 mean) are taken away."""
    from otsu_threshold import otsu_threshold
    image, size = demo("demo_9").astype(float), 41
    padded = np.pad(image, size // 2, mode="edge")
    sums = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    mean = (sums[size:, size:] - sums[:-size, size:] - sums[size:, :-size] + sums[:-size, :-size]) / size**2
    return otsu_threshold(np.clip(np.round(image - mean + 128), 0, 255).astype(np.uint8))
