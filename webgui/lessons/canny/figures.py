"""Pictures for the lessons about Canny edges, made with the steps of canny.py."""

from functools import lru_cache

import numpy as np

from canny import canny
from canny.canny import _blur, _gaussian_kernel, _gradient, _luma, _thin, _threshold, _track
from webgui.lessons import demo

WHITE, GREEN, ORANGE = (255, 255, 255), (60, 230, 90), (255, 140, 0)  # as in the Tracker


@lru_cache(maxsize=None)
def _steps() -> dict[str, np.ndarray]:
    """Every step for the head and the camera in demo_8, at the default settings."""
    gray = _luma(demo("demo_8"))
    blurred = _blur(gray, _gaussian_kernel(1.4))
    grad_x, grad_y, strength = _gradient(blurred)
    thin = _thin(strength, grad_x, grad_y)
    strong, weak = _threshold(thin, 8, 40)
    steps = {"blurred": blurred, "strength": strength, "thin": thin,
             "strong": strong, "weak": weak, "edges": _track(strong, weak)}
    return {name: step[60:260, 170:370] for name, step in steps.items()}


def _gray(values: np.ndarray) -> np.ndarray:
    return np.clip(np.round(values), 0, 255).astype(np.uint8)


def step_blurred():
    return _gray(_steps()["blurred"])


def step_strength():
    return _gray(_steps()["strength"] * 3)


def step_thin():
    return _gray(_steps()["thin"] * 3)


def step_sorted():
    steps = _steps()
    picture = np.zeros((*steps["strong"].shape, 3), np.uint8)
    picture[steps["strong"]], picture[steps["weak"]] = WHITE, ORANGE
    return picture


def step_edges():
    steps = _steps()
    picture = np.zeros((*steps["strong"].shape, 3), np.uint8)
    picture[steps["edges"]], picture[steps["strong"]] = GREEN, WHITE
    return picture


def same_brightness():
    """A red disc on green. Both have almost the same brightness, 76.2 and 76.3."""
    y, x = np.mgrid[:160, :220]
    picture = np.empty((160, 220, 3), np.uint8)
    picture[:] = (0, 130, 0)
    picture[(y - 80) ** 2 + (x - 110) ** 2 < 50 ** 2] = (255, 0, 0)
    return picture


def same_brightness_edges():
    return canny(same_brightness())


def _faded():
    """demo_7 with a quarter of its contrast."""
    return _gray(demo("demo_7") * 0.25 + 90)


def faded():
    return _faded()


def faded_edges():
    return canny(_faded())


def faded_edges_adapted():
    return canny(_faded(), 1.4, 2, 10)


def junction():
    """Three areas that meet in one point."""
    picture = np.full((40, 40), 40, np.uint8)
    picture[:, 20:] = 230
    picture[20:, 20:] = 130
    return picture


def junction_edges():
    return canny(junction())


def _rocket(low: float, high: float):
    """The rocket and the tower left of it, in demo_3."""
    return canny(demo("demo_3"), 1.4, low, high)[120:420, 10:350]


def rocket_high():
    return _rocket(40, 40)


def rocket_default():
    return _rocket(8, 40)


def rocket_low():
    return _rocket(8, 8)
