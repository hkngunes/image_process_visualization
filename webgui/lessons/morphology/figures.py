"""Pictures for the lessons about morphology."""

import numpy as np

from morphology import morphology
from webgui.lessons import demo


def _corner(shape):
    """The triangle of Specks, opened with an element of 15 pixels."""
    return morphology(demo("demo_16"), "open", shape, 15)[20:170, 330:470]


def corner_square():
    return _corner("square")


def corner_disc():
    return _corner("disc")


def corner_cross():
    return _corner("cross")


def _salt(operation=None):
    """The head and the camera of Salt pepper."""
    image = demo("demo_12")
    return (image if operation is None else morphology(image, operation, "disc", 3))[40:240, 160:360]


def salt():
    return _salt()


def salt_open():
    return _salt("open")


def salt_close():
    return _salt("close")


def _patches(operation=None):
    """Red beside green, 24 x 24 pixels."""
    image = np.zeros((24, 24, 3), np.uint8)
    image[:, :12, 0] = 255
    image[:, 12:, 1] = 255
    return image if operation is None else morphology(image, operation, "square", 5)


def patches():
    return _patches()


def patches_dilated():
    return _patches("dilate")


def patches_eroded():
    return _patches("erode")


def green():
    """Green channel of Retina at half size."""
    return demo("demo_6")[::2, ::2, 1]


def black_hat():
    """Closing minus input, four times as bright."""
    image = green()
    return np.minimum(4 * (morphology(image, "close", "disc", 11).astype(int) - image), 255).astype(np.uint8)
