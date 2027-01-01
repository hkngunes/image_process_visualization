"""Steps in between of the unsharp mask, and a comparison with sharpening each colour alone."""

import numpy as np

from unsharp_mask import unsharp_mask
from unsharp_mask.unsharp_mask import _blur, _gaussian_kernel, _luma
from webgui.lessons import demo

RADIUS = 2
ROAD = np.s_[130:220, 205:295]  # lane marks, the road and grass


def blurred():
    return np.round(_blur(_luma(demo("demo_9")), _gaussian_kernel(RADIUS))).astype(np.uint8)


def difference():
    """Input minus blur, doubled, around mid gray."""
    gray = _luma(demo("demo_9"))
    detail = gray - _blur(gray, _gaussian_kernel(RADIUS))
    return np.clip(np.round(128 + 2 * detail), 0, 255).astype(np.uint8)


def road():
    return demo("demo_13")[ROAD]


def road_together():
    """Our code: one change for red, green and blue."""
    return unsharp_mask(demo("demo_13"), 2, 2, 2)[ROAD]


def road_apart():
    """Red, green and blue sharpened one by one."""
    image = demo("demo_13")
    return np.dstack([unsharp_mask(image[..., c], 2, 2, 2) for c in range(3)])[ROAD]


def _shape(threshold=None):
    """The red disc of the chessboard image, whose flat areas hold weak noise."""
    image = demo("demo_15")
    return (image if threshold is None else unsharp_mask(image, 2, 2, threshold))[115:215, 340:460]


def shape():
    return _shape()


def shape_0():
    return _shape(0)


def shape_12():
    return _shape(12)
