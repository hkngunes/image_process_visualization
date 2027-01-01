"""Real in-between results for the lessons about watershed."""

import numpy as np

from watershed.watershed import (DRY, TOP, _blur, _edge_height, _find_borders, _flood, _luma,
                                 _number_markers, _paint, watershed)
from webgui.lessons import demo


def _gray_picture(height):
    return np.repeat(np.round(height * (255 / TOP)).astype(np.uint8)[..., None], 3, axis=2)


def _coins(level):
    """The coins with the water at ``level``: regions in colour, dry land in gray."""
    image = demo("demo_7")
    height = _edge_height(_blur(_luma(image), 3.0))
    markers = _number_markers(height <= 20)
    # Ground above the level becomes too high for the water to reach.
    labels = _flood(np.where(height <= level, height, TOP + 1), markers, 20) if level > 20 else markers
    wet = labels != DRY
    border = _find_borders(labels)
    border[:, :-1] &= wet[:, :-1] & wet[:, 1:]
    border[:-1] &= wet[:-1] & wet[1:]
    return np.where(wet[..., None], _paint(image, labels, border & wet), _gray_picture(height))


def coins_landscape():
    return _gray_picture(_edge_height(_blur(_luma(demo("demo_7")), 3.0)))


def coins_markers():
    return _coins(20)


def coins_water_40():
    return _coins(40)


def coins_water_70():
    return _coins(70)


def camera_patched():
    """The demo photo Camera with a patch, half black and half white, in the corner."""
    image = demo("demo_8").copy()
    image[4:34, 4:19], image[4:34, 19:34] = 0, 255
    return watershed(image)


def _discs():
    """Two overlapping discs, True inside."""
    y, x = np.mgrid[:160, :240]
    return ((x - 85) ** 2 + (y - 80) ** 2 <= 58 ** 2) | ((x - 163) ** 2 + (y - 80) ** 2 <= 46 ** 2)


def _depth():
    """Distance of every pixel inside the discs to the nearest pixel outside."""
    inside = _discs()
    padded = np.pad(inside, 1)
    near = ~inside & (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
    shore = np.argwhere(near)
    depth = np.zeros(inside.shape)
    for y, x in np.argwhere(inside):
        depth[y, x] = np.sqrt(((shore - (y, x)) ** 2).sum(axis=1).min())
    return depth


def discs():
    return _discs().astype(np.uint8) * 200 + 30


def discs_plain():
    return watershed(discs())


def _bowls():
    depth = _depth()
    return TOP - np.round(depth * TOP / depth.max()).astype(np.int32)


def discs_bowls():
    return _gray_picture(_bowls())


def discs_split():
    height = _bowls()
    markers = _number_markers(height <= 35)
    markers[~_discs()] = markers.max() + 1  # everything outside is one more marker
    labels = _flood(height, markers, 35)
    return _paint(discs(), labels, _find_borders(labels))
