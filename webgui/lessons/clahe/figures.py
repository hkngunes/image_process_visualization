"""Pictures of the steps inside CLAHE for its lessons."""

import numpy as np

from clahe import clahe
from clahe.clahe import _tile_lut
from webgui.lessons import demo

TILE = 64  # the camera photo is 512 x 512, so 8 x 8 tiles have 64 x 64 pixels


def blocky() -> np.ndarray:
    """Every tile of the camera photo through its own table, before the tables are blended."""
    image = demo("demo_8")
    out = np.empty_like(image)
    for y in range(0, image.shape[0], TILE):
        for x in range(0, image.shape[1], TILE):
            tile = image[y:y + TILE, x:x + TILE]
            out[y:y + TILE, x:x + TILE] = _tile_lut(tile, 256, 4.0)[tile]
    return out


def channels() -> np.ndarray:
    """CLAHE on red, green and blue separately, which changes the colours."""
    image = demo("demo_3")
    return np.stack([clahe(image[..., c], 4.0) for c in range(3)], axis=-1)
