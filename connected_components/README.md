# Connected Components

Finds the separate bright regions of an image and gives each its own colour.
Pixels at least as bright as a threshold are foreground. Foreground pixels that
touch belong to the same region. The background, and regions that are too
small, become black.

It uses the classic two passes: label the image row by row while noting which
labels touch, merge those labels, then replace each label by its final one.
The numbered steps are at the top of `connected_components.py`.

## Python

```python
from connected_components import label_components

coloured = label_components(image, connectivity=8, threshold=128, min_area=50)
```

- `image`: `uint8` grayscale or RGB array. For RGB, the brightness counts.
- `connectivity`: 4 joins pixels that share a side, 8 also those that share
  only a corner.
- `threshold`: pixels at least this bright belong to a region.
- `min_area`: regions with fewer pixels than this are dropped.

The result is a `uint8` RGB array. For dark objects on a bright background,
pass `255 - image`.

## Command line

```bash
.venv/bin/python connected_components/connected_components.py in.png out.png --threshold 128 --min-area 50
```

## Tests

```bash
.venv/bin/pytest -q connected_components
.venv/bin/pytest -q webgui/test_algorithms.py -k connected_components
```

## Demo image

`webgui/demo/connected_components_strokes.png` shows what connectivity does:
its strokes are one pixel wide, so diagonal parts hold together only with 8.
It was drawn with Pillow's `ImageDraw.line` (no smoothing) from NumPy sine,
spiral and zigzag curves on a black 240 × 160 image.
