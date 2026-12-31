# Hough Lines

Finds straight lines by voting. Every edge point votes for all lines that
could pass through it. Points on the same line agree on one cell of the vote
space, so the cells with the most votes are the lines. Gaps in a line do no
harm. The method finds no end points, so lines are drawn across the whole
image, in red.

```python
from hough_lines import hough_lines

out = hough_lines(image, vote_threshold=80, angle_step=1.0, max_lines=12)
```

`image` is a `uint8` grayscale or RGB array. The result is always RGB.

- `vote_threshold`: edge points a line needs. Raise it for large images.
- `angle_step`: degrees between the angles that are tried.
- `max_lines`: stop after this many lines, clearest first.

Command line and tests, from the project root:

```bash
.venv/bin/python -m hough_lines.hough_lines input.png output.png --vote-threshold 80
.venv/bin/pytest hough_lines
```

A thick stroke has an edge on both sides, so it can give two lines.

The demo `webgui/demo/hough_lines_road.png` is synthetic: polygons drawn with
Pillow at three times the size (sky, hills, grass, a road with two solid side
lines and a dashed centre line that meet in one point), shrunk to 480x320,
plus Gaussian noise from NumPy (standard deviation 6, seed 0).
