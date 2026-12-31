# Harris Corners

Finds corners: points where the brightness changes in every direction. The
changes around each pixel are summed over a small window and turned into one
score, which is positive at corners, negative along edges and near zero in
flat areas. The best scores are marked with a red ring.

```python
from harris_corners import harris_corners

out = harris_corners(image, k=0.05, threshold=0.03, sigma=1.5)
```

`image` is a `uint8` grayscale or RGB array. The result is always RGB.

- `k`: how strictly edges are rejected (0 up to, not including, 0.25).
- `threshold`: lowest score that counts, as a share of the best score. Scores
  grow with the fourth power of contrast, so small values are normal.
- `sigma`: size of the window. Corners closer than about two sigma are merged.

At most 300 corners are marked, strongest first.

Command line and tests, from the project root:

```bash
.venv/bin/python -m harris_corners.harris_corners input.png output.png --threshold 0.03
.venv/bin/pytest harris_corners
```

The demo `webgui/demo/harris_corners_chessboard.png` is synthetic: a framed
6x6 chessboard in perspective, a triangle, a disc and a tilted rectangle,
drawn as polygons with Pillow at four times the size, shrunk to 480x320, plus
Gaussian noise from NumPy (standard deviation 3, seed 0). The disc has no
corners, so it should stay unmarked.
