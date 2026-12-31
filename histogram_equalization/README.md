# Histogram Equalization

Spreads the levels of an image so that all of them are used about equally
often. Detail in dark or low-contrast images becomes visible.

Each level is replaced through the cumulative histogram:

    new level = 255 * (cumulative - darkest) / (pixels - darkest)

`cumulative` is the number of pixels at or below the level, and `darkest` the
count of the darkest level in the image. So the darkest level becomes 0 and
the brightest 255. An image with a single level stays unchanged.

## Python

```python
from histogram_equalization import equalize_histogram

out = equalize_histogram(image, mode="luma", strength=1.0)
```

- `image`: `uint8` grayscale or RGB array.
- `mode`: `"luma"` equalizes brightness only and keeps the hue, except where
  a channel reaches 0 or 255. `"rgb"` equalizes each channel separately, which
  also shifts the colours.
- `strength`: 0 keeps the input, 1 applies the full equalization.

For equalization that adapts to each part of the image, see `clahe`.

## Command line

```bash
.venv/bin/python -m histogram_equalization.histogram_equalization in.png out.png --mode luma --strength 1
```

## Tests

```bash
.venv/bin/pytest -q histogram_equalization
.venv/bin/pytest -q webgui/test_algorithms.py -k histogram_equalization
```
