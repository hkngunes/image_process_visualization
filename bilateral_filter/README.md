# Bilateral Filter

Smooths noise and fine texture but keeps edges sharp. Every pixel becomes a
weighted average of its neighbours. A neighbour counts less the farther away
it is, and also the more its colour differs, so the two sides of an edge do
not mix. The formulas and steps are at the top of `bilateral_filter.py`.

## Python

```python
from bilateral_filter import bilateral_filter

smooth = bilateral_filter(image, spatial_sigma=3.0, colour_sigma=40.0)
```

- `image`: `uint8` grayscale or RGB array.
- `spatial_sigma`: reach in pixels. The window is a disc with a radius of two
  sigmas, rounded up. The time grows with the square of this value.
- `colour_sigma`: how different a neighbour may be, in levels, and still
  count. Large values approach a Gaussian blur.

RGB images use one colour difference for all channels: the root mean square
of the differences in red, green and blue. At the image border, the border
pixels are repeated.

## Command line

```bash
.venv/bin/python -m bilateral_filter.bilateral_filter in.png out.png --spatial-sigma 3 --colour-sigma 40
```

## Tests

```bash
.venv/bin/pytest -q bilateral_filter
.venv/bin/pytest -q webgui/test_algorithms.py -k bilateral_filter
```
