# Otsu threshold

Separates an image into 2, 3 or 4 classes by brightness. The thresholds are
not chosen by hand: Otsu's method tries them all and keeps those that make the
classes differ most (highest between-class variance).

```python
from otsu_threshold import otsu_threshold
out = otsu_threshold(image, classes=2)  # uint8 gray or RGB in, one gray shade per class out
```

- Two classes give black and white.
- Three and four classes use dynamic programming over all 256 levels. The
  result is exact, without trying millions of combinations.
- The thresholds hold for the whole image, so uneven lighting is a problem:
  a shadow can end up in the wrong class.
- An image of a single brightness has nothing to separate. It turns out white,
  or black if it was black.

Command line:

```bash
python -m otsu_threshold.otsu_threshold input.png output.png --classes 3
```

Run tests: `pytest otsu_threshold`
