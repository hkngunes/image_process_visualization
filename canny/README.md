# Canny edges

Turns an image into thin white outlines on black:

1. blur, so noise does not count as edges
2. gradient: how fast and in which direction brightness changes
3. thinning: keep only the peak across each edge, one pixel wide
4. two thresholds: strong pixels are edges, weak ones may be
5. tracking: weak pixels stay only if they connect to a strong one

```python
from canny import canny
edges = canny(image, sigma=1.4, low=8, high=40)  # uint8 gray or RGB in, 0/255 gray out
```

- `sigma`: blur width in pixels. Higher ignores noise and fine texture. 0 turns the blur off.
- `high`: strength needed to start an edge, in gray levels. Without blur, a
  border between areas 50 levels apart has strength 50. Blur lowers it.
- `low`: strength needed to continue an edge. Above `high` it counts as equal to `high`.

Command line:

```bash
python -m canny.canny input.png output.png --sigma 1.4 --low 8 --high 40
```

Run tests: `pytest canny`
