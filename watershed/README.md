# Watershed

Splits an image into regions. The image is read as a landscape in which edges
are ridges and flat areas are valleys. Water rises from the valleys (the
markers), and a border forms where water from two markers meets.

```python
from watershed import watershed
out = watershed(image, threshold=20, smoothing=3.0)  # uint8 gray or RGB, returns RGB
```

- `threshold`: edge strength, in percent of the strongest edge, up to which a
  pixel counts as flat. Connected flat pixels form one marker, and every marker
  becomes one region.
- `smoothing`: standard deviation of the Gaussian blur applied first, in pixels.
  0 turns it off. More smoothing usually gives fewer regions.

Neighbours are the four pixels above, below, left and right. Where two markers
reach a pixel at the same moment, the one with the higher number gets it.

Command line:

```bash
python -m watershed.watershed input.png output.png --threshold 20 --smoothing 3
```

Run tests: `pytest watershed`
