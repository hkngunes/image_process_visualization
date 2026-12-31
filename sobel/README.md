# Sobel edges

Shows where brightness changes. Two 3x3 kernels measure the change from left to
right and from top to bottom. Together they give the strength and the direction
of every edge.

```python
from sobel import sobel
edges = sobel(image, threshold=10, output="strength")  # uint8 gray or RGB in
```

- `threshold`: edges weaker than this become black. In gray levels: a straight
  border between areas 50 levels apart has strength 50. 0 keeps everything.
- `output="strength"`: gray, stronger edges are brighter. Strengths are shown
  doubled, so everything from 128 levels on is white.
- `output="direction"`: RGB, just as bright, with a colour for the side that is
  brighter: red right, yellow-green below, cyan left, violet above.

There is no blur before the derivative, so noise shows up as faint edges. For
thin, connected outlines see [`canny/`](../canny/).

Command line:

```bash
python -m sobel.sobel input.png output.png --threshold 10 --show direction
```

Run tests: `pytest sobel`
