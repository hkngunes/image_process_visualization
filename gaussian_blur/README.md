# Gaussian Blur

Softens an image: every pixel becomes a weighted average of its neighbours,
with weights that follow a bell curve. This is a convolution, done here as
two fast passes (sideways, then up and down) that together equal one pass
with the full 2-D kernel. The docstring in `gaussian_blur.py` explains why.

```python
from gaussian_blur import gaussian_blur

out = gaussian_blur(image, size=31, sigma=5.0)
```

`image` is a `uint8` grayscale or RGB array. Border pixels are repeated
outwards.

- `size`: width and height of the kernel, an odd number.
- `sigma`: width of the bell curve in pixels. Larger blurs more.

Use a size of about `6 * sigma + 1`. A smaller kernel cuts the bell off, so
the blur gets weaker and closer to a plain average. A larger one only costs
time.

Command line and tests, from the project root:

```bash
.venv/bin/python -m gaussian_blur.gaussian_blur input.png output.png --size 31 --sigma 5
.venv/bin/pytest gaussian_blur
```
