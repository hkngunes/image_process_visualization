# Fourier filter

Splits an image into waves with the Fourier transform, removes the fast or the
slow ones, and puts the rest back together. The fast Fourier transform is
written from scratch (radix-2) in `fourier_filter.py`.

- **Low pass** keeps the slow waves: blurs, removes noise and fine patterns.
- **High pass** keeps the fast waves: edges and texture, drawn around mid-gray.

## Python

```python
from fourier_filter import fourier_filter

smooth = fourier_filter(image, "low", cutoff=30, soft_edge=10)
edges = fourier_filter(image, "high", cutoff=6, soft_edge=4)
```

`image` is a `uint8` gray or RGB array. `cutoff` and `soft_edge` are in percent
of the fastest wave a row or column can hold (light, dark, light, dark...).
Diagonal waves can be faster, up to 141 %. A `soft_edge` of 0 cuts hard and
causes ripples next to edges.

The image is padded with its mirror image to a power of two, at least 16 pixels
on each side. A fine pattern does not continue smoothly in the mirror, so a
trace of it can stay along the border.

## Command line

```
.venv/bin/python fourier_filter/fourier_filter.py in.png out.png --filter-type low --cutoff 30 --soft-edge 10
```

## Tests

```
.venv/bin/pytest fourier_filter
```

## Demo image

`webgui/demo/fourier_filter_stripes.png` is `cat.jpg` with a diagonal wave added:

```python
cat = np.asarray(Image.open("webgui/demo/cat.jpg").convert("RGB")).astype(float)
y, x = np.mgrid[:cat.shape[0], :cat.shape[1]]
stripes = 38 * np.sin(2 * np.pi * (0.20 * x + 0.13 * y))
out = np.clip(30 + 0.8 * cat + stripes[..., None], 0, 255)
Image.fromarray(out.astype(np.uint8)).save("webgui/demo/fourier_filter_stripes.png")
```
