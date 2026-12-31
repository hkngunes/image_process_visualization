# Gamma and contrast stretch

Changes brightness with one curve. The contrast stretch spreads the levels an
image uses over the full range, and gamma brightens or darkens the midtones.

```python
from gamma_contrast import gamma_contrast
out = gamma_contrast(image, gamma=1.3, low_cut=1, high_cut=1)  # uint8 gray or RGB
```

- `gamma`: `out = in ** (1 / gamma)` with levels from 0 to 1. Above 1 brightens,
  below 1 darkens, 1 changes nothing. Black and white stay where they are.
- `low_cut`, `high_cut`: percent of the pixels that may turn black or white.
  The black point is the highest level with at most `low_cut` percent of the
  pixels below it, the white point the lowest with at most `high_cut` percent
  above it. 0 uses the darkest and brightest level in the image.
- Colour images use one curve for red, green and blue, with the cuts taken from
  the brightness.
- If the cuts leave nothing to stretch, as in an image of a single level, only
  gamma is applied.

Command line:

```bash
python -m gamma_contrast.gamma_contrast input.png output.png --gamma 1.3 --low-cut 1 --high-cut 1
```

Run tests: `pytest gamma_contrast`
