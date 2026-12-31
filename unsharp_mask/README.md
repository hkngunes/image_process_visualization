# Unsharp mask

Sharpens an image. A blurred copy is subtracted from the image, which leaves
only the fine detail, and that detail is added back on top.

```python
from unsharp_mask import unsharp_mask
out = unsharp_mask(image, amount=2.0, radius=2.0, threshold=2.0)  # uint8 gray or RGB
```

- `amount`: how much of the difference to add. 0 returns the image unchanged.
- `radius`: standard deviation of the Gaussian blur in pixels. Larger values
  sharpen coarser detail and give wider halos along edges.
- `threshold`: differences up to and including this many brightness levels are
  ignored, so weak noise is not sharpened.

On colour images the difference is measured on the brightness, and red, green
and blue get the same change. Sharpening them one by one would cause coloured
fringes at edges. Only where a channel reaches 0 or 255 can the colour shift.

Command line:

```bash
python -m unsharp_mask.unsharp_mask input.png output.png --amount 2 --radius 2 --threshold 2
```

Run tests: `pytest unsharp_mask`
