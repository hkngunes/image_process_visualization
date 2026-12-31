# Median filter

Replaces every pixel by the middle one of the sorted values around it. That
removes specks (salt-and-pepper noise) while edges stay sharp. Written from
scratch in `median_filter.py`.

- Red, green and blue are filtered separately.
- Outside the image, the nearest border pixel is repeated.
- Specks go away as long as they fill less than half of the window. Details
  thinner than about half the window go away too.

## Python

```python
from median_filter import median_filter

clean = median_filter(image, size=5)
```

`image` is a `uint8` gray or RGB array, `size` an odd number of pixels.

## Command line

```
.venv/bin/python median_filter/median_filter.py in.png out.png --size 5
```

## Tests

```
.venv/bin/pytest median_filter
```
