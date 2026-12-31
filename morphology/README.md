# Morphology

Shrinks and grows the bright shapes of an image with a small pattern of
pixels, the structuring element. Written from scratch in `morphology.py`.

| Operation  | Does                                                              |
|------------|-------------------------------------------------------------------|
| `erode`    | Takes the darkest pixel under the element: bright shapes shrink   |
| `dilate`   | Takes the brightest pixel under the element: bright shapes grow   |
| `open`     | Erodes, then dilates: removes small bright details                |
| `close`    | Dilates, then erodes: fills small dark details                    |
| `gradient` | Dilation minus erosion: leaves the outlines                       |

Works on black and white, gray and RGB images. Colour channels are treated
separately, so eroding or dilating can create colours the input did not have.
Pixels outside the image are ignored.

## Python

```python
from morphology import morphology

clean = morphology(image, "open", shape="disc", size=9)
```

`image` is a `uint8` array. `shape` is `"square"`, `"disc"` or `"cross"`, and
`size` is an odd number of pixels.

## Command line

```
.venv/bin/python morphology/morphology.py in.png out.png --operation open --shape disc --size 9
```

## Tests

```
.venv/bin/pytest morphology
```

## Demo image

`webgui/demo/morphology_specks.png` was drawn with this script:

```python
import numpy as np
from PIL import Image, ImageDraw

picture = Image.new("L", (480, 320), 0)
draw = ImageDraw.Draw(picture)
draw.ellipse((40, 40, 170, 170), fill=255)
draw.rectangle((210, 40, 320, 150), fill=255)
draw.polygon([(400, 30), (345, 160), (455, 160)], fill=255)
draw.rounded_rectangle((40, 205, 230, 285), 30, fill=255)
draw.ellipse((110, 220, 160, 270), fill=0)
draw.rectangle((290, 200, 440, 230), fill=255)
draw.rectangle((350, 200, 380, 290), fill=255)
rng = np.random.default_rng(12)
for _ in range(900):  # specks of 1 to 4 pixels
    x, y, size = rng.integers(0, 480), rng.integers(0, 320), rng.integers(0, 4)
    draw.rectangle((x, y, x + size, y + size), fill=255)
for _ in range(14):  # scratches
    x, y = rng.integers(0, 480), rng.integers(0, 320)
    dx, dy = rng.integers(-90, 91, 2)
    draw.line((x, y, x + dx, y + dy), fill=255, width=2)
picture.save("webgui/demo/morphology_specks.png")
```
