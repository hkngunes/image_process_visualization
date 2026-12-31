# K-means segmentation

Finds the k colours that represent an image best and paints every pixel in the
nearest one. Pixels go to their nearest colour centre, every centre moves to
the average of its pixels, and this repeats until the centres stand still.

```python
from kmeans_segmentation import kmeans_segmentation
out = kmeans_segmentation(image, k=4, max_rounds=30)  # uint8 gray or RGB, same shape back
```

- `k`: number of colours. An image with fewer different colours keeps them.
- `max_rounds`: upper limit for the rounds. It stops earlier if no centre moves.

The start is fixed, not random: the pixel closest to the average colour, then
always the pixel farthest from all centres chosen so far. A centre that loses
all its pixels stays where it is.

Images with more than 150,000 pixels use a regular grid of at most that many to
find the centres. Every pixel is then assigned in a last pass.

Command line:

```bash
python -m kmeans_segmentation.kmeans_segmentation input.png output.png --k 4 --max-rounds 30
```

Run tests: `pytest kmeans_segmentation`
