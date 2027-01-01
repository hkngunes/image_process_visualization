# Image Processes

From-scratch implementations of classic image processes.

Each one comes with a web page to try it with live parameters, and a
tracker that steps through the real source line by line.

```bash
python -m webgui            # after the setup below, open http://localhost:8000
```

## Algorithms

NumPy only, one self-contained file each.

**Histogram and intensity**

| Folder | What it does |
| --- | --- |
| [`histogram_equalization/`](histogram_equalization/) | Spreads the levels so that dark or flat images gain contrast |
| [`histogram_matching/`](histogram_matching/) | Gives an image the histogram of a target image |
| [`clahe/`](clahe/) | Contrast Limited Adaptive Histogram Equalization |
| [`gamma_contrast/`](gamma_contrast/) | Uses the full range from black to white and adjusts the midtones |
| [`otsu_threshold/`](otsu_threshold/) | Finds the brightness that best separates dark from bright |

**Filtering**

| Folder | What it does |
| --- | --- |
| [`gaussian_blur/`](gaussian_blur/) | Softens an image by averaging each pixel with its neighbours |
| [`median_filter/`](median_filter/) | Removes specks by taking the middle value around each pixel |
| [`bilateral_filter/`](bilateral_filter/) | Smooths noise but keeps edges sharp |
| [`unsharp_mask/`](unsharp_mask/) | Sharpens by adding back the detail that a blur removes |

**Edges and shapes**

| Folder | What it does |
| --- | --- |
| [`sobel/`](sobel/) | Measures how fast, and which way, brightness changes |
| [`canny/`](canny/) | Thin, clean outlines, with faint stretches kept if connected |
| [`hough_lines/`](hough_lines/) | Finds straight lines by letting edge points vote |
| [`harris_corners/`](harris_corners/) | Finds points where the brightness changes in every direction |

**Segmentation and morphology**

| Folder | What it does |
| --- | --- |
| [`morphology/`](morphology/) | Shrinks and grows bright shapes to clean or outline them |
| [`connected_components/`](connected_components/) | Finds separate bright regions and gives each its own colour |
| [`kmeans_segmentation/`](kmeans_segmentation/) | Groups the pixels around a few colours and repaints the image with them |
| [`watershed/`](watershed/) | Regions spread like water from markers and meet at borders |

**Frequency**

| Folder | What it does |
| --- | --- |
| [`fourier_filter/`](fourier_filter/) | Splits an image into waves and removes the fast or slow ones |

**Tools**

| Folder | What it does |
| --- | --- |
| [`webgui/`](webgui/) | Web GUI: live parameters, a step-by-step tracker and a lab for chains of algorithms |
| [`visualize/`](visualize/) | Puts images or before/after results on one sheet |

Every algorithm folder except `clahe` and `histogram_matching`, which are described
below, has its own README with Python and command line use.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## CLAHE

```python
from clahe import clahe
out = clahe(image, clip_limit=2.0, tile_grid_size=(8, 8))  # uint8 gray or RGB
```

Command line:

```bash
python -m clahe input.png output.png --clip-limit 2.0 --grid 8 8
```

Run tests:

```bash
pytest clahe
```

## Histogram matching

```python
from histogram_matching import match_histogram
out = match_histogram(image, target, mode="rgb", strength=1.0)  # mode: rgb or luma
```

Command line:

```bash
python -m histogram_matching input.png target.png output.png --mode rgb
```

Run tests: `pytest histogram_matching`

## Visualize

Composes images into one labeled PNG (default: `visualize/output/`), which
can be opened in Claude Code (ask it to read/show the file) or any viewer.
16-bit / float images (e.g. thermal, depth) are auto contrast-stretched, and
transparent parts are shown white.

```bash
# Contact sheet of a folder (-r recursive, --colormap jet|inferno for 1-channel)
python -m visualize grid path/to/images --title "dataset"

# Compare images side by side, with |difference| and histograms
python -m visualize compare before.png after.png --diff --hist

# Run CLAHE on an image and compare in one step
python -m visualize compare input.png --apply clahe --clip-limit 3 --diff --hist
python -m visualize compare input.png --apply histogram_matching --target target.png --hist

# Any algorithm of the web GUI, with its parameters
python -m visualize compare input.png --apply canny --set sigma=2 --set high=30
```

From Python:

```python
from visualize import grid, compare
compare([img, out], labels=["input", "clahe"], diff=True, hist=True).save("cmp.png")
```

Run tests: `pytest visualize`

## Web GUI

```bash
python -m webgui            # then open http://localhost:8000
```

Scroll through the groups on the home page and choose an algorithm. Pull down at
the top, or press the bar there, for the settings: the language is English or
Turkish, chosen separately for the page and the pseudocode. Both start as the
one of the device. The theme is light, dark or that of the system. **About** shows the
version and where the app comes from. The objects
behind the groups were made with the algorithms of each group (`webgui/backdrops.py`).
The first card, **Image Lab**, applies several algorithms one after another: each list
adds a step, the button beside it opens the settings of that step, and steps can be
moved up or removed. Its tracker shows the main stages of every step instead of the code,
such as the blur, the thinning and the two thresholds of Canny, and its lessons are an
introduction to image processing in general.
On an algorithm's page, pick demo images or upload your own, and move the
parameters to see the output update. Your own images stay in the list beside the
demo images, which scrolls sideways (also with the wheel and the arrow keys), and
the pencil takes them off it. Only the place of a file is remembered: it is read
from there each time, never copied or deleted.
**Save** keeps the current parameters under a name, which it suggests from their values, and **Load** lists what was
saved for that algorithm. They are stored in the browser, not on the server.
**Lesson** explains the algorithm in three levels (Intro, Advanced, Professional),
each with its own colour and a place for notes, which stay in the browser.
**Back up my personal data** in the settings puts your images, notes, saved parameters
and settings into one zip file, and **Load my personal data** brings them back, in place
of the current ones, which are backed up first. Backups are kept in the app's data folder
(`~/.local/share/image-processes/backups` on Linux), or in the browser where there is no
server. Save one as a file to move it to another device.
**Save image** above the output saves it as a file. The suggested name holds the
input, the algorithm and the parameters, such as `demo_5_canny_gss_1_4_lt_8_ht_40.jpg`.
Its ending is that of the input. Change it to save as png, jpg, webp, bmp, gif or tiff.
**Tracker** opens the source next to the image and steps through the
real run. The image starts as the input and turns into the output. Small
panels below it show what drives the algorithm, such as a kernel, a histogram
with its threshold or a frequency spectrum.
It starts with the pseudocode. The tab beside it
holds the real source: both show the same run, so switching keeps the place and
the values. Variables the current line will change are listed first. Click a line number to
set a breakpoint.

Zoom the tracker image with the magnifier buttons, a touchpad pinch or the mouse
wheel (centred on the cursor), and drag to move around. Click a variable's
preview or a panel to enlarge it.

| Key | Action |
| --- | --- |
| F10 / Shift+F10 | Step over / step back |
| F11 / Shift+F11 | Step into / step out (in the pseudocode: out of the loop) |
| F8 | Continue to the next breakpoint |

The server only listens on this computer. The list of your images is in the app's
own folder (`~/.local/share/image-processes` on Linux,
`~/Library/Application Support/image-processes` on macOS,
`%LOCALAPPDATA%\image-processes` on Windows). That folder holds a copy of an image
only after restoring a backup whose original is gone. What the algorithms work on
stays in memory. Images
larger than 1280 px are shrunk. Restart it after editing an algorithm.

To add an algorithm, define `ALGORITHM` in `webgui/algorithms/<id>.py` and put
its id in a group in `webgui/algorithms/__init__.py`. `webgui/test_algorithms.py` and
`webgui/test_lab.py` then check it like all the others.

### On a phone, without a server

The same GUI also runs entirely in the browser: Python itself is loaded into
the page with [Pyodide](https://pyodide.org). It works on iPhone and Android,
nothing has to be installed, and your pictures never leave the phone. The
layout adapts to small screens.

Your images are remembered there as well. Where the browser can refer to a file
(Chrome and Edge, on Android in newer versions), only that reference is kept, and the
browser may ask again before opening it. Safari and Firefox cannot, so they keep a
copy in the browser's storage. The page says which of the two it is.

```bash
python -m webgui.build site               # writes a folder of static files
python -m http.server 8001 -d site        # try it here: http://localhost:8001
```

`.github/workflows/pages.yml` publishes it on GitHub Pages with every push to
`main`. This has to be switched on once: repository Settings, Pages, Source:
GitHub Actions.

The first visit downloads the app, about 14 MB, and the first algorithm that is opened
downloads Python, about 10 MB more. The home page and the lessons work without it.
After that everything opens from the device, also offline (`webgui/static/sw.js`). A new version is fetched
in the background and shows on the home page as soon as it is complete. It needs
Safari 16.4, Chrome 112 or newer. Images larger than 800 px are shrunk there.

Demo images from [scikit-image](https://scikit-image.org): `demo_2`, `demo_9`
(released into the public domain), `demo_7` (Brooklyn Museum, no known copyright restrictions),
`demo_3` (public domain, SpaceX), and under CC0 `demo_6` (Mikael Häggström),
`demo_4` (Stefan van der Walt), `demo_5` (Rachel Michetti), `demo_8` (Lav
Varshney) and `demo_14` (CC0Textures). `demo_1`, `demo_10` and `demo_12`
are altered copies of `demo_5`, `demo_4` and `demo_8`. `demo_11`, `demo_13`
and `demo_15` to `demo_18` are synthetic. Headings on the home page use
[Bricolage Grotesque](https://github.com/ateliertriay/bricolage) (SIL Open Font License).

Run tests: `pytest webgui`. Run `pytest` for everything (about 1 to 2 minutes).
