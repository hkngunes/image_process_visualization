"""Turn images from any folder into a single PNG that Claude Code can show.

Claude Code views an image by reading a PNG/JPEG file, so the easiest way to
look at many images (or an algorithm's input vs. output) is to compose them
into one labeled sheet and save it. This module does exactly that with
NumPy + Pillow only.

Commands (run from the repository root):

    # Contact sheet of every image in a folder (recursive with -r)
    python -m visualize grid path/to/folder -o visualize/output/sheet.png

    # Side-by-side comparison (e.g. before / after an algorithm), with
    # optional absolute-difference panel and intensity histograms
    python -m visualize compare in.png out.png --labels input clahe --diff --hist

    # Run an algorithm on the fly and compare (any algorithm
    # of the web GUI; histogram_matching also needs --target)
    python -m visualize compare in.png --apply clahe --clip-limit 3 --hist

Non-uint8 images (16-bit PNG/TIFF, float, thermal/depth maps) are
contrast-stretched to 0-255 using the 1st-99th percentiles so they are
visible; use ``--colormap`` to false-color single-channel images.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp", ".pgm", ".ppm"}
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "output"

# Claude Code downsizes large images anyway; keeping sheets around this size
# keeps them sharp and cheap to view.
DEFAULT_MAX_WIDTH = 1600

BG = (30, 30, 30)
FG = (235, 235, 235)


# --------------------------------------------------------------------------
# Loading / conversion
# --------------------------------------------------------------------------

def find_images(paths: Iterable[str | Path], recursive: bool = False) -> list[Path]:
    """Expand files and folders into a sorted list of image paths."""
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            found.extend(sorted(f for f in it if f.is_file() and f.suffix.lower() in IMAGE_EXTS))
        elif p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(p)
    return found


def on_white(img: Image.Image) -> Image.Image:
    """Lay an image with transparent parts on white. Dropping the transparency
    would show whatever colour is stored under them, which is often black."""
    if "A" not in img.getbands() and "transparency" not in img.info:
        return img
    img = img.convert("RGBA")
    ground = Image.new("RGBA", img.size, "white")
    ground.alpha_composite(img)
    return ground


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as a NumPy array, keeping bit depth (16-bit, float...)."""
    img = Image.open(path)
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        return np.asarray(img)
    if img.mode in ("L", "LA", "1"):
        return np.asarray(on_white(img).convert("L"))
    return np.asarray(on_white(img).convert("RGB"))


def to_display(arr: np.ndarray, colormap: str | None = None) -> np.ndarray:
    """Convert any array to a displayable uint8 gray or RGB array.

    uint8 data is kept as-is. Other dtypes are stretched between the 1st and
    99th percentile. ``colormap`` ('jet', 'inferno', 'gray') false-colors
    single-channel data.
    """
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]

    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    elif arr.dtype != np.uint8:
        a = arr.astype(np.float64)
        finite = a[np.isfinite(a)]
        if finite.size == 0:
            a = np.zeros_like(a)
        else:
            lo, hi = np.percentile(finite, [1, 99])
            if hi <= lo:
                lo, hi = finite.min(), finite.max()
            a = (np.nan_to_num(a, nan=lo) - lo) / max(hi - lo, 1e-12)
        arr = np.clip(np.round(a * 255), 0, 255).astype(np.uint8)

    if colormap and colormap != "gray" and arr.ndim == 2:
        arr = _apply_colormap(arr, colormap)
    return arr


def _apply_colormap(gray: np.ndarray, name: str) -> np.ndarray:
    t = gray.astype(np.float64) / 255.0
    if name == "jet":
        r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    elif name == "inferno":
        # Piecewise-linear approximation of matplotlib's 'inferno'.
        stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        cols = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]]) / 255
        r, g, b = (np.interp(t, stops, cols[:, k]) for k in range(3))
    else:
        raise ValueError(f"Unknown colormap {name!r} (use jet, inferno or gray)")
    return np.clip(np.round(np.stack([r, g, b], -1) * 255), 0, 255).astype(np.uint8)


def _to_pil_rgb(arr: np.ndarray) -> Image.Image:
    img = Image.fromarray(arr)
    return img.convert("RGB")


def _fit(img: Image.Image, box_w: int, box_h: int) -> Image.Image:
    """Resize to fit a box, keeping aspect. Upscale small images with NEAREST
    so individual pixels stay visible."""
    scale = min(box_w / img.width, box_h / img.height)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    resample = Image.NEAREST if scale > 1 else Image.LANCZOS
    return img.resize(size, resample)


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _truncate(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> str:
    if draw.textlength(text, font=font) <= max_w:
        return text
    while text and draw.textlength(text + "…", font=font) > max_w:
        text = text[:-1]
    return text + "…"


def _describe(arr: np.ndarray) -> str:
    shape = "x".join(map(str, arr.shape[:2][::-1]))
    ch = "" if arr.ndim == 2 else f"x{arr.shape[2]}"
    return f"{shape}{ch} {arr.dtype} [{arr.min():.4g}, {arr.max():.4g}]"


# --------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------

def histogram_panel(arr: np.ndarray, width: int = 256, height: int = 120) -> Image.Image:
    """Render an intensity histogram (per channel for RGB) as an image."""
    disp = to_display(arr)
    img = Image.new("RGB", (width, height), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    channels = [(disp, (220, 220, 220))] if disp.ndim == 2 else [
        (disp[..., 0], (240, 80, 80)), (disp[..., 1], (80, 220, 80)), (disp[..., 2], (90, 130, 255))]
    hists = [np.bincount(c.ravel(), minlength=256) for c, _ in channels]
    peak = max(h.max() for h in hists) or 1
    xs = np.linspace(0, width - 1, 256)
    for h, (_, color) in zip(hists, channels):
        pts = [(float(x), height - 1 - (height - 4) * v / peak) for x, v in zip(xs, h)]
        draw.line(pts, fill=color, width=1)
    return img


def _sheet(
    panels: Sequence[Image.Image],
    labels: Sequence[str],
    sublabels: Sequence[str],
    cols: int,
    cell_w: int,
    cell_h: int,
    title: str | None,
) -> Image.Image:
    pad = 8
    font = _font(14)
    small = _font(11)
    label_h = 36 if any(sublabels) else 20
    title_h = 30 if title else 0
    rows = math.ceil(len(panels) / cols)

    W = cols * (cell_w + pad) + pad
    H = title_h + rows * (cell_h + label_h + pad) + pad
    sheet = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((pad, 6), title, fill=FG, font=_font(18))

    for i, (panel, label, sub) in enumerate(zip(panels, labels, sublabels)):
        r, c = divmod(i, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = title_h + pad + r * (cell_h + label_h + pad)
        fitted = _fit(panel, cell_w, cell_h)
        sheet.paste(fitted, (x0 + (cell_w - fitted.width) // 2, y0 + (cell_h - fitted.height) // 2))
        draw.text((x0, y0 + cell_h + 3), _truncate(draw, label, font, cell_w), fill=FG, font=font)
        if sub:
            draw.text((x0, y0 + cell_h + 20), _truncate(draw, sub, small, cell_w),
                      fill=(160, 160, 160), font=small)
    return sheet


def _cell_size(arrays: Sequence[np.ndarray], cols: int, max_width: int) -> tuple[int, int]:
    pad = 8
    cell_w = max(64, (max_width - pad * (cols + 1)) // cols)
    # Use the median aspect ratio so cells match typical images.
    aspect = float(np.median([a.shape[0] / a.shape[1] for a in arrays]))
    cell_h = max(48, round(cell_w * aspect))
    return cell_w, cell_h


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def _names(labels: Sequence[str] | None, names: list[str]) -> list[str]:
    """The given labels, one per image, or else ``names``."""
    if labels and len(labels) != len(names):
        raise ValueError(f"{len(labels)} labels for {len(names)} images")
    return list(labels) if labels else names


def grid(
    images: Sequence[np.ndarray | str | Path],
    labels: Sequence[str] | None = None,
    cols: int | None = None,
    max_width: int = DEFAULT_MAX_WIDTH,
    colormap: str | None = None,
    title: str | None = None,
    info: bool = True,
) -> Image.Image:
    """Compose images (arrays or paths) into one labeled contact sheet."""
    if not images:
        raise ValueError("No images to show")
    arrays, auto_labels = [], []
    for im in images:
        if isinstance(im, (str, Path)):
            arrays.append(load_image(im))
            auto_labels.append(Path(im).name)
        else:
            arrays.append(np.asarray(im))
            auto_labels.append(f"#{len(arrays)}")
    labels = _names(labels, auto_labels)
    cols = cols or min(len(arrays), 4 if len(arrays) > 4 else len(arrays))
    cell_w, cell_h = _cell_size(arrays, cols, max_width)
    panels = [_to_pil_rgb(to_display(a, colormap)) for a in arrays]
    subs = [_describe(a) if info else "" for a in arrays]
    return _sheet(panels, labels, subs, cols, cell_w, cell_h, title)


def compare(
    images: Sequence[np.ndarray | str | Path],
    labels: Sequence[str] | None = None,
    diff: bool = False,
    hist: bool = False,
    max_width: int = DEFAULT_MAX_WIDTH,
    colormap: str | None = None,
    title: str | None = None,
) -> Image.Image:
    """Side-by-side view of 2+ images in one row, optionally with an
    |a - b| difference panel (first vs. last) and a row of histograms."""
    arrays = [load_image(i) if isinstance(i, (str, Path)) else np.asarray(i) for i in images]
    names = _names(labels, [
        Path(i).name if isinstance(i, (str, Path)) else f"#{k + 1}" for k, i in enumerate(images)])

    if diff:
        a, b = to_display(arrays[0]), to_display(arrays[-1])
        if a.shape[:2] != b.shape[:2]:
            raise ValueError("--diff needs images of equal size")
        if a.ndim != b.ndim:
            a = a if a.ndim == 2 else a.mean(-1).astype(np.uint8)
            b = b if b.ndim == 2 else b.mean(-1).astype(np.uint8)
        d = np.abs(a.astype(np.int16) - b.astype(np.int16))
        d = d.max(-1) if d.ndim == 3 else d
        arrays.append(d.astype(np.float64))  # stretched for visibility
        names.append(f"|{names[0]} - {names[-1]}|")

    cols = len(arrays)
    cell_w, cell_h = _cell_size(arrays, cols, max_width)
    panels = [_to_pil_rgb(to_display(a, colormap if k < len(images) else "inferno"))
              for k, a in enumerate(arrays)]
    subs = [_describe(a) for a in arrays]
    labels_all = list(names)

    if hist:
        hist_h = max(80, cell_h // 3)
        for a, n in zip(arrays[:len(images)], names[:len(images)]):
            panels.append(histogram_panel(a, cell_w, hist_h))
            labels_all.append(f"histogram: {n}")
            subs.append(f"mean {to_display(a).mean():.1f}  std {to_display(a).std():.1f}")
        # Histograms go on their own row; pad the image row if diff added a column.
        sheet_top = _sheet(panels[:cols], labels_all[:cols], subs[:cols], cols, cell_w, cell_h, title)
        sheet_bot = _sheet(panels[cols:], labels_all[cols:], subs[cols:], cols, cell_w, hist_h, None)
        out = Image.new("RGB", (sheet_top.width, sheet_top.height + sheet_bot.height), BG)
        out.paste(sheet_top, (0, 0))
        out.paste(sheet_bot, (0, sheet_top.height))
        return out
    return _sheet(panels, labels_all, subs, cols, cell_w, cell_h, title)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

# Options of their own, from before there was --set: name -> (algorithm, parameters).
OWN_OPTIONS = {
    "clip_limit": ("clahe", ("clip_limit",)),
    "grid": ("clahe", ("grid_rows", "grid_cols")),
    "mode": ("histogram_matching", ("mode",)),
    "strength": ("histogram_matching", ("strength",)),
}


def _apply_algorithm(name: str, arr: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, str]:
    """Run an algorithm as the web GUI describes it. Also returns the given parameters as text."""
    from webgui.algorithms import ALGORITHMS
    if name not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {name!r}, choose from: {', '.join(sorted(ALGORITHMS))}")
    given = dict(item.partition("=")[::2] for item in args.set)
    own = {}  # not bound to the steps of the sliders in the GUI
    for option, (algorithm, names) in OWN_OPTIONS.items():
        value = getattr(args, option)
        if value is None:
            continue
        if algorithm != name:
            raise ValueError(f"--{option.replace('_', '-')} is only for {algorithm}")
        own |= dict(zip(names, value if option == "grid" else [value]))
    detail = ", ".join(f"{key}={value}" for key, value in {**given, **own}.items()) or "defaults"
    params = {p.name: p.parse(given.pop(p.name, str(p.default))) for p in ALGORITHMS[name].params}
    if given:
        raise ValueError(f"{name} has no parameter {', '.join(given)}, only: {', '.join(params)}")
    images = {"image": to_display(arr)}
    if name == "histogram_matching":
        images["target"] = to_display(load_image(args.target))
    return ALGORITHMS[name].run(images, {**params, **own}), detail


def _save(img: Image.Image, out: Path | None, default_name: str) -> Path:
    out = out or DEFAULT_OUT_DIR / default_name
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print(f"Saved {out} ({img.width}x{img.height})")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m visualize", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-o", "--output", type=Path, help="Output PNG (default: visualize/output/<cmd>.png)")
    common.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    common.add_argument("--colormap", choices=["gray", "jet", "inferno"])
    common.add_argument("--title")

    g = sub.add_parser("grid", parents=[common], help="Contact sheet of images / folders")
    g.add_argument("paths", nargs="+", help="Image files and/or folders")
    g.add_argument("-r", "--recursive", action="store_true")
    g.add_argument("--cols", type=int)
    g.add_argument("--limit", type=int, default=48, help="Max images per sheet (default 48)")
    g.add_argument("--no-info", action="store_true", help="Hide size/dtype/range line")

    c = sub.add_parser("compare", parents=[common], help="Side-by-side comparison")
    c.add_argument("paths", nargs="+", help="Images to compare (left to right)")
    c.add_argument("--labels", nargs="+")
    c.add_argument("--diff", action="store_true", help="Add |first - last| panel")
    c.add_argument("--hist", action="store_true", help="Add histogram row")
    c.add_argument("--apply", metavar="ALGORITHM", help="Run an algorithm on the (single) input, e.g. clahe or sobel")
    c.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="Parameter for --apply (repeatable)")
    c.add_argument("--clip-limit", type=float, help="clahe, like --set clip_limit=VALUE")
    c.add_argument("--grid", type=int, nargs=2, metavar=("ROWS", "COLS"), help="clahe")
    c.add_argument("--target", type=Path, help="Target image (histogram_matching)")
    c.add_argument("--mode", choices=["rgb", "luma"], help="histogram_matching")
    c.add_argument("--strength", type=float, help="histogram_matching")

    args = p.parse_args(argv)

    if args.cmd == "grid":
        files = find_images(args.paths, args.recursive)
        if not files:
            p.error("no images found")
        if len(files) > args.limit:
            print(f"Found {len(files)} images; showing first {args.limit} (use --limit)")
            files = files[:args.limit]
        img = grid(files, cols=args.cols, max_width=args.max_width, colormap=args.colormap,
                   title=args.title, info=not args.no_info)
        _save(img, args.output, "grid.png")
    else:
        items: list = list(find_images(args.paths))
        labels = args.labels
        if args.apply == "histogram_matching" and not args.target:
            p.error("--apply histogram_matching needs --target IMAGE")
        if not args.apply and len(items) < 2:
            p.error("compare needs at least 2 images (or one image with --apply)")
        try:
            if args.apply:
                src = load_image(items[0])
                result, detail = _apply_algorithm(args.apply, src, args)
                items, names = [src, result], [Path(args.paths[0]).name, f"{args.apply} ({detail})"]
                if args.apply == "histogram_matching":
                    items.insert(1, load_image(args.target))
                    names.insert(1, f"target: {args.target.name}")
                labels = labels or names
            img = compare(items, labels=labels, diff=args.diff, hist=args.hist,
                          max_width=args.max_width, colormap=args.colormap, title=args.title)
        except ValueError as exc:
            p.error(str(exc))
        _save(img, args.output, "compare.png")


if __name__ == "__main__":
    main()
