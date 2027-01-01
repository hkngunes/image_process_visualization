"""Draws the objects that float behind the home page.

    python -m webgui.backdrops

Simple solids are rendered and then put through this project's own algorithms,
so each group shows what its algorithms do: blurred objects behind Filtering,
outlined ones behind Edges and shapes. The files are part of the repository,
so this only has to run after changing something here. ``static/home.js``
places them.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from canny import canny
from connected_components import label_components
from fourier_filter import fourier_filter
from gamma_contrast import gamma_contrast
from gaussian_blur import gaussian_blur
from kmeans_segmentation import kmeans_segmentation
from median_filter import median_filter
from morphology import morphology
from otsu_threshold import otsu_threshold
from sobel import sobel
from unsharp_mask import unsharp_mask

OUT = Path(__file__).resolve().parent / "static"
SIDE = 420
Solid = Callable[[np.ndarray], np.ndarray]  # points (n, 3) -> distance to the surface

CORAL, SAND = (255, 116, 84), (255, 205, 150)
AQUA, SKY = (70, 214, 196), (90, 150, 255)
LIME, MINT = (190, 240, 80), (90, 220, 150)
VIOLET, PINK = (160, 128, 255), (255, 120, 190)
BLUE, ICE = (80, 130, 255), (150, 220, 255)


# ---------- solids ----------

def _length(p: np.ndarray) -> np.ndarray:
    return np.sqrt((p * p).sum(axis=-1))


def sphere(radius: float) -> Solid:
    return lambda p: _length(p) - radius


def torus(ring: float, tube: float) -> Solid:
    return lambda p: np.hypot(np.hypot(p[:, 0], p[:, 1]) - ring, p[:, 2]) - tube


def box(half: tuple[float, float, float], rounding: float) -> Solid:
    def distance(p: np.ndarray) -> np.ndarray:
        q = np.abs(p) - (np.array(half) - rounding)
        return _length(np.maximum(q, 0)) + np.minimum(q.max(axis=1), 0) - rounding
    return distance


def capsule(half_length: float, radius: float) -> Solid:
    def distance(p: np.ndarray) -> np.ndarray:
        q = p.copy()
        q[:, 1] -= np.clip(q[:, 1], -half_length, half_length)
        return _length(q) - radius
    return distance


def octahedron(size: float, rounding: float) -> Solid:
    return lambda p: (np.abs(p).sum(axis=1) - size) * 0.57735 - rounding


def pebbles(centres: list[tuple[float, float, float]], blend: float) -> Solid:
    """Balls (x, y, radius) that melt together where they touch."""
    def distance(p: np.ndarray) -> np.ndarray:
        parts = [np.exp(-(_length(p - np.array([x, y, 0])) - r) / blend) for x, y, r in centres]
        return -blend * np.log(np.sum(parts, axis=0) + 1e-30)
    return distance


def _rotation(degrees: tuple[float, float, float]) -> np.ndarray:
    a, b, c = np.radians(degrees)
    x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return z @ y @ x


def render(solid: Solid, turn: tuple[float, float, float], light: tuple, dark: tuple,
           side: int = SIDE) -> tuple[np.ndarray, np.ndarray]:
    """Colour (h, w, 3) and coverage (h, w), both uint8. The view spans -1.3 to 1.3."""
    n = side * 2  # halved at the end, for smooth outlines
    axis = (np.arange(n) + 0.5) / n * 2.6 - 1.3
    x, y = np.meshgrid(axis, -axis)
    rotation = _rotation(turn)
    at = lambda p: solid(p @ rotation)

    points = np.stack([x.ravel(), y.ravel(), np.full(n * n, 1.6)], axis=1)
    active = np.arange(n * n)
    hit = np.zeros(n * n, bool)
    for _ in range(90):
        d = at(points[active])
        hit[active[d < 0.002]] = True
        points[active, 2] -= np.maximum(d, 0.002) * 0.9
        active = active[(d >= 0.002) & (points[active, 2] > -1.6)]
        if not active.size:
            break

    p = points[hit]
    step = 0.003
    normal = np.stack([at(p + step * e) - at(p - step * e) for e in np.eye(3)], axis=1)
    normal /= _length(normal)[:, None] + 1e-9
    toward = lambda v: np.clip(normal @ (np.array(v) / np.linalg.norm(v)), 0, 1)

    # A soft lamp up left, a coloured one from below, and a bright rim.
    diffuse = 0.75 * toward((-0.6, 0.9, 0.8)) + 0.12
    fill = 0.45 * toward((0.9, -0.7, 0.3))
    rim = (1 - normal[:, 2].clip(0, 1)) ** 3
    mirrored = 2 * normal[:, 2:3] * normal - np.array([0, 0, 1])
    lamp = np.clip((mirrored @ (np.array([-0.5, 0.75, 0.45]) / 1.006) - 0.86) / 0.08, 0, 1)
    shade = (diffuse[:, None] * np.array(light) + fill[:, None] * np.array(dark)
             + 0.35 * rim[:, None] * np.array(light) + 150 * (lamp ** 2)[:, None])

    colour = np.zeros((n * n, 3))
    colour[hit] = np.clip(shade, 0, 255)
    halve = lambda a: a.reshape(side, 2, side, 2, -1).mean(axis=(1, 3))
    coverage = halve(hit.astype(float))
    colour = halve(colour) / np.maximum(coverage, 1e-6)
    return np.clip(colour, 0, 255).astype(np.uint8), (coverage[..., 0] * 255).astype(np.uint8)


# ---------- treatments ----------

def on_black(colour: np.ndarray, cover: np.ndarray) -> np.ndarray:
    return (colour * (cover[..., None] / 255.0)).astype(np.uint8)


def blurred(colour: np.ndarray, cover: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    size = int(sigma * 6) | 1
    soft = gaussian_blur(on_black(colour, cover), size, sigma).astype(float)
    alpha = gaussian_blur(cover, size, sigma)
    return np.clip(soft * 255 / np.maximum(alpha[..., None], 1), 0, 255).astype(np.uint8), alpha


def glowing(lines: np.ndarray, tint: tuple, sigma: float = 5) -> tuple[np.ndarray, np.ndarray]:
    """White-on-black lines as light of one colour with a faint halo."""
    lines = gaussian_blur(lines, 5, 0.8).astype(float) * 1.5
    halo = gaussian_blur(np.clip(lines, 0, 255).astype(np.uint8), int(sigma * 6) | 1, sigma)
    alpha = np.clip(lines + 1.3 * halo.astype(float), 0, 255)
    return np.broadcast_to(np.uint8(tint), (*lines.shape, 3)), alpha.astype(np.uint8)


def split(left: tuple, right: tuple, slant: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Left part of one picture, right part of the other."""
    h, w = left[1].shape
    y, x = np.mgrid[:h, :w]
    first = x < w / 2 - (y - h / 2) * slant
    return np.where(first[..., None], left[0], right[0]), np.where(first, left[1], right[1])


def salted(colour: np.ndarray, share: float = 0.16) -> np.ndarray:
    chance = np.random.default_rng(3).random((SIDE // 3, SIDE // 3)).repeat(3, 0).repeat(3, 1)
    out = colour.copy()
    out[chance < share / 2] = 15
    out[chance > 1 - share / 2] = 250
    return out


# ---------- the pictures of each group ----------

def histogram() -> dict:
    ring = render(torus(0.8, 0.36), (58, 24, 0), CORAL, SAND)
    flat = (ring[0] * 0.30 + 42).astype(np.uint8)  # little contrast
    dim = on_black(flat, ring[1])
    inside = ring[1] > 250
    strip = np.zeros_like(flat)
    strip[inside] = gamma_contrast(dim[inside][:, None, :], 1.0)[:, 0]
    strip[~inside] = ring[0][~inside]

    ball = render(sphere(1.05), (0, 0, 0), SAND, CORAL)
    solid = ball[1] > 0
    two = np.zeros((SIDE, SIDE), np.uint8)
    two[solid] = otsu_threshold(ball[0][solid][:, None, :]).reshape(solid.sum(), -1)[:, 0]
    levels = np.where(two[..., None] > 127, np.uint8(SAND), np.uint8((120, 44, 40)))

    # The ring's own histogram, as rounded bars.
    counts = np.histogram(ring[0][inside] @ [0.299, 0.587, 0.114], bins=28, range=(0, 256))[0].astype(float)
    counts = np.convolve(np.pad(counts, 1, "edge"), [0.25, 0.5, 0.25], "valid")
    w, h = 1120, 520
    bars = Image.new("L", (w, h))
    draw = ImageDraw.Draw(bars)
    for i, share in enumerate(np.sqrt(counts / counts.max())):
        draw.rounded_rectangle((i * 40 + 5, h - 24 - share * (h - 50), i * 40 + 34, h - 4), 14, fill=255)
    ramp = np.linspace(0, 1, w)[None, :, None]
    tint = np.broadcast_to(np.array((110, 36, 34)) * (1 - ramp) + np.array(SAND) * ramp, (h, w, 3))

    pill = render(capsule(0.62, 0.42), (30, 0, -38), CORAL, SAND)
    cube = render(box((0.72, 0.72, 0.72), 0.16), (28, 38, 6), SAND, CORAL)
    return {"bars": (tint.astype(np.uint8), np.asarray(bars)),
            "ring": split((flat, ring[1]), (strip, ring[1])),
            "ball": (levels, ball[1]),
            "pill": ((pill[0] * 0.45).astype(np.uint8), pill[1]),
            "cube": (cube[0], cube[1])}


def filtering() -> dict:
    ball = render(sphere(0.78), (0, 0, 0), AQUA, SKY)
    cube = render(box((0.6, 0.6, 0.6), 0.14), (30, 40, 8), SKY, AQUA)
    pill = render(capsule(0.45, 0.33), (20, 0, 42), AQUA, SKY)
    ring = render(torus(0.76, 0.32), (50, -28, 0), SKY, AQUA)
    gem = render(octahedron(1.05, 0.06), (18, 32, 8), AQUA, SKY)
    noisy = salted(ring[0])
    return {"ball": blurred(*ball, 22),
            "cube": blurred(*cube, 9),
            "pill": blurred(*pill, 15),
            "ring": split((noisy, ring[1]), (median_filter(noisy, 7), ring[1])),
            "gem": (unsharp_mask(gem[0], 1.5, 3.0), gem[1])}


def edges() -> dict:
    cube = render(box((0.72, 0.72, 0.72), 0.03), (30, 40, 6), LIME, MINT)
    gem = render(octahedron(1.2, 0.01), (16, 30, 8), MINT, LIME)
    ring = render(torus(0.8, 0.34), (56, 26, 0), LIME, MINT)
    ball = render(pebbles([(-0.42, 0.1, 0.55), (0.45, -0.1, 0.42)], 0.08), (0, 0, 20), MINT, LIME)
    outline = lambda shape: glowing(canny(on_black(*shape), 2.0, 6, 22), LIME)
    strength = sobel(on_black(*ring), 6.0)
    return {"cube": split(cube, outline(cube)),
            "gem": outline(gem),
            "ring": (np.broadcast_to(np.uint8(MINT), (SIDE, SIDE, 3)), strength if strength.ndim == 2 else strength[..., 0]),
            "ball": glowing(canny(on_black(*ball), 2.0, 10, 40), MINT)}


def segmentation() -> dict:
    rng = np.random.default_rng(12)
    spots: list[tuple[float, float, float]] = []
    while len(spots) < 13:  # pebbles that do not touch
        x, y, r = *rng.uniform(-1, 1, 2), rng.uniform(0.14, 0.32)
        if all(np.hypot(x - a, y - b) > r + c + 0.05 for a, b, c in spots) and max(abs(x), abs(y)) + r < 1.25:
            spots.append((x, y, r))
    heap = render(pebbles(spots, 0.02), (0, 0, 0), (235, 235, 235), (160, 160, 200))
    colours = label_components(heap[1], 8, 128, 50)
    light = heap[0].astype(float).mean(axis=2, keepdims=True) / 170
    ring = render(torus(0.78, 0.36), (52, 30, 0), VIOLET, PINK)
    ball = render(sphere(1.0), (0, 0, 0), PINK, VIOLET)
    blob = render(pebbles([(-0.5, 0.25, 0.4), (0.35, 0.4, 0.45), (0.1, -0.5, 0.42)], 0.16), (0, 0, 0), VIOLET, PINK)
    outline = morphology(blob[1], "gradient", "disc", 9)
    flat = lambda shape, k: (np.where(shape[1][..., None] > 0, kmeans_segmentation(on_black(*shape), k), 0), shape[1])
    return {"heap": (np.clip(colours * (0.35 + 0.75 * light), 0, 255).astype(np.uint8), heap[1]),
            "ring": flat(ring, 5),
            "ball": flat(ball, 4),
            "blob": (np.broadcast_to(np.uint8(PINK), (SIDE, SIDE, 3)), outline)}


def frequency() -> dict:
    y, x = np.mgrid[-1:1:SIDE * 1j, -1:1:SIDE * 1j]
    r = np.hypot(x, y)
    window = np.exp(-(r / 0.42) ** 2) * (r < 1)

    def packet(waves: float, angle: float) -> tuple[np.ndarray, np.ndarray]:
        along = x * np.cos(angle) + y * np.sin(angle)
        high = (0.5 + 0.5 * np.cos(along * waves * np.pi))[..., None]
        colour = np.array(BLUE) * (1 - high) * 0.5 + np.array(ICE) * high
        return colour.astype(np.uint8), (window * 255 * (0.25 + 0.75 * high[..., 0])).astype(np.uint8)

    # Rings on water, seen from the side.
    h, w = 620, 1240
    v, u = np.mgrid[0:1:h * 1j, -1:1:w * 1j]
    far = 1 / (0.24 + v)
    distance = np.hypot(u * far * 1.25, (far - 1.55) * 1.5)
    wave = np.cos(distance * 13) * np.exp(-distance * 0.55)
    slope = np.gradient(wave, axis=0) * 26
    shine = np.clip(0.42 + slope, 0, 1)[..., None]
    water = np.array((14, 30, 90)) * (1 - shine) + np.array(ICE) * shine
    fade = np.clip(1.15 - np.hypot(u, (v - 0.5) * 2) ** 2.2, 0, 1)

    gem = render(octahedron(1.15, 0.05), (18, 30, 8), ICE, BLUE)
    dark = on_black(*gem)
    low = fourier_filter(dark, "low", 5.0, 4.0)
    alpha = fourier_filter(gem[1], "low", 5.0, 4.0)
    detail = np.abs(fourier_filter(dark, "high", 9.0, 6.0).astype(float) - 128).max(axis=2) * 4
    return {"water": (water.astype(np.uint8), (fade * (0.25 + 0.75 * shine[..., 0]) * 255).astype(np.uint8)),
            "slow": packet(5, 0.5), "fast": packet(15, -0.7),
            "gem": split((np.clip(low * (255 / np.maximum(alpha, 1.0))[..., None], 0, 255).astype(np.uint8), alpha),
                         (np.broadcast_to(np.uint8(ICE), (SIDE, SIDE, 3)), np.clip(detail, 0, 255).astype(np.uint8)))}


def main() -> None:
    for group in (histogram, filtering, edges, segmentation, frequency):
        for name, (colour, alpha) in group().items():
            picture = Image.fromarray(np.dstack([colour, alpha]).astype(np.uint8), "RGBA")
            path = OUT / f"bg-{group.__name__}-{name}.webp"
            picture.save(path, quality=78, method=6)
            print(f"{path.name}: {path.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
