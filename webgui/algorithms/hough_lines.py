"""Hough line detection in the GUI."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from hough_lines import hough_lines
from hough_lines.hough_lines import BAND_ROWS, SMOOTH_PASSES

from ..tracker import Snapshot
from .base import (Algorithm, ImageInput, Images, Param, Picture, Plot, Stage, Stages, View,
                   finished, scopes, to_uint8)

WAITING = (110, 110, 110)   # edge points that have not voted yet
VOTED = (255, 210, 60)
PANEL_WIDTH = 360           # about how wide the vote space is drawn


def _run_hough(images: Images, p: dict) -> np.ndarray:
    return hough_lines(images["image"], p["vote_threshold"], p["angle_step"], p["max_lines"])


def _vote_panels(votes: np.ndarray, peak: tuple[int, int] | None) -> tuple[Picture, Plot]:
    """The vote space, with a box around ``peak``, and its best cell per angle."""
    rows, cols = votes.shape
    # Join rows (keeping the highest count) and repeat columns for a handy shape.
    join = max(1, round(1.5 * rows / PANEL_WIDTH))
    repeat = max(1, PANEL_WIDTH // cols)
    small = np.maximum.reduceat(votes, np.arange(0, rows, join), axis=0)
    small = np.repeat(small, repeat, axis=1)
    # The square root keeps the faint curves of single points visible.
    picture = to_uint8(255 * np.sqrt(np.maximum(small, 0) / max(1, small.max())))

    tile = None
    if peak:
        h, w = picture.shape
        x, y = int(peak[1]) * repeat + repeat // 2, int(peak[0]) // join
        left, top = max(0, x - 7), max(0, y - 7)
        tile = (left, top, min(w, x + 8) - left, min(h, y + 8) - top)
    return (Picture("Vote space (angle → distance ↓)", picture, tile),
            Plot("Most votes at each angle", votes.max(axis=0), int(peak[1]) if peak else None))


def _view_edges(image: np.ndarray, active: dict) -> View:
    """The stages before the voting starts."""
    if "_smooth" in active:
        passes = active["_smooth"].get("_", 0)
        return View(to_uint8(active["_smooth"]["gray"]),
                    f"Smoothing to calm noise: pass {passes + 1} of {SMOOTH_PASSES}")
    stage = active.get("_find_edges")
    if stage is None:
        return View(image, "Nothing computed yet: still the input")
    if "strength" in stage:
        strength = stage["strength"]
        shown = to_uint8(strength * 255 / max(1.0, strength.max()))
        if "ridge" in stage:
            return View(np.where(stage["ridge"], shown, 0).astype(np.uint8),
                        "Edges thinned to one pixel, weak ones go next")
        return View(shown, "Edge strength: bright where the brightness changes fast")
    return View(to_uint8(stage.get("smooth", stage["gray"])), "Smoothed brightness, looking for edges")


def _view_voting(top: dict, collect: dict | None, snap: Snapshot) -> View:
    """Edge points light up once they have voted."""
    edges = top["edges"]
    height, width = edges.shape
    done = min(height, snap.completed["_vote"] * BAND_ROWS)
    picture = np.zeros((height, width, 3), np.uint8)
    picture[edges] = WAITING
    picture[:done][edges[:done]] = VOTED

    if collect is None or "votes" not in collect:
        return View(picture, f"{np.count_nonzero(edges)} edge points found, ready to vote")
    panels = _vote_panels(collect["votes"], None)
    if done == height:
        return View(picture, f"All {np.count_nonzero(edges)} edge points have voted", None, panels)
    tile = (0, done, width, min(BAND_ROWS, height - done))
    return View(picture, f"Edge points vote: {done} of {height} rows done", tile, panels)


def _view_lines(top: dict, snap: Snapshot) -> View:
    """Lines appear on the image, clearest first."""
    votes, picture = top["votes"], top["out"]
    drawn = snap.completed["_draw_line"]
    lines = f"{drawn} line{'' if drawn == 1 else 's'} drawn"
    if "best_votes" not in top:
        return View(picture, "Voting done, looking for the cell with the most votes", None,
                    _vote_panels(votes, None))

    # Variables of the previous round stay around, but its peak has been
    # emptied. So the peak is current only if it still holds the most votes.
    row, col = top["best_row"], top["best_col"]
    count = votes[row, col]
    peak = (row, col) if count == votes.max() else None
    panels = _vote_panels(votes, peak)

    if peak and drawn == top["found"]:
        if count < top["vote_threshold"]:
            return View(picture, f"{lines}. The best cell left has {count} votes, too few", None, panels)
        degrees = col * top["angle_step"]
        distance = row - votes.shape[0] // 2
        return View(picture, f"Line {drawn + 1}: {count} votes at angle {degrees:g}°, distance {distance}",
                    None, panels)

    on_line, x, y = top.get("on_line"), top["x"], top["y"]
    if drawn > top["found"] and on_line is not None and len(on_line) == len(x):
        height, width = picture.shape[:2]
        picture = picture.copy()
        picture[y[on_line] + height // 2, x[on_line] + width // 2] = VOTED
        return View(picture, f"{np.count_nonzero(on_line)} points on line {drawn} take their votes back",
                    None, panels)
    return View(picture, lines, None, panels)


def _view_hough(images: Images, snap: Snapshot) -> View:
    if finished(snap):
        return View(snap.value, "Finished: the final output")
    active = scopes(snap)
    top = active["hough_lines"]
    if "edges" not in top:
        return _view_edges(images["image"], active)
    if "out" not in top:
        # "votes" exists one step before "out" does.
        return _view_voting(top, active.get("_collect_votes", top), snap)
    return _view_lines(top, snap)


def _stages(images: Images, p: dict, seen: dict, out: np.ndarray) -> list[Stage]:
    edges, votes = seen["hough_lines"][0]["edges"], seen["_collect_votes"][0]["votes"]
    peak = np.unravel_index(np.argmax(votes), votes.shape) if votes.any() else None
    return [
        Stage("Find the edges", "Lines are made of edge points, so these are found first.", to_uint8(edges * 255)),
        Stage("Vote and draw", "Every edge point votes for all lines through it. The lines with the most votes are drawn.",
              out, _vote_panels(votes, peak))]


ALGORITHM = Algorithm(
    id="hough_lines",
    short="hough",
    title="Hough Lines",
    summary="Finds straight lines by letting edge points vote",
    source=Path(inspect.getfile(hough_lines)),
    inputs=(ImageInput("image", "Input", ("demo_13", "demo_14", "demo_11")),),
    params=(
        Param("vote_threshold", "Vote threshold", 10, 500, 5, 80,
              "Edge points a line needs. Lower finds shorter lines and more false ones.", short="vt"),
        Param("angle_step", "Angle step", 0.5, 10.0, 0.5, 1.0,
              "Degrees between the angles tried. Large steps miss lines or tilt them.", short="as"),
        Param("max_lines", "Maximum lines", 1, 50, 1, 12,
              "Stops after this many lines, clearest first.", short="max"),
    ),
    run=_run_hough,
    view=_view_hough,
    stages=Stages({"hough_lines": ("edges",), "_collect_votes": ("votes",)}, _stages),
)
