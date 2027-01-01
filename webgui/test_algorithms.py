"""Checks every algorithm in the GUI has to pass.

One algorithm only: ``pytest webgui/test_algorithms.py -k sobel``
"""

import itertools
import json
import time

import numpy as np
import pytest

from webgui.algorithms import ALGORITHMS, FAILED, GROUPS
from webgui.algorithms.base import Choice
from webgui.api import DEMO_TITLES, DEMOS, MAX_SIDE, decode_image, describe_state
from webgui.tracker import executable_lines, highlight, record, replay

MAX_STEPS = 6000    # keeps the timeline usable and stepping quick
MAX_SECONDS = 2.0   # one run on a demo image

every_algorithm = pytest.mark.parametrize("alg", ALGORITHMS.values(), ids=ALGORITHMS)


def _defaults(alg):
    return {p.name: p.default for p in alg.params}


def _demo(alg, index=0):
    return {i.name: decode_image(DEMOS[i.demos[index]])[0] for i in alg.inputs}


def _valid_output(out, images):
    assert isinstance(out, np.ndarray) and out.dtype == np.uint8
    assert out.ndim == 2 or (out.ndim == 3 and out.shape[2] == 3)
    assert out.shape[:2] == images["image"].shape[:2]


def test_demo_files():
    assert set(DEMOS) == set(DEMO_TITLES) == {f"demo_{n}" for n in range(1, len(DEMOS) + 1)}
    assert len({a.short for a in ALGORITHMS.values()}) == len(ALGORITHMS)


def test_all_algorithms_load():
    assert not FAILED


@every_algorithm
def test_description(alg):
    assert alg.summary and len(alg.summary) <= 80
    assert all(len(i.demos) == 3 and set(i.demos) <= set(DEMOS) for i in alg.inputs)
    assert alg.inputs[0].name == "image"
    assert 1 <= len(alg.params) <= 4 and all(p.hint for p in alg.params)
    short = [p.short for p in alg.params]
    assert alg.short.isidentifier() and all(s.isalpha() for s in short) and len(set(short)) == len(short)
    for p in alg.params:
        assert p.parse(str(p.default)) == p.default
    text = alg.source.read_text(encoding="utf-8").splitlines()
    assert ["".join(t for _, t in line) for line in highlight(alg.source)] == text
    json.dumps(alg.describe())


@every_algorithm
def test_demos_run_quickly_and_leave_the_input_alone(alg):
    for index in range(3):
        images = _demo(alg, index)
        before = {k: v.copy() for k, v in images.items()}
        start = time.process_time()
        out = alg.run(images, _defaults(alg))
        assert time.process_time() - start < MAX_SECONDS
        _valid_output(out, images)
        assert all(np.array_equal(images[k], before[k]) for k in images)
        np.testing.assert_array_equal(alg.run(images, _defaults(alg)), out)  # deterministic


@every_algorithm
def test_every_parameter_extreme(alg):
    rng = np.random.default_rng(0)
    images = {i.name: rng.integers(0, 256, (40, 56, 3), dtype=np.uint8) for i in alg.inputs}
    choices = [[v for v, _ in p.options] if isinstance(p, Choice) else [p.min, p.default, p.max]
               for p in alg.params]
    for values in itertools.product(*choices):
        _valid_output(alg.run(images, dict(zip(_defaults(alg), values))), images)


@every_algorithm
@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1, 3), (7, 5), (33, 20, 3)], ids=str)
@pytest.mark.parametrize("fill", ["random", "black", "white"])
def test_unusual_images(alg, shape, fill):
    make = {"random": lambda: np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8),
            "black": lambda: np.zeros(shape, np.uint8), "white": lambda: np.full(shape, 255, np.uint8)}
    images = {i.name: make[fill]() for i in alg.inputs}
    run = lambda: alg.run(images, _defaults(alg))
    _valid_output(run(), images)
    total = len(record(alg.source, run)["lines"])
    for step in {0, total // 3, total // 2, total - 1}:
        json.dumps(replay(alg.source, run, step, lambda s: describe_state(alg, images, s)), allow_nan=False)


@every_algorithm
def test_tracker(alg):
    images = _demo(alg)
    run = lambda: alg.run(images, _defaults(alg))
    trace = record(alg.source, run)
    total = len(trace["lines"])
    assert 15 <= total <= MAX_STEPS
    assert set(trace["lines"]) <= set(executable_lines(alg.source)), "comprehension or lambda steps?"
    size = images["image"].shape[:2]
    pictures = []
    for step in sorted({*range(0, total, max(1, total // 24)), total - 1}):
        view = replay(alg.source, run, step, lambda s: (alg.view(images, s), describe_state(alg, images, s)))
        json.dumps(view[1], allow_nan=False)
        picture = view[0].image
        assert picture.dtype == np.uint8 and picture.shape[:2] == size
        assert view[0].caption
        assert len(view[0].panels) <= 3
        pictures.append(picture.tobytes())
    assert len(set(pictures)) >= 3, "the picture should visibly change along the run"
    np.testing.assert_array_equal(view[0].image, run())


@every_algorithm
def test_large_upload(alg):
    """The biggest image the server accepts still gives an answer in time."""
    rng = np.random.default_rng(0)
    images = {i.name: rng.integers(0, 256, (MAX_SIDE, MAX_SIDE, 3), dtype=np.uint8) for i in alg.inputs}
    start = time.process_time()
    alg.run(images, _defaults(alg))
    assert time.process_time() - start < 10
