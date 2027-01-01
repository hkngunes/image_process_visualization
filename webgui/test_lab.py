"""The lab: chains of algorithms and the stages its tracker shows."""

import io
import itertools
import json
from urllib.parse import urlencode

import numpy as np
import pytest
from PIL import Image

from webgui import lab
from webgui.algorithms import ALGORITHMS
from webgui.algorithms.base import Choice
from webgui.api import Api, describe_panel
from webgui.test_language import _translated
from webgui.tracker import watch

every_algorithm = pytest.mark.parametrize("alg", ALGORITHMS.values(), ids=ALGORITHMS)


@pytest.fixture(scope="module")
def api():
    return Api()


def _ask(api, what, steps, image="demo_11", **query):
    steps = steps if isinstance(steps, str) else json.dumps(steps)
    return api.handle("GET", f"api/lab/{what}?{urlencode({'image': image, 'steps': steps, **query})}")


def _pixels(reply):
    assert reply.status == 200, reply.body
    return np.asarray(Image.open(io.BytesIO(reply.body)))


def _stages(alg, images, params):
    out, seen = watch(alg.source, lambda: alg.run(images, params), alg.stages.reads)
    return out, alg.stages.make(images, params, seen, out)


def test_steps_work_on_the_output_of_the_one_before(api):
    steps = [{"id": "gaussian_blur", "params": {"size": 9, "sigma": 2}}, {"id": "canny", "params": {"high": 20}},
             {"id": "morphology", "params": {"operation": "dilate", "size": 3}}]
    image = api.store.get("demo_11")
    for step in steps:
        alg = ALGORITHMS[step["id"]]
        image = alg.run({"image": image}, {p.name: step["params"].get(p.name, p.default) for p in alg.params})
    np.testing.assert_array_equal(_pixels(_ask(api, "run", steps)), image)
    assert not np.array_equal(_pixels(_ask(api, "run", steps[::-1])), image)


def test_every_pair_of_algorithms_fits_together(api):
    small = np.random.default_rng(0).integers(0, 256, (30, 44, 3), dtype=np.uint8)
    chain = lab.Lab(lambda id_: small)
    for a, b in itertools.product(ALGORITHMS, repeat=2):
        out = chain.run("x", lab.parse_steps(json.dumps([{"id": a}, {"id": b}])))
        assert out.dtype == np.uint8 and out.shape[:2] == (30, 44)


def test_no_steps_keep_the_input(api):
    np.testing.assert_array_equal(_pixels(_ask(api, "run", [])), api.store.get("demo_11"))
    assert [s["title"] for s in json.loads(_ask(api, "stages", []).body)["steps"]] == ["Input"]


def test_second_image(api):
    step = lambda target: [{"id": "histogram_matching", "images": {"target": target}}]
    assert not np.array_equal(_pixels(_ask(api, "run", step("demo_3"))), _pixels(_ask(api, "run", step("demo_5"))))
    assert _ask(api, "run", step("u123")).status == 404


def test_only_changed_steps_run_again(monkeypatch):
    ran = []
    for id_ in ("gaussian_blur", "canny"):
        alg = ALGORITHMS[id_]
        counted = lambda images, p, alg=alg: (ran.append(alg.id), alg.run(images, p))[1]
        monkeypatch.setitem(lab.ALGORITHMS, id_, type(alg)(**{**vars(alg), "run": counted}))
    api = Api()
    for high in (20, 30):
        _ask(api, "run", [{"id": "gaussian_blur"}, {"id": "canny", "params": {"high": high}}])
    assert ran == ["gaussian_blur", "canny", "canny"]


@pytest.mark.parametrize("steps", [
    "x", "{}", "[1]", "[" * 99999, '[{"id": "nothing"}]', '[{"id": ["canny"]}]', '[{"id": "canny", "params": 5}]',
    '[{"id": "canny", "images": 5}]', '[{"id": "canny", "params": {"high": "nan"}}]',
    '[{"id": "canny", "params": {"high": 1000}}]', '[{"id": "canny", "params": {"high": [1]}}]',
    json.dumps([{"id": "median_filter"}] * (lab.MAX_STEPS + 1)),
])
def test_bad_steps(api, steps):
    for what in ("run", "stages", "stage"):
        reply = _ask(api, what, steps)
        assert reply.status == 400 and json.loads(reply.body)["error"]


def test_tracker(api):
    steps = lab.start_steps()
    described = json.loads(_ask(api, "stages", steps).body)["steps"]
    assert [s["title"] for s in described] == ["Input", *(ALGORITHMS[s["id"]].title for s in steps)]
    assert [s["title"] for s in described[-1]["stages"]] == [
        "Gaussian blur", "Edge strength", "Non-maximum suppression", "High threshold", "Low threshold", "Edge tracking"]
    total = sum(len(s["stages"]) for s in described)
    last = json.loads(_ask(api, "stage", steps, number=total - 1).body)
    assert last["image"].startswith("data:image/png") and last["caption"]
    assert _ask(api, "stage", steps, number=total).status == _ask(api, "stage", steps, number=-1).status == 400
    assert _ask(api, "stage", steps, number="x").status == 400


@every_algorithm
def test_stages(alg):
    """For each option, in colour and gray, also for unusual images. The last stage is the output."""
    rng = np.random.default_rng(0)
    options = [[v for v, _ in p.options] if isinstance(p, Choice) else [p.default] for p in alg.params]
    extremes = [{p.name: p.default if isinstance(p, Choice) else getattr(p, end) for p in alg.params} for end in ("min", "max")]
    settings = [dict(zip((p.name for p in alg.params), values)) for values in itertools.product(*options)] + extremes
    missing = set()
    for shape, params in itertools.product([(40, 56, 3), (40, 56), (1, 1), (3, 2, 3)], settings):
        for flat in (False, True):
            images = {i.name: np.full(shape, 90, np.uint8) if flat else rng.integers(0, 256, shape, dtype=np.uint8)
                      for i in alg.inputs}
            out, stages = _stages(alg, images, params)
            np.testing.assert_array_equal(out, alg.run(images, params))
            np.testing.assert_array_equal(stages[-1].image, out)
            assert 1 <= len(stages) <= 6 and len({s.title for s in stages}) == len(stages)
            for stage in stages:
                assert stage.image.dtype == np.uint8 and stage.image.shape[:2] == shape[:2], stage.title
                assert len(stage.title) <= 30 and len(stage.text) <= 130
                json.dumps([describe_panel(p) for p in stage.panels], allow_nan=False)
                missing |= {t for t in (stage.title, stage.text, *(p.title for p in stage.panels)) if not _translated(t)}
    assert not missing


def test_texts_are_translated(api):
    texts = [lab.LESSON, "The image before the first step.", "The steps could not be read.",
             f"The lab can have up to {lab.MAX_STEPS} steps."]
    assert all(_translated(t) for t in texts)


def test_start(api):
    """The lab opens with a chain that works, and looks like an algorithm to the page."""
    info = next(a for g in api.config()["groups"] for a in g["algorithms"] if a["id"] == lab.ID)
    assert set(ALGORITHMS["canny"].describe()) <= set(info)
    assert api.handle("GET", info["after"]).status == 200
    assert lab.ID not in ALGORITHMS
    assert all(set(s["params"]) == {p.name for p in ALGORITHMS[s["id"]].params} for s in info["steps"])


@pytest.mark.parametrize("cutoff, counts_right", [(1, True), (4, False)])
def test_coins_of_the_lessons(api, cutoff, counts_right):
    """The lessons advanced and professional name these steps and settings."""
    picture = _pixels(_ask(api, "run", [
        {"id": "fourier_filter", "params": {"filter_type": "high", "cutoff": cutoff, "soft_edge": 2}},
        {"id": "gaussian_blur", "params": {"size": 13, "sigma": 2}}, {"id": "otsu_threshold"},
        {"id": "connected_components", "params": {"min_area": 300}}], image="demo_7"))
    colours = np.unique(picture.reshape(-1, 3), axis=0)
    assert (len(colours) - 1 == 24) == counts_right
