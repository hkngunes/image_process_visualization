"""Every text the page shows has to be in turkish.js. See static/language.js."""

import itertools
import json
import re
from html.parser import HTMLParser

import numpy as np
import pytest

from webgui.algorithms import ALGORITHMS
from webgui.algorithms.base import Choice
from webgui.api import HERE, Api, describe_state
from webgui.tracker import record, replay

STATIC = HERE / "static"
SAME_IN_ALL = {"Image Processes", "100%", "‹", "F10", "F11", "Shift+F10", "Shift+F11",
               "hkngunes", "hkngunes/image_process_visualization"}


def _load():
    code = (STATIC / "turkish.js").read_text(encoding="utf-8")
    twice = []

    def unique(pairs):
        twice.extend(k for k, n in {k: [p[0] for p in pairs].count(k) for k, _ in pairs}.items() if n > 1)
        return dict(pairs)

    tables = json.loads(code[code.index("{"):code.rindex("}") + 1], object_pairs_hook=unique)
    assert not twice
    return tables


TABLES = _load()


def _translated(text):
    """Whether ta() in language.js finds a translation for all of the text."""
    table = TABLES["algorithms"]
    if text in table:
        return True
    for key in (k for k in table if "{}" in k):
        match = re.fullmatch("(.+?)".join(map(re.escape, key.split("{}"))), text, re.S)
        if match and all(_translated(v) for v in match.groups() if re.search(r"[^\W\d_]{2}", v)):
            return True
    return False


@pytest.mark.parametrize("table", TABLES)
def test_placeholders(table):
    for text, translation in TABLES[table].items():
        used = re.findall(r"\{(\d*)\}", translation)
        places = list(range(text.count("{}")))
        assert (used == [""] * len(places)) or sorted(map(int, used)) == places, text


class _Texts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.found, self.tag = set(), None

    def handle_starttag(self, tag, attrs):
        self.tag = tag
        self.found |= {v for k, v in attrs if k in ("aria-label", "title", "alt", "data-empty", "placeholder") and v}

    def handle_data(self, data):
        if data.strip():
            self.found.add(data.strip())


def test_page():
    parser = _Texts()
    parser.feed((STATIC / "index.html").read_text(encoding="utf-8"))
    texts = parser.found - SAME_IN_ALL
    for file in STATIC.glob("*.js"):
        calls = re.findall(r'\bt\((?:"([^"]*)"|`([^`]*)`)\)', file.read_text(encoding="utf-8"))
        texts |= {plain or re.sub(r"\$\{[^}]*\}", "{}", filled) for plain, filled in calls}
    assert len(texts) > 50
    assert not texts - set(TABLES["page"])


def test_descriptions():
    texts = {group["title"] for group in Api().config()["groups"]}
    for alg in (a for group in Api().config()["groups"] for a in group["algorithms"]):
        texts |= {alg["title"], alg["summary"]}
        texts |= {i["label"] for i in alg["inputs"]} | {d["title"] for i in alg["inputs"] for d in i["demos"]}
        for p in alg["params"]:
            texts |= {p["label"], p["hint"]} | {label for _, label in p.get("options", ())}
    assert not {t for t in texts if not _translated(t) and re.search(r"[^\W\d_]{2}", t)}


@pytest.mark.parametrize("alg", ALGORITHMS.values(), ids=ALGORITHMS)
def test_tracker_texts(alg):
    """The first and last visit of every line, for each option, in colour and gray."""
    rng = np.random.default_rng(0)
    options = [[v for v, _ in p.options] if isinstance(p, Choice) else [p.default] for p in alg.params]
    missing = set()
    for shape, values in itertools.product([(24, 32, 3), (24, 32)], itertools.product(*options)):
        images = {}
        for i in alg.inputs:
            images[i.name] = rng.integers(0, 60, shape, dtype=np.uint8)
            images[i.name][6:18, 8:24] += 150
        params = dict(zip((p.name for p in alg.params), values))
        run = lambda: alg.run(images, params)
        trace = record(alg.source, run)
        places = list(zip(trace["lines"], trace["returns"]))
        steps = {places.index(p) for p in places} | {len(places) - 1 - places[::-1].index(p) for p in set(places)}
        for step in steps:
            state = replay(alg.source, run, step, lambda s: describe_state(alg, images, s))
            texts = {state["caption"], *(p["title"] for p in state["panels"])}
            texts |= {v["text"] for v in state["variables"] if "[" in v["type"]}
            missing |= {t for t in texts if re.search(r"[^\W\d_]{2}", t) and not _translated(t)}
    assert not missing


def test_scripts_share_no_names():
    """They share one scope, where a second function of the same name silently replaces the first."""
    names = [(name, file.name) for file in STATIC.glob("*.js") if file.name not in ("sw.js", "worker.js")
             for name in re.findall(r"^(?:async )?(?:function|const|let) (\w+)", file.read_text(encoding="utf-8"), re.M)]
    assert len(names) == len(dict(names))
