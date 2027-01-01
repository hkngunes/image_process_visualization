"""The lessons follow lessons/README.md."""

import re

import numpy as np
import pytest

from webgui.api import Api
from webgui.lessons import KINDS, LEVELS, parse, picture, subjects

CLASSES = {
    "p": {"lead", "formula"}, "ul": {"recap"}, "figure": {"row", "compare", "slides"}, "img": {"pixels"},
    "table": {"pixels", "plain", "data"}, "td": {"mark"}, "text": {"small", "mid", "end", "onhot", "onlight", "ondark", "hot", "cool"},
    **dict.fromkeys(("path", "line", "circle", "rect", "polyline", "polygon", "ellipse"),
                    {"line", "thin", "hotline", "coolline", "hot", "cool", "fill", "panel", "dash"}),
}
TAGS = {"article", "section", "h1", "h2", "h3", "li", "ol", "b", "i", "code", "var", "sub", "sup", "br", "aside",
        "details", "summary", "pre", "figcaption", "tr", "th", "svg", "g", "tspan", *CLASSES}
WORDS = {"intro": (300, 750), "advanced": (500, 1000), "professional": (650, 1250)}
SECTIONS = {"intro": (5, 7), "advanced": (6, 8), "professional": (6, 9)}
# The lessons of the lab are about the whole subject, so they are longer.
LAB_WORDS = {"intro": (1550, 2400), "advanced": (2200, 3300), "professional": (3050, 4800)}
LAB_SECTIONS = {"intro": (10, 13), "advanced": (11, 14), "professional": (14, 18)}
# Without lang they have to be the same in both languages.
NEUTRAL = {"formula", "pixels", "plain"}


@pytest.fixture(params=[(id_, level) for id_ in subjects() for level in LEVELS], ids="-".join)
def lesson(request):
    return (*request.param, parse(*request.param))


def _has_words(text):
    return bool(re.search(r"[^\W\d_]{3}", text or ""))


def _check_languages(node):
    """lang="en" is followed by the same kind of element with lang="tr", and no words are without one."""
    children = list(node)
    i = 0
    while i < len(children):
        child, lang = children[i], children[i].get("lang")
        assert not _has_words(child.tail), child.tail
        if lang:
            pair = children[i + 1] if i + 1 < len(children) else None
            assert lang == "en" and pair is not None and pair.get("lang") == "tr", "".join(child.itertext())
            assert pair.tag == child.tag and not _has_words(pair.tail)
            inside = [e for e in (*child.iter(), *pair.iter()) if e not in (child, pair)]
            assert not any(e.get("lang") for e in inside)
            i += 2
            continue
        i += 1
        if child.tag in ("pre", "code", "var") or child.get("class") in NEUTRAL:
            continue
        assert not _has_words(child.text), f"no lang: {child.text}"
        _check_languages(child)


def test_structure(lesson):
    id_, level, root = lesson
    assert root.tag == "article"
    sections = root.findall("section")
    low, high = (LAB_SECTIONS if id_ == "lab" else SECTIONS)[level]
    assert low <= len(sections) <= high
    assert all(s[0].tag == "h2" for s in sections)
    assert [e.tag for e in root][:4] == ["h1", "h1", "p", "p"] and len(root) == 4 + len(sections)
    assert 2 <= len(sections[-1].findall("details")) <= 3 and sections[-1].find("ul").get("class") == "recap"
    assert len(root.findall(".//aside")) <= 2
    for e in root.iter():
        assert e.tag in TAGS, e.tag
        assert set((e.get("class") or "").split()) <= CLASSES.get(e.tag, set()), (e.tag, e.get("class"))
        assert not {a for a in e.keys() if a == "style" or a.startswith("on") or a in ("id", "href", "src")}
    _check_languages(root)
    for lang in ("en", "tr"):
        text = " ".join("".join(e.itertext()) for e in root.iter() if e.get("lang") == lang)
        low, high = (LAB_WORDS if id_ == "lab" else WORDS)[level]
        assert low * (.75 if id_ == "lab" else .9) <= len(text.split()) <= high, (lang, len(text.split()))
        assert "—" not in text and "–" not in text


def test_figures(lesson):
    id_, _, root = lesson
    assert 2 <= len(root.findall(".//figure")) <= (14 if id_ == "lab" else 7)
    for figure in root.iter("figure"):
        assert figure.find("figcaption") is not None
        shapes = []
        for img in figure.iter("img"):
            kinds = [k for k in KINDS if img.get(f"data-{k}")]
            assert len(kinds) == 1 and img.get("alt", "").count(" | ") == 1
            pixels = picture(id_, kinds[0], img.get(f"data-{kinds[0]}"))
            assert pixels.dtype == np.uint8 and max(pixels.shape[:2]) <= 640
            assert pixels.ndim == 2 or pixels.shape[2] == 3
            shapes.append(pixels.shape[:2])
        kind = figure.get("class")
        if kind in ("compare", "slides"):
            assert len(set(shapes)) == 1 and (len(shapes) == 2 if kind == "compare" else 2 <= len(shapes) <= 6)
        if kind == "slides":
            assert all(img.get("data-label", "").count(" | ") == 1 for img in figure.iter("img"))
        if kind == "row":
            assert 2 <= len(shapes) <= 4
        for svg in figure.iter("svg"):
            assert svg.get("viewBox").startswith("0 0 360 ") and svg.get("aria-label").count(" | ") == 1
        for table in figure.iter("table"):
            assert table.get("class") and max(len(row) for row in table.iter("tr")) <= 9
            assert not table.findall(".//td//td") + table.findall(".//td//th"), "a cell inside a cell"


def test_served(lesson):
    id_, level, _ = lesson
    api = Api()
    page = api.handle("GET", f"lessons/{id_}/{level}.html")
    assert page.status == 200
    for src in re.findall(r'src="(lessons/[^"]+)"', page.body.decode()):
        assert api.handle("GET", src).mime == "image/png"


def test_unknown_lesson():
    assert Api().handle("GET", "lessons/canny/expert.html").status == 404
    assert Api().handle("GET", "lessons/nothing/intro.html").status == 404
