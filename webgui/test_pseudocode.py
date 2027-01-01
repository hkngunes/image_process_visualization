"""The pseudocode has to follow the real run. See pseudocode.py."""

import itertools
import json
import re

import numpy as np
import pytest

from webgui.algorithms import ALGORITHMS
from webgui.algorithms.base import Choice
from webgui.api import describe_state
from webgui.pseudocode import LANGUAGES, load
from webgui.tracker import record, replay

every_algorithm = pytest.mark.parametrize("alg", ALGORITHMS.values(), ids=ALGORITHMS)


def _runs(alg):
    """One run for each option and a few numbers, in colour and gray, on a small image."""
    rng = np.random.default_rng(0)
    values = {"classes": [2, 3], "strength": [0.5], "vote_threshold": [10]}
    choices = [[v for v, _ in p.options] if isinstance(p, Choice) else values.get(p.name, [p.default])
               for p in alg.params]
    for shape, chosen in itertools.product([(24, 32, 3), (24, 32)], itertools.product(*choices)):
        images = {}
        for i in alg.inputs:
            images[i.name] = rng.integers(0, 60, shape, dtype=np.uint8)
            images[i.name][6:18, 8:24] += 150
            images[i.name][6:12, 13:19] -= 150  # a U: its arms get two labels first
        params = dict(zip((p.name for p in alg.params), chosen))
        yield images, lambda images=images, params=params: alg.run(images, params)


@every_algorithm
def test_texts(alg):
    code = load(alg.id, alg.source)
    used = set()
    for line in code.lines:
        names = [sorted(set(re.findall(r"\{(\w+)\}", line.text[lang]))) for lang in LANGUAGES]
        assert names[0] == names[1], line.text
        used |= set(names[0])
        if line.text["en"]:
            assert line.text["en"] != line.text["tr"] or "←" in line.text["en"], "not translated"
    assert used == set(code.names), "every name is used, and every used one is a name"
    for lang in LANGUAGES:
        assert len({n[lang] for n in code.names.values()}) == len(code.names)
        assert all(n[lang].isidentifier() for n in code.names.values())
        shown = ["".join(t for _, t in line) for line in code.describe(lang)["lines"]]
        assert not any("{" in t for t in shown)


@every_algorithm
def test_follows_the_run(alg):
    """Every line is reached, and the variables a line sets have a value after it."""
    code = load(alg.id, alg.source)
    reached, seen, kept_promise = set(), set(), set()
    for images, run in _runs(alg):
        trace = record(alg.source, run)
        pseudo = code.steps(trace)
        steps, lines, depths = pseudo["steps"], pseudo["lines"], pseudo["depths"]
        reached |= set(lines)
        firsts = {n: lines.index(n) for n in set(lines)}
        lasts = {n: len(lines) - 1 - lines[::-1].index(n) for n in set(lines)}
        states = {}

        def variables(i):
            if i not in states:
                states[i] = replay(alg.source, run, steps[i], lambda s: describe_state(alg, images, s, "en"))
                json.dumps(states[i], allow_nan=False)
                assert states[i]["line"] == lines[i]
            return {v["name"] for v in states[i]["variables"]}

        for n, i in [*firsts.items(), *lasts.items()]:
            seen |= variables(i)
            loop = code.lines[n - 1].text["en"].startswith("for each")
            after = next((j for j in range(i + 1, len(lines)) if loop or depths[j] <= depths[i]), None)
            # At the very end the result is the return value.
            if after is not None and code.assigned(n) and (
                    after == len(lines) - 1 or set(code.assigned(n)) & variables(after)):
                kept_promise.add(n)
    assert reached == set(code.at.values()) | {code.end}
    assert {n for n in code.at.values() if code.assigned(n)} == kept_promise
    assert seen >= set(code.names), "a name without a value"
