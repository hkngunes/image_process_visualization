"""Pseudocode for the tracker, tied to the real run.

``pseudocode/<id>.txt`` holds it in two parts:

    names
    _blur.k = shift | kayma            a variable of the source, and its name in
                                       English and Turkish. Without "_blur." it
                                       counts in every function. Variables that
                                       are not listed stay hidden.

    pseudocode
    for each {shift} of {weights}:     a line in English, {names} in English too
    ~ her {shift} için:                the same in Turkish
    @ _blur: for k in #2               the source line it stands for: function and
                                       start of the line, here the second such one

A line can stand for several source lines. ``@ return`` marks the end of the
run. Lines after that one are functions, which "step over" skips.

A pseudocode step is a step of the real run at one of these source lines, so all
values are those of the algorithm itself.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import FrameType
from typing import Any

LANGUAGES = ("en", "tr")
FOLDER = Path(__file__).resolve().parent / "pseudocode"

_KEYWORDS = {
    "en": r"^(?:for each|while|if|otherwise|return|stop)\b",
    "tr": r"^(?:her|eğer|değilse|dur)\b|(?:için|olduğu sürece|olmadığı sürece|ise|döndür)(?=:?$)|\biçin(?=[,:( ])",
}


@dataclass(frozen=True)
class Line:
    indent: int
    text: dict[str, str]  # by language, names as {name}


@dataclass(frozen=True)
class Pseudocode:
    lines: tuple[Line, ...]
    at: dict[int, int]            # source line -> number of the line here, from 1
    end: int                      # number of the line that returns the result
    shown: dict[str, str]         # "function.variable" or "variable" -> name
    names: dict[str, dict[str, str]]  # name -> the name in each language

    def steps(self, trace: dict[str, list[int]]) -> dict[str, list[int]]:
        """The steps of a run (see ``tracker.record``) at which a line here is reached."""
        found = [(i, self.at[line]) for i, (line, returns) in enumerate(zip(trace["lines"], trace["returns"]))
                 if line in self.at and not returns]
        found.append((len(trace["lines"]) - 1, self.end))
        # The indentation is the depth, so "step out" leaves a loop.
        return {"steps": [i for i, _ in found], "lines": [n for _, n in found],
                "depths": [self.lines[n - 1].indent + 100 * (n > self.end) for _, n in found],
                "returns": [0] * (len(found) - 1) + [1]}

    def variables(self, frames: list[FrameType], language: str) -> dict[str, tuple[str, Any]]:
        """Name here -> (name in the source, value). Inner functions win."""
        out: dict[str, tuple[str, Any]] = {}
        for frame in frames:
            for variable, value in frame.f_locals.items():
                name = self.shown.get(f"{frame.f_code.co_name}.{variable}", self.shown.get(variable))
                if name:
                    out[self.names[name][language]] = (variable, value)
        return out

    def assigned(self, number: int) -> list[str]:
        """The names a line sets: those before the arrow, or a loop's own."""
        text = self.lines[number - 1].text["en"]
        if text.startswith("for each"):
            text = re.split(r" (?:of|in|from|to) |:$", text)[0]
        elif "←" in text:
            # "{labels} of the {closer} pixels ←" sets labels only.
            text = re.split(r"\]? of ", text.split("←")[0])[0]
            text = re.sub(r"\[.*?\]", "", text)
        else:
            return []
        return re.findall(r"\{(\w+)\}", text)

    def describe(self, language: str) -> dict:
        """What the page needs to show it, in the form of ``Api._source``."""
        return {"lines": [self._pieces(line, language) for line in self.lines],
                "executable": sorted(set(self.at.values())),
                "assigns": {n: [self.names[name][language] for name in self.assigned(n)]
                            for n in set(self.at.values())}}

    def _pieces(self, line: Line, language: str) -> list[tuple[str, str]]:
        text = line.text[language]
        pieces = [("", "    " * line.indent)] if line.indent else []
        if text.startswith("#"):
            return [*pieces, ("com", text)]
        done = 0
        pattern = rf"\{{(?P<name>\w+)\}}|(?P<kw>{_KEYWORDS[language]})|(?P<num>\b\d+\b)"
        for match in re.finditer(pattern, text):
            if match["kw"] and "←" in text:  # "0 for each pixel" is not a loop
                continue
            if match.start() > done:
                pieces.append(("", text[done:match.start()]))
            shown = self.names[match["name"]][language] if match["name"] else match[0]
            pieces.append((match.lastgroup, shown))
            done = match.end()
        return [*pieces, ("", text[done:])] if text[done:] else pieces


def _find_line(source: Path, anchor: str) -> int:
    """The line number of ``function: start of the line #2``."""
    function, _, start = anchor.partition(": ")
    start, _, which = start.partition(" #")
    text = source.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == function:
            lines = enumerate(text.splitlines()[node.body[0].lineno - 1:node.end_lineno], node.body[0].lineno)
            found = [n for n, line in lines if line.strip().startswith(start.strip())]
            if len(found) >= int(which or 1):
                return found[int(which or 1) - 1]
    raise ValueError(f"{source.name} has no line {anchor!r}")


@cache
def load(id_: str, source: Path) -> Pseudocode:
    head, body = (FOLDER / f"{id_}.txt").read_text(encoding="utf-8").split("\npseudocode\n")
    shown, names = {}, {}
    for entry in head.splitlines()[1:]:
        if entry:
            variable, both = entry.split(" = ")
            texts = dict(zip(LANGUAGES, both.split(" | "), strict=True))
            shown[variable] = texts["en"]
            if names.setdefault(texts["en"], texts) != texts:
                raise ValueError(f"{id_}: {texts['en']} has two translations")

    lines: list[Line] = []
    at: dict[int, int] = {}
    end = 0
    for row in body.splitlines():
        text = row.strip()
        if text.startswith("~ "):
            lines[-1].text["tr"] = text[2:]
        elif text == "@ return":
            end = len(lines)
        elif text.startswith("@ "):
            at[_find_line(source, text[2:])] = len(lines)
        else:
            lines.append(Line((len(row) - len(text)) // 4, {"en": text, "tr": text}))
    return Pseudocode(tuple(lines), at, end, shown, names)
