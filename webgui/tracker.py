"""Step through an algorithm's real source code.

``record`` runs the algorithm once under ``sys.settrace`` and lists every
line it executes. ``replay`` runs it again and stops at one of those steps to
read the live variables. The algorithms are deterministic, so a step number
always means the same moment. That lets the GUI step backwards or jump
anywhere without keeping a paused program alive between requests.
"""

from __future__ import annotations

import ast
import io
import keyword
import sys
import tokenize
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import CodeType, FrameType
from typing import Any, Callable


@dataclass
class Snapshot:
    """The program state at one step."""

    kind: str                  # "line" (about to run) or "return"
    frames: list[FrameType]    # outermost call first
    value: Any                 # return value when kind == "return"
    completed: Counter         # finished calls so far, by function name


class _Stop(BaseException):
    """Unwinds the algorithm once the requested step has been captured."""


def _trace(source: Path, call: Callable[[], Any], on_step: Callable[[Snapshot], None]) -> None:
    """Run ``call``, reporting each line and return inside ``source``."""
    filename = str(source)
    frames: list[FrameType] = []
    completed: Counter = Counter()

    def local(frame, event, arg):
        if event in ("line", "return"):
            on_step(Snapshot(event, frames, arg, completed))
        if event == "return":
            completed[frames.pop().f_code.co_name] += 1
        return local

    def enter(frame, event, arg):
        if frame.f_code.co_filename != filename:
            return None
        frames.append(frame)
        return local

    previous = sys.gettrace()
    sys.settrace(enter)
    try:
        call()
    finally:
        sys.settrace(previous)


def record(source: Path, call: Callable[[], Any]) -> dict[str, list]:
    """List every step as parallel arrays: line, depth, is-return."""
    lines: list[int] = []
    depths: list[int] = []
    returns: list[int] = []

    def on_step(s: Snapshot) -> None:
        lines.append(s.frames[-1].f_lineno)
        depths.append(len(s.frames))
        returns.append(int(s.kind == "return"))

    _trace(source, call, on_step)
    return {"lines": lines, "depths": depths, "returns": returns}


def replay(source: Path, call: Callable[[], Any], step: int,
           inspect: Callable[[Snapshot], Any]) -> Any:
    """Run up to ``step`` and return ``inspect(snapshot)`` from that moment."""
    count = 0
    result = None

    def on_step(s: Snapshot) -> None:
        nonlocal count, result
        if count == step:
            result = inspect(s)
            raise _Stop
        count += 1

    try:
        _trace(source, call, on_step)
    except _Stop:
        return result
    raise IndexError(f"step {step} is outside the run (0-{count - 1})")


def watch(source: Path, call: Callable[[], Any], wanted: dict[str, tuple[str, ...]]) -> tuple[Any, dict[str, list[dict]]]:
    """Run ``call`` and keep copies of some variables of the functions in ``source``.

    ``wanted`` maps a function to names of its variables. Returns the result,
    and for each function one dict per call, with the values as it returned.
    """
    filename = str(source)
    seen: dict[str, list[dict]] = {name: [] for name in wanted}

    def local(frame, event, arg):
        if event == "return":
            values = frame.f_locals
            seen[frame.f_code.co_name].append({
                name: values[name].copy() if hasattr(values[name], "copy") else values[name]
                for name in wanted[frame.f_code.co_name] if name in values})
        return local

    def enter(frame, event, arg):
        if frame.f_code.co_filename != filename or frame.f_code.co_name not in wanted:
            return None
        frame.f_trace_lines = False  # only the end matters, so this costs almost no time
        return local

    previous = sys.gettrace()
    sys.settrace(enter)
    try:
        return call(), seen
    finally:
        sys.settrace(previous)


def executable_lines(source: Path) -> list[int]:
    """Lines inside functions that can hold a breakpoint."""
    found: set[int] = set()

    def visit(code: CodeType) -> None:
        for const in code.co_consts:
            if isinstance(const, CodeType):
                found.update(n for _, _, n in const.co_lines()
                             if n and n != const.co_firstlineno)
                visit(const)

    visit(compile(source.read_text(encoding="utf-8"), str(source), "exec"))
    return sorted(found)


def assigned_names(source: Path) -> dict[int, list[str]]:
    """Map each line to the variables its statement sets or modifies."""
    found: dict[int, list[str]] = {}

    def names(target: ast.expr) -> list[str]:
        if isinstance(target, (ast.Tuple, ast.List)):
            return [n for item in target.elts for n in names(item)]
        while isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
            target = target.value  # luts[i, j] = ... modifies luts
        return [target.id] if isinstance(target, ast.Name) else []

    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign):
            targets, last = node.targets, node.end_lineno
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets, last = [node.target], node.end_lineno
        elif isinstance(node, ast.For):
            targets, last = [node.target], node.iter.end_lineno
        else:
            continue
        for line in range(node.lineno, last + 1):
            found.setdefault(line, []).extend(n for t in targets for n in names(t))
    return found


def highlight(source: Path) -> list[list[tuple[str, str]]]:
    """Split the source into lines of ``(css_class, text)`` pieces."""
    text = source.read_text(encoding="utf-8")
    lines = text.splitlines()
    out: list[list[tuple[str, str]]] = [[] for _ in lines]
    done = [0] * len(lines)  # columns already emitted, per line

    def emit(row: int, start: int, end: int, cls: str) -> None:
        if start > done[row]:
            out[row].append(("", lines[row][done[row]:start]))
        if end > start:
            out[row].append((cls, lines[row][start:end]))
        done[row] = max(done[row], end)

    previous = ""
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        cls = {tokenize.COMMENT: "com", tokenize.STRING: "str", tokenize.NUMBER: "num"}.get(tok.type)
        if tok.type == tokenize.NAME:
            if keyword.iskeyword(tok.string):
                cls = "kw"
            elif previous in ("def", "class"):
                cls = "fn"
            else:
                cls = "name"
            previous = tok.string
        if cls is None:
            continue
        (r0, c0), (r1, c1) = tok.start, tok.end
        for row in range(r0 - 1, r1):
            emit(row, c0 if row == r0 - 1 else 0, c1 if row == r1 - 1 else len(lines[row]), cls)
    for row, line in enumerate(lines):
        emit(row, len(line), len(line), "")
    return out
