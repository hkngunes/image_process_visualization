"""The lab: algorithms applied to an image one after another.

The chain is the user's: any algorithms, in any order, each with its own
parameters. Every step works on the output of the one before. Instead of
single lines of code, the tracker of the lab shows the main stages of each
step (``Stages`` in ``algorithms/base.py``).
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .algorithms import ALGORITHMS, Algorithm
from .algorithms.base import Stage
from .tracker import watch

ID = "lab"
GROUP = "Lab"
TITLE = "Image Lab"
SUMMARY = "Apply algorithms one after another and watch the image change"
LESSON = "Introduction to Image Processing"
DEMOS = ("demo_5", "demo_2", "demo_7", "demo_4", "demo_8", "demo_10")
START = ("clahe", "gaussian_blur", "canny")  # the steps on opening
# Their parameters where the defaults, chosen to show one algorithm alone, are too strong in a chain.
START_PARAMS = {"gaussian_blur": {"size": 9, "sigma": 1.5}}
MAX_STEPS = 10
OUTPUTS_KEPT = 2 * MAX_STEPS


@dataclass(frozen=True)
class Step:
    alg: Algorithm
    params: dict
    images: dict[str, str]  # ids of the images it needs besides the one in the chain

    @property
    def key(self) -> str:
        return json.dumps([self.alg.id, self.params, self.images])


def start_steps() -> list[dict]:
    return [{"id": id_, "params": {p.name: p.default for p in ALGORITHMS[id_].params} | START_PARAMS.get(id_, {})}
            for id_ in START if id_ in ALGORITHMS]


def parse_steps(text: str) -> list[Step]:
    """Read ``[{"id": "canny", "params": {...}, "images": {...}}, ...]``.

    Missing parameters get their default. Raises ValueError with a text for the user.
    """
    try:
        items = json.loads(text)
    except (ValueError, RecursionError):
        items = None
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("The steps could not be read.")
    if len(items) > MAX_STEPS:
        raise ValueError(f"The lab can have up to {MAX_STEPS} steps.")
    steps = []
    for item in items:
        alg = ALGORITHMS.get(item["id"]) if isinstance(item.get("id"), str) else None
        params, images = item.get("params", {}), item.get("images", {})
        if alg is None or not isinstance(params, dict) or not isinstance(images, dict):
            raise ValueError("The steps could not be read.")
        steps.append(Step(alg, {p.name: p.parse(str(params.get(p.name, p.default))) for p in alg.params},
                          {i.name: str(images.get(i.name, i.demos[0])) for i in alg.inputs[1:]}))
    return steps


class Lab:
    """Runs chains. Keeps recent outputs, so that changing the last step does
    not compute the others again."""

    def __init__(self, get_image: Callable[[str], np.ndarray]) -> None:
        self._get_image = get_image
        self._outputs: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._stages: dict[tuple, list[Stage]] = {}  # of the chain shown last
        self._lock = threading.RLock()

    def run(self, image: str, steps: list[Step]) -> np.ndarray:
        """The image after all steps."""
        with self._lock:
            picture, key = self._get_image(image), (image,)
            for step in steps:
                key += (step.key,)
                if key not in self._outputs:
                    self._outputs[key] = step.alg.run(self._inputs(step, picture), step.params)
                picture = self._outputs[key]
                self._outputs.move_to_end(key)
                while len(self._outputs) > OUTPUTS_KEPT:
                    self._outputs.popitem(last=False)
            return picture

    def stages(self, image: str, steps: list[Step]) -> list[list[Stage]]:
        """The stages of every step."""
        with self._lock:
            found, key = {}, (image,)
            for n, step in enumerate(steps):
                key += (step.key,)
                found[key] = self._stages.get(key)
                if found[key] is None:
                    images = self._inputs(step, self.run(image, steps[:n]))
                    out, seen = watch(step.alg.source, lambda: step.alg.run(images, step.params), step.alg.stages.reads)
                    found[key] = step.alg.stages.make(images, step.params, seen, out)
            self._stages = found
            return list(found.values())

    def _inputs(self, step: Step, picture: np.ndarray) -> dict[str, np.ndarray]:
        others = {name: self._get_image(id_) for name, id_ in step.images.items()}
        return {step.alg.inputs[0].name: picture, **others}
