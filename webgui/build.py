"""Builds the version that needs no server: a folder of static files.

    python -m webgui.build site

Python itself runs in the visitor's browser (Pyodide), on a phone as well.
The folder can be put on any web host, such as GitHub Pages.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

from PIL import Image

from .algorithms import ALGORITHMS
from .api import DEMOS, HERE, Api
from .lessons import HERE as LESSONS, LEVELS, picture, render, subjects

ROOT = HERE.parent
SERVER_ONLY = ("build.py", "server.py", "backdrops.py", "local.py",
               "data_folder.py", "user_images.py", "backups.py")
PACKAGES = ("webgui", "visualize", *ALGORITHMS)


def _save_small(data: bytes, path: Path, side: int) -> None:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((side, side), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=82)


def _bundle(path: Path) -> None:
    """The Python code and demo images, to be unpacked in the browser."""
    def add(file: Path) -> None:
        # Without the file's date, so that the same content gives the same bundle.
        entry = zipfile.ZipInfo(file.relative_to(ROOT).as_posix())
        bundle.writestr(entry, file.read_bytes(), zipfile.ZIP_DEFLATED)

    with zipfile.ZipFile(path, "w") as bundle:
        for package in PACKAGES:
            for file in sorted((ROOT / package).rglob("*.py")):
                if not file.name.startswith("test_") and file.name not in SERVER_ONLY \
                        and LESSONS not in file.parents:
                    add(file)
        for file in (*sorted((HERE / "pseudocode").glob("*.txt")), *DEMOS.values()):
            add(file)


def _write_service_worker(out: Path) -> None:
    """Tells sw.js which files to keep on the device, and their versions."""
    files = {
        file.relative_to(out).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(out.rglob("*")) if file.is_file() and file.name != "sw.js"
    }
    code = (HERE / "static" / "sw.js").read_text(encoding="utf-8")
    (out / "sw.js").write_text(f"const FILES = {json.dumps(files, indent=1)};\n\n{code}", encoding="utf-8")


def _write_lessons(out: Path) -> None:
    """The lessons with their pictures, so that reading needs no Python."""
    for id_ in subjects():
        folder = out / "lessons" / id_
        folder.mkdir(parents=True, exist_ok=True)

        def address(kind: str, value: str) -> str:
            img = Image.fromarray(picture(id_, kind, value))
            name = hashlib.sha256(img.tobytes() + str(img.size).encode()).hexdigest()[:12]
            # Small ones are shown enlarged, where lossy compression would be seen.
            img.save(folder / f"{name}.webp", quality=78, method=6, lossless=max(img.size) <= 128)
            return f"lessons/{id_}/{name}.webp"

        for level in LEVELS:
            (folder / f"{level}.html").write_text(render(id_, level, address), encoding="utf-8")


def build(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for file in (HERE / "static").iterdir():
        shutil.copy(file, out)
    page = (out / "index.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(page.replace("<html ", '<html data-python="browser" ', 1), encoding="utf-8")
    _bundle(out / "app.zip")

    # The home page has its pictures ready, so it opens without Python.
    api = Api()
    config = api.config()
    (out / "demo").mkdir(exist_ok=True)
    for group in config["groups"]:
        for alg in group["algorithms"]:
            for key in ("before", "after"):
                name = f"cards/{alg['id']}_{key}.jpg"
                _save_small(api.handle("GET", alg[key]).body, out / name, 640)
                alg[key] = name
            for demo in (d for i in alg["inputs"] for d in i["demos"]):
                file = DEMOS[demo["id"]]
                shutil.copy(file, out / "demo")
                _save_small(file.read_bytes(), out / f"thumbs/{file.stem}.jpg", 120)
                demo.update(src=f"demo/{file.name}", thumb=f"thumbs/{file.stem}.jpg")
    (out / "config.json").write_text(json.dumps(config), encoding="utf-8")
    _write_lessons(out)
    _write_service_worker(out)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m webgui.build", description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path, help="Folder to write, e.g. site")
    args = parser.parse_args()
    build(args.out)
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"Built {args.out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
