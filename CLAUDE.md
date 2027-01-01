# Image Processes

From-scratch image processes (NumPy + Pillow). Use `.venv/bin/python` / `.venv/bin/pytest`.

## Viewing images

To look at images (any folder) or an algorithm's result, don't read many files
one by one: build one sheet with the `visualize` package, then Read the PNG.

- Folder overview: `.venv/bin/python -m visualize grid <folder> [-r] [-o out.png]`
- Before/after: `.venv/bin/python -m visualize compare a.png b.png --diff --hist`
- Histogram matching: add `--apply histogram_matching --target t.png`
- Algorithm demo: `.venv/bin/python -m visualize compare in.png --apply clahe --hist`

Output defaults to `visualize/output/{grid,compare}.png` (gitignored).
Any GUI algorithm works with `--apply <id> --set name=value`.

## Web GUI

`.venv/bin/python -m webgui` serves http://localhost:8000 (standard library
server, plain JS in `webgui/static/`). The step-through view is called "Tracker"
(`webgui/tracker.py`). Each algorithm's `view` function reads variables of its
source file by name, so update it when renaming them. So does the pseudocode,
`webgui/pseudocode/<id>.txt` (format: `webgui/pseudocode.py`), whose lines point to
source lines: check with `.venv/bin/python -m pytest webgui/test_pseudocode.py -k <id>`.

Requests are answered in `webgui/api.py`; `server.py` only adds HTTP.
`python -m webgui.build site` builds the server-less version for phones, where
`static/worker.js` runs the same `api.py` in the browser (Pyodide) and `static/sw.js`
keeps all files on the device (same Pyodide address in both). So keep
everything the GUI needs importable with NumPy and Pillow alone. The phone
layout is the last part of `static/style.css` plus `arrange()` in `app.js`.

The home page is `static/home.js`: one full screen per group, moved by
`move()` while scrolling. A new group needs an entry in `BACKDROPS` there, with
pictures from `python -m webgui.backdrops`.

The lab (`webgui/lab.py`, `static/lab.js`) is the first card and applies a chain of algorithms. It is
not in `ALGORITHMS`: `config()` describes it like an algorithm, with `steps`, and the page asks `inLab()`.
Its tracker shows the few main stages of each algorithm, from `_stages` in `webgui/algorithms/<id>.py`, which
also reads variables of the source file by name. Its lessons are about image processing in general.
Check both with `.venv/bin/python -m pytest webgui/test_lab.py -k <id>`.

User images: `static/user-images.js` has two lists, paths on the server
(`webgui/user_images.py`, only if `onThisComputer()`) and handles or copies in
IndexedDB. Both can be in use at once. `user_images.py` must never send a file that
is not an image, nor write outside `data_folder()`.

Texts are written in English and translated in `static/turkish.js`: wrap page texts
in `t()` and texts from Python in `ta()` (`static/language.js`). `{}` stands for a
number or name. After changing any text run `.venv/bin/python -m pytest webgui/test_language.py`.
The settings page (`static/settings.js`) is pulled down from the top of the home page.

Backups (`static/backup.js`, `static/zip.js`) hold what matches `PERSONAL_KEYS`, plus the user's images.
A new kind of personal data needs an entry there and a check in `usableText`, as a backup may come from anyone.
Raise `BACKUP_FORMAT` only when older versions could not read new backups.

Requests that touch files of the computer are answered in `webgui/local.py`, only for the
app's own page (`from_own_page`), and need the server: the page asks with `onThisComputer()`.
They never write or delete outside `data_folder()`. `conftest.py` gives every test its own.

Demo images are `webgui/demo/demo_<number>.<png or jpg>`, with their titles in `DEMO_TITLES`
(`webgui/api.py`). `short` of an algorithm and its parameters goes into the names of saved images.

Lessons are `webgui/lessons/<id>/<level>.html`, both languages in one file, shown by
`static/lesson.js`. Read `webgui/lessons/README.md` before writing one, and check it with
`.venv/bin/python -m pytest webgui/test_lessons.py -k <id>-`. Changing an algorithm or its
parameters can make its lessons wrong.

Every colour is a variable, set for the dark and the light theme at the top of
`static/style.css` (the lessons' own in `#lesson`). `--now` is for text and lines, `--now-fill`
for grounds; `--surround` is around images. `static/theme.js` picks the theme.

New algorithm: `<id>/` (self-contained source, tests, README, `__main__.py` for `python -m <id>`) plus
`webgui/algorithms/<id>.py`, `webgui/pseudocode/<id>.txt` and three lessons, and its id in `GROUPS` in
`webgui/algorithms/__init__.py`. Loop over rows, levels or iterations, not
pixels: the tracker allows 6000 steps. Check it with
`.venv/bin/pytest webgui/test_algorithms.py -k <id>`.
