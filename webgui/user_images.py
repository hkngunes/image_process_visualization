"""The user's own images: their paths are remembered, the files stay where they are.

``user_images.json`` in the app's folder holds the list, newest first. Only images
from a backup whose original is gone are kept as copies, in ``images/`` beside it,
named after their content. Nothing else is ever written or deleted.

    POST   api/files                {folder}   the folders and images in a folder
    GET    api/user-images          the list
    POST   api/user-images          {path}     remember a file
    GET    api/user-images/<key>    the file itself
    DELETE api/user-images/<key>    forget it
    POST   api/user-images/copies   keep the sent image as a copy
    POST   api/user-images/list     {images: [{name, path, added, copy, thumb}]}  replace the list
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import stat
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path

from PIL import Image

from .api import Reply, RequestError, TOO_LARGE, decode_image, reply_json
from .data_folder import data_folder

MAX_BODY_BYTES = 30 * 1024 * 1024
MAX_PIXELS = 150_000_000
MAX_IMAGES = 1000
MAX_LISTED = 2000     # files shown of one folder
THUMB_SIDE = 128
ORPHAN_SECONDS = 3600  # copies sent for a list that never came
FORMATS = ("JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF")
# The last ones cannot be read, but choosing one tells so, unlike a file that is not shown.
ENDINGS = (".jpg", ".jpeg", ".jfif", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".avif")
WINDOWS = sys.platform == "win32"

NO_IMAGE = "That file could not be read as an image."
NOT_SAVED = "The app's folder cannot be written to, or the disk is full."

KEY = re.compile(r"[pc][0-9a-f]{32}")  # p: a file at path, c: a copy
_lock = threading.Lock()


# --------------------------------------------------------------------------
# Files of this computer
# --------------------------------------------------------------------------

def _checked_path(path: object) -> str:
    """An absolute path of this computer. On Windows, ``\\\\server`` would contact another one."""
    if isinstance(path, str) and 0 < len(path) <= 4096 and "\0" not in path and os.path.isabs(path):
        path = os.path.abspath(path)
        if not WINDOWS or re.fullmatch(r"[A-Za-z]:\\[^:]*", path):
            return path
    raise RequestError(400, "This is not a path on this computer.")


def _read(path: str) -> tuple[bytes, list[int]]:
    """The content of a regular file, with its time and size to notice changes."""
    try:
        # Asked before opening too, as opening can already affect a device.
        if stat.S_ISREG(os.stat(path).st_mode):
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
            with open(os.open(path, flags), "rb") as file:
                info = os.fstat(file.fileno())
                if stat.S_ISREG(info.st_mode):
                    return file.read(MAX_BODY_BYTES + 1), [info.st_mtime_ns, info.st_size]
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise RequestError(404, "This file was moved or deleted.") from exc
    except OSError as exc:
        raise RequestError(403, "This file cannot be opened. You may not have permission.") from exc
    raise RequestError(400, NO_IMAGE)


def _check_image(data: bytes) -> str:
    """The MIME type. Whatever is not an image must never leave this module."""
    if len(data) > MAX_BODY_BYTES:
        raise RequestError(413, TOO_LARGE)
    too_many = RequestError(400, f"Images can have up to {MAX_PIXELS // 10**6} megapixels.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data), formats=FORMATS)
            size, mime = img.width * img.height, Image.MIME.get(img.format, "image/jpeg")
            img.verify()
    except Image.DecompressionBombError as exc:
        raise too_many from exc
    except Exception as exc:  # Pillow raises many types for bad files
        if data[4:8] == b"ftyp":
            raise RequestError(400, "HEIC and AVIF images cannot be read. Save it as JPEG or PNG first.") from exc
        raise RequestError(400, NO_IMAGE) from exc
    if size > MAX_PIXELS:
        raise too_many
    return mime


def _thumb(data: bytes) -> str:
    """A small picture for the list. Made once, so that later starts do not read the files."""
    try:
        img = Image.fromarray(decode_image(io.BytesIO(data))[0])
    except Exception as exc:
        raise RequestError(400, NO_IMAGE) from exc
    img.thumbnail((THUMB_SIDE, THUMB_SIDE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _is_hidden(entry: os.DirEntry) -> bool:
    if entry.name.startswith("."):
        return True
    if not (WINDOWS or sys.platform == "darwin"):
        return False
    info = entry.stat(follow_symlinks=False)
    return bool(getattr(info, "st_file_attributes", 0) & 2 or getattr(info, "st_flags", 0) & stat.UF_HIDDEN)


def _natural(entry: dict) -> list:
    """IMG_2 before IMG_10."""
    return [(0, int(part), "") if part.isdecimal() else (1, 0, part)
            for part in re.split(r"(\d+)", entry["name"].casefold()) if part]


def _list_folder(folder: object) -> dict:
    """``None`` is where the last image was chosen, and "" the drives of Windows."""
    if folder is None:
        for start in (_load()["folder"], str(Path.home())):
            try:
                return _list_folder(start or "missing")
            except RequestError:
                continue
        folder = "" if WINDOWS else "/"
    if folder == "" and WINDOWS:
        drives = [f"{letter}:\\" for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.isdir(f"{letter}:\\")]
        return {"folder": "", "parent": None, "folders": [{"name": d, "path": d} for d in drives], "images": [], "more": 0}
    folder = _checked_path(folder)
    folders, images = [], []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if _is_hidden(entry):
                        continue
                    if entry.is_dir():
                        folders.append({"name": entry.name, "path": entry.path})
                    elif entry.name.lower().endswith(ENDINGS) and entry.is_file():
                        images.append({"name": entry.name, "path": entry.path})
                except OSError:
                    continue
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise RequestError(404, "This folder does not exist any more.") from exc
    except OSError as exc:
        raise RequestError(403, "This folder cannot be opened. You may not have permission.") from exc
    parent = os.path.dirname(folder)
    if parent == folder:  # the top
        parent = "" if WINDOWS else None
    found = sorted(folders, key=_natural)[:MAX_LISTED], sorted(images, key=_natural)[:MAX_LISTED]
    return {"folder": folder, "parent": parent, "folders": found[0], "images": found[1],
            "more": len(folders) + len(images) - sum(map(len, found))}


# --------------------------------------------------------------------------
# The list
# --------------------------------------------------------------------------

def _list_file() -> Path:
    return data_folder() / "user_images.json"


def _copies() -> Path:
    return data_folder() / "images"


def _is_thumb(value: object) -> bool:
    return isinstance(value, str) and len(value) < 100_000 \
        and re.fullmatch(r"data:image/jpeg;base64,[A-Za-z0-9+/=]*", value) is not None


def _clean_entry(item: object) -> dict | None:
    """An entry as saved, or None if it is damaged."""
    if not isinstance(item, dict):
        return None
    key, name, path = item.get("key"), item.get("name"), item.get("path")
    if not (isinstance(key, str) and KEY.fullmatch(key) and isinstance(name, str) and isinstance(path, str)):
        return None
    if key[0] == "p":
        try:
            path = _checked_path(path)
        except RequestError:
            return None
    added = item.get("added")
    return {"key": key, "name": name, "kind": "path" if key[0] == "p" else "restored", "path": path,
            "added": added if type(added) is int else 0, "seen": item.get("seen"),
            "thumb": item["thumb"] if _is_thumb(item.get("thumb")) else ""}


def _load() -> dict:
    """The saved list. A damaged one counts as empty, an unreadable one is an error."""
    try:
        saved = json.loads(_list_file().read_bytes())
    except FileNotFoundError:
        return {"folder": None, "images": []}
    except OSError as exc:
        raise RequestError(500, "The list of your images cannot be read.") from exc
    except (ValueError, RecursionError):
        saved = None
    if not isinstance(saved, dict) or not isinstance(saved.get("images"), list):
        return {"folder": None, "images": [], "damaged": True}
    entries = {}
    for entry in filter(None, map(_clean_entry, saved["images"])):
        entries.setdefault(entry["key"], entry)
    try:
        folder = _checked_path(saved.get("folder"))
    except RequestError:
        folder = None
    return {"folder": folder, "images": list(entries.values())}


def _write(path: Path, data: bytes) -> None:
    """All of it or nothing: the old file stays until the new one is complete."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix="new-", dir=path.parent)
        try:
            with open(handle, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(name, path)
        except BaseException:
            os.unlink(name)
            raise
    except OSError as exc:
        raise RequestError(507, NOT_SAVED) from exc


def _save(old: dict, new: dict) -> None:
    """Replace the list, then delete the copies it no longer needs. Call it with the lock."""
    damaged = data_folder() / "user_images.damaged.json"
    if old.get("damaged"):  # someone may still want to look at it
        try:
            os.replace(_list_file(), damaged)
        except OSError as exc:
            raise RequestError(507, NOT_SAVED) from exc
    _write(_list_file(), json.dumps({"folder": new["folder"], "images": new["images"]}).encode())
    used = {e["key"] for e in new["images"]}
    dropped = {e["key"] for e in old["images"]} - used
    try:
        for file in list(_copies().iterdir()):
            if file.name in used or not (KEY.fullmatch(file.name) or file.name.startswith("new-")):
                continue
            # Others may belong to a list that is still to come, or to a damaged one.
            waiting = damaged.exists() or file.lstat().st_mtime > time.time() - ORPHAN_SECONDS
            if file.name in dropped or not waiting:
                file.unlink()
    except OSError:
        pass  # no copies, or they can go another time


def _file_of(entry: dict) -> str:
    return entry["path"] if entry["kind"] == "path" else str(_copies() / entry["key"])


def _describe(entry: dict) -> dict:
    return {**{k: entry[k] for k in ("key", "name", "kind", "path", "added", "thumb")},
            "available": os.path.isfile(_file_of(entry))}


def _path_entry(path: object, known: dict[str, dict], added: int) -> tuple[dict, bytes]:
    """The entry for a file, which must be a readable image."""
    path = _checked_path(path)
    key = "p" + hashlib.sha256(os.fsencode(os.path.normcase(os.path.realpath(path)))).hexdigest()[:32]
    data, seen = _read(path)
    _check_image(data)
    old = known.get(key)
    thumb = old["thumb"] if old and old["thumb"] and old["seen"] == seen else _thumb(data)
    return {"key": key, "name": os.path.basename(path), "kind": "path", "path": path,
            "added": added, "seen": seen, "thumb": thumb}, data


def _copy_key(data: bytes) -> str:
    return "c" + hashlib.sha256(data).hexdigest()[:32]


def _is_copy(key: object) -> bool:
    return isinstance(key, str) and KEY.fullmatch(key) is not None and key[0] == "c" and (_copies() / key).is_file()


def _by_key(saved: dict) -> dict[str, dict]:
    return {e["key"]: e for e in saved["images"]}


def _now() -> int:
    return int(time.time() * 1000)


def _add(path: object) -> dict:
    entry, data = _path_entry(path, _by_key(_load()), _now())
    same = {entry["key"], _copy_key(data)}
    with _lock:
        old = _load()
        others = [e for e in old["images"] if e["key"] not in same]
        if len(others) >= MAX_IMAGES:
            raise RequestError(400, f"The list is full ({MAX_IMAGES} images). Remove some first.")
        _save(old, {"folder": os.path.dirname(entry["path"]), "images": [entry, *others]})
    return _describe(entry)


def _open(key: str) -> Reply:
    entry = _by_key(_load()).get(key)
    if not entry:
        raise RequestError(404, "This image is no longer in the list.")
    data, seen = _read(_file_of(entry))
    mime = _check_image(data)
    if entry["kind"] == "path" and entry["seen"] != seen:  # edited since
        try:
            thumb = _thumb(data)
            with _lock:
                old = _load()
                images = [{**e, "seen": seen, "thumb": thumb} if e["key"] == key else e for e in old["images"]]
                _save(old, {**old, "images": images})
        except RequestError:
            pass  # only the small picture stays old
    return Reply(data, mime)


def _remove(key: str) -> None:
    with _lock:
        old = _load()
        _save(old, {**old, "images": [e for e in old["images"] if e["key"] != key]})


def _keep_copy(data: bytes) -> dict:
    _check_image(data)
    thumb, key = _thumb(data), _copy_key(data)
    with _lock:
        _write(_copies() / key, data)  # also when it exists, which makes it new again
    return {"copy": key, "thumb": thumb}


def _clean_name(name: object) -> str:
    """A name from a backup. It is only shown, never used as a path."""
    name = re.split(r"[\\/]", name)[-1] if isinstance(name, str) else ""
    return re.sub(r"[\x00-\x1f\x7f]", "", name)[:200] or "image"


def _replace(items: object) -> dict:
    """Use this list instead. Where neither the original nor a copy can be read,
    nothing changes and ``missing`` tells which copies have to be sent first."""
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise RequestError(400, "This request is not complete.")
    if len(items) > MAX_IMAGES:
        raise RequestError(400, f"The list can hold up to {MAX_IMAGES} images.")
    known, now = _by_key(_load()), _now()
    entries, missing = {}, []
    for n, item in enumerate(items):
        key, path, added = item.get("copy"), item.get("path"), item.get("added")
        if type(added) is not int or not 0 < added < 2**53:
            added = now - n
        try:
            entry = _path_entry(path, known, added)[0]
        except RequestError:
            if not _is_copy(key):
                missing.append(n)
                continue
            # The path stays known for a restore on the computer that has the original.
            entry = {"key": key, "name": _clean_name(item.get("name")), "kind": "restored",
                     "path": path if isinstance(path, str) and len(path) <= 4096 else "",
                     "added": added, "seen": None,
                     "thumb": item["thumb"] if _is_thumb(item.get("thumb")) else ""}
        entries.setdefault(entry["key"], entry)
    if not missing:
        with _lock:
            if not all(_is_copy(e["key"]) for e in entries.values() if e["kind"] == "restored"):
                raise RequestError(409, "The images changed meanwhile. Try again.")
            old = _load()
            _save(old, {**old, "images": list(entries.values())})
    return {"missing": missing}


def handle(method: str, part: str, rest: str, query: str, body: bytes) -> Reply:
    """Answer ``api/files/<rest>`` and ``api/user-images/<rest>``. See local.py."""
    def sent(name: str) -> object:
        try:
            return json.loads(body)[name]
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            raise RequestError(400, "This request is not complete.") from exc

    match method, part, rest:
        case "POST", "files", "":
            return reply_json(_list_folder(sent("folder")))
        case "GET", "user-images", "":
            return reply_json({"images": [_describe(e) for e in _load()["images"]]})
        case "POST", "user-images", "":
            return reply_json(_add(sent("path")))
        case "POST", "user-images", "copies":
            return reply_json(_keep_copy(body))
        case "POST", "user-images", "list":
            return reply_json(_replace(sent("images")))
        case "GET", "user-images", key if KEY.fullmatch(key):
            return _open(key)
        case "DELETE", "user-images", key if KEY.fullmatch(key):
            _remove(key)
            return reply_json({})
    raise RequestError(404, "Not found")
