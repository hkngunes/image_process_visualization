"""Keeps backup files in the app's data folder. static/backup.js makes and reads them."""

from __future__ import annotations

import io
import os
import re
import secrets
import stat
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .api import Reply, RequestError, reply_json
from .data_folder import data_folder

MAX_BODY_BYTES = 300 * 1024 * 1024

# Names are made here and hold the time in UTC. Any other file in the folder is left alone.
NAME = re.compile(r"(backup|automatic)_([0-9]{8}_[0-9]{6})_[0-9a-f]{8}\.zip")
TIME = "%Y%m%d_%H%M%S"


def handle(method: str, part: str, rest: str, query: str, body: bytes) -> Reply:
    """Answer ``api/backups/<rest>``. See local.py."""
    if method == "GET" and not rest:
        return reply_json({"folder": str(_folder()), "backups": _list()})
    if method == "POST" and not rest:
        return reply_json(_save(body, automatic=query == "automatic=1"))
    if method == "GET":
        return Reply(_read(_find(rest)), "application/zip")
    if method == "DELETE" and rest:
        _find(rest).unlink(missing_ok=True)
        return reply_json({})
    raise RequestError(404, "Not found")


def _folder() -> Path:
    """Where the backups are. Not used if it is a link to somewhere else."""
    base = data_folder().resolve()
    folder = base / "backups"
    if folder.resolve() != folder:
        raise RequestError(403, "The folder of the backups is a link to another place.")
    return folder


def _describe(path: Path) -> dict | None:
    """What the page shows about a backup, or None if the file is none of ours."""
    match = NAME.fullmatch(path.name)
    try:
        info = path.lstat()
        if not match or not stat.S_ISREG(info.st_mode):
            return None
        time = datetime.strptime(match[2], TIME).replace(tzinfo=timezone.utc)
    except (OSError, ValueError):
        return None
    return {"name": path.name, "time": int(time.timestamp() * 1000), "size": info.st_size,
            "automatic": match[1] == "automatic"}


def _list() -> list[dict]:
    """The newest first."""
    folder = _folder()
    found = [_describe(path) for path in folder.iterdir()] if folder.is_dir() else []
    return sorted(filter(None, found), key=lambda b: (b["time"], b["name"]), reverse=True)


def _find(name: str) -> Path:
    # The pattern allows no separators, dots or percent signs, so it stays in the folder.
    path = _folder() / name if NAME.fullmatch(name) else None
    if path is None or not _describe(path):
        raise RequestError(404, "This backup is no longer there.")
    return path


def _read(path: Path) -> bytes:
    with open(os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)), "rb") as file:
        return file.read()


def _save(body: bytes, automatic: bool) -> dict:
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as file:
            file.getinfo("manifest.json")
    except Exception:  # zipfile raises various errors for damaged files
        raise RequestError(400, "This file is damaged or is not a backup.") from None
    folder = _folder()
    time = datetime.now(timezone.utc).strftime(TIME)
    path = folder / f"{'automatic' if automatic else 'backup'}_{time}_{secrets.token_hex(4)}.zip"
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Renamed when complete, so that there is never half a backup.
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".new-", delete=False) as new:
            try:
                new.write(body)
                new.flush()
                os.fsync(new.fileno())
                new.close()
                os.replace(new.name, path)
            except BaseException:
                new.close()
                Path(new.name).unlink(missing_ok=True)
                raise
    except OSError:
        raise RequestError(507, "The backup could not be written to the app's folder. Is the disk full?") from None
    return _describe(path)
