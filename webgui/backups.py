"""Keeps backup files in the app's data folder. static/backup.js makes and reads them."""

from __future__ import annotations

from .api import Reply, RequestError

MAX_BODY_BYTES = 300 * 1024 * 1024


def handle(method: str, part: str, rest: str, query: str, body: bytes) -> Reply:
    """Answer ``api/backups/<rest>``. See local.py."""
    raise RequestError(404, "Not found")
