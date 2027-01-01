"""The user's own images: their paths are remembered, the files stay where they are."""

from __future__ import annotations

from .api import Reply, RequestError

MAX_BODY_BYTES = 30 * 1024 * 1024


def handle(method: str, part: str, rest: str, query: str, body: bytes) -> Reply:
    """Answer ``api/files/<rest>`` and ``api/user-images/<rest>``. See local.py."""
    raise RequestError(404, "Not found")
