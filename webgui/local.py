"""What only the version with a server can do: work with files of this computer.

These requests reach the file system, so unlike the rest of the API they are
answered only when they come from the app's own page. See ``from_own_page``.
"""

from __future__ import annotations

import sys
from urllib.parse import urlsplit

from . import backups, user_images
from .api import Reply, RequestError, reply_json

# First part of the address after api/ -> who answers.
PARTS = {"files": user_images, "user-images": user_images, "backups": backups}
OWN_NAMES = ("localhost", "127.0.0.1", "::1")


def from_own_page(headers) -> bool:
    """Whether a request comes from this app's page, opened on this computer.

    The name in Host keeps out a site whose name was pointed at this computer.
    Its port may differ, as the page can be opened through a tunnel. The other
    headers keep out pages of other sites and of other local servers.
    """
    host = headers.get("Host") or ""
    try:
        if urlsplit(f"//{host}").hostname not in OWN_NAMES:
            return False
    except ValueError:
        return False
    return headers.get("Origin", f"http://{host}") == f"http://{host}" \
        and headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")


def is_local(target: str) -> bool:
    parts = urlsplit(target).path.strip("/").split("/")
    return parts[0] == "api" and len(parts) > 1 and (parts[1] in PARTS or parts[1] == "local")


def max_body(target: str) -> int:
    return getattr(PARTS.get(urlsplit(target).path.strip("/").split("/")[1]), "MAX_BODY_BYTES", 0)


def handle(method: str, target: str, headers, body: bytes = b"") -> Reply:
    """Answer one request below api/files, api/user-images, api/backups, or api/local."""
    try:
        if not from_own_page(headers):
            raise RequestError(403, "Only the app's own page on this computer may do this.")
        url = urlsplit(target)
        part, _, rest = url.path.strip("/").removeprefix("api/").partition("/")
        if part == "local":  # the page asks whether it may use the others
            return reply_json({"local": True})
        return PARTS[part].handle(method, part, rest, url.query, body)
    except RequestError as exc:
        return reply_json({"error": str(exc)}, exc.status)
    except Exception as exc:
        print(f"{target}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return reply_json({"error": f"{type(exc).__name__}: {exc}"}, 500)
