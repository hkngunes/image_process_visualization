"""Where the version with a server keeps its own files."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def data_folder() -> Path:
    """The app never writes or deletes anything outside it. It may not exist yet."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "image-processes"
