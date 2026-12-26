"""Where the engine keeps its state: one directory shared by every store."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATA_DIR = ".semantic_modulator_data"


def data_path(*parts: str) -> Path:
    """Return a path inside ``GOTCONTEXT_DATA_DIR`` (default: below the working directory).

    Read on every call, not at import, so the setting applies however the engine is started.
    """
    base = Path(os.getenv("GOTCONTEXT_DATA_DIR") or DEFAULT_DATA_DIR).expanduser()
    return base.joinpath(*parts)


def data_disk_path() -> Path:
    """Return an existing path on the disk that holds the data, for measuring free space."""
    path = data_path().absolute()
    while not path.exists():
        path = path.parent
    return path
