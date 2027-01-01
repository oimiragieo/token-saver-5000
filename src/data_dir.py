"""Location of the data directory that all stores use."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATA_DIR = ".semantic_modulator_data"


def data_path(*parts: str) -> Path:
    """Return a path inside ``GOTCONTEXT_DATA_DIR`` (default: below the working directory).

    The environment variable is read with every call, so it can be set after the import.
    """
    base = Path(os.getenv("GOTCONTEXT_DATA_DIR") or DEFAULT_DATA_DIR).expanduser()
    return base.joinpath(*parts)


def data_disk_path() -> Path:
    """Return an existing path on the disk that holds the data, for measuring free space."""
    path = data_path().absolute()
    while not path.exists():
        path = path.parent
    return path
