"""Confined destinations for files that MCP tools write on a caller's behalf.

A tool argument can be chosen by injected text, so exports may only create new files with the
expected extension inside one directory. They can never replace or append to anything.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .data_dir import data_path


def export_dir() -> Path:
    """Return the only directory exports may be written to (``GOTCONTEXT_EXPORT_DIR``)."""
    return Path(os.getenv("GOTCONTEXT_EXPORT_DIR") or data_path("exports")).resolve()


@contextmanager
def reserved_export_path(requested: str, suffix: str) -> Iterator[str]:
    """Create ``requested`` inside the export directory and yield its absolute path.

    The file is created exclusively before the caller writes to it, so an existing file or
    symlink is never followed. If the caller fails, the empty reservation is removed.

    Raises:
        ValueError: If the path has another extension, leaves the export directory, or exists.
    """
    base = export_dir()
    # Compare the raw string: Path("a.graphml/") would quietly drop the trailing slash.
    if not requested.lower().endswith(suffix) or Path(requested).suffix.lower() != suffix:
        raise ValueError(f"output_path must end with '{suffix}'")

    target = base / requested  # an absolute ``requested`` replaces base and fails the check below
    parent = target.parent.resolve()
    if parent != base and base not in parent.parents:
        raise ValueError(
            "output_path must stay inside the export directory\n"
            f"Tip: Use a relative name such as 'graph{suffix}'. "
            "Set GOTCONTEXT_EXPORT_DIR on the server to export somewhere else."
        )

    parent.mkdir(parents=True, exist_ok=True)
    path = parent / target.name
    try:
        # On Windows an exclusive open may follow an existing dangling link.
        if path.is_symlink():
            raise FileExistsError(path)
        path.open("x").close()
    except FileExistsError:
        raise ValueError(f"output_path '{requested}' already exists; choose another name") from None

    try:
        yield str(path)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
