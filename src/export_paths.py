"""Destinations for the files that MCP tools write on behalf of a caller.

A tool argument can be chosen by injected text, so exports may only create new files with the
expected extension inside one directory. They cannot replace or extend an existing file.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator

from .data_dir import data_path


def export_dir() -> Path:
    """Return the only directory for exports, set with ``GOTCONTEXT_EXPORT_DIR``."""
    configured = os.getenv("GOTCONTEXT_EXPORT_DIR")
    return (Path(configured).expanduser() if configured else data_path("exports")).resolve()


@contextmanager
def reserved_export_path(requested: str, suffix: str) -> Iterator[str]:
    """Create ``requested`` inside the export directory and yield its absolute path.

    The file is created exclusively before the caller writes to it, so an existing file or symbolic
    link is never followed. If the caller fails, the file is removed.

    Raises:
        ValueError: If the path has another extension, leaves the export directory or exists.
    """
    base = export_dir()
    # Compare the string itself, because Path("a.graphml/") drops the trailing slash.
    if not requested.lower().endswith(suffix) or Path(requested).suffix.lower() != suffix:
        raise ValueError(f"output_path must end with '{suffix}'")

    # An absolute ``requested`` replaces ``base`` and fails the check below.
    target = base / requested
    parent = target.parent.resolve()
    if parent != base and base not in parent.parents:
        raise ValueError(
            "output_path must stay inside the export directory\n"
            f"Tip: Use a relative name such as 'graph{suffix}'. "
            "To use a different directory, set GOTCONTEXT_EXPORT_DIR on the server."
        )

    parent.mkdir(parents=True, exist_ok=True)
    path = parent / target.name
    try:
        # On Windows an exclusive open may follow an existing dangling link.
        if path.is_symlink():
            raise FileExistsError(path)
        path.open("x").close()
    except FileExistsError:
        raise ValueError(f"output_path '{requested}' already exists. Choose another name") from None

    try:
        yield str(path)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
