"""Crash-safe replacement of state files.

The new content goes to a temporary file next to the target, which then takes the
target's place in one step. A reader sees the old file or the new one, never half of
one, and an interrupted or failed write leaves the old file as it was.
"""

import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, BinaryIO, Iterator

# Windows can deny a rename while a reader has the destination open.
_replace_lock = threading.Lock()


@contextmanager
def replacing(target: Path) -> Iterator[BinaryIO]:
    """Yield a binary file that replaces ``target`` if the block succeeds."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.stem, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            yield stream
        # Windows readers can briefly deny a rename. Release the lock between
        # attempts so an open destination never holds up unrelated writers.
        for attempt in range(7):
            try:
                with _replace_lock:
                    os.replace(temporary, target)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 6:
                    raise
                time.sleep(0.001 * 2**attempt)
    except BaseException:
        os.unlink(temporary)
        raise


def read_json(target: Path) -> Any:
    """Read one revision without holding the Windows rename lock during parsing."""
    with _replace_lock if os.name == "nt" else nullcontext():
        with open(target, encoding="utf-8") as stream:
            raw = stream.read()
    return json.loads(raw)


def write_json(target: Path, data: Any, **dump_options: Any) -> None:
    """Replace ``target`` with ``data`` as UTF-8 JSON."""
    with replacing(target) as stream:
        stream.write(json.dumps(data, **dump_options).encode("utf-8"))
