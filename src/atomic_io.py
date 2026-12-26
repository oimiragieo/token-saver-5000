"""Crash-safe replacement of state files.

The new content goes to a temporary file next to the target, which then takes the
target's place in one step. A reader sees the old file or the new one, never half of
one, and an interrupted or failed write leaves the old file as it was.
"""

import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Iterator

# Concurrent replacements of the same destination can fail with WinError 5.
# Only serialize the rename, never serialization or file I/O before it.
_replace_lock = threading.Lock()


@contextmanager
def replacing(target: Path) -> Iterator[BinaryIO]:
    """Yield a binary file that replaces ``target`` if the block succeeds."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.stem, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            yield stream
        with _replace_lock:
            os.replace(temporary, target)
    except BaseException:
        os.unlink(temporary)
        raise


def write_json(target: Path, data: Any, **dump_options: Any) -> None:
    """Replace ``target`` with ``data`` as UTF-8 JSON."""
    with replacing(target) as stream:
        stream.write(json.dumps(data, **dump_options).encode("utf-8"))
