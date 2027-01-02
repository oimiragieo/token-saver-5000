"""Replace files without leaving partial content after a failure.

The new content is written to a temporary file next to the target, which is then renamed to the
target. A reader sees either the old or the new content. An interrupted or failed write leaves the
old file unchanged.
"""

import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, BinaryIO
from collections.abc import Iterator

# Windows can refuse a rename while a reader has the target open.
_replace_lock = threading.Lock()


@contextmanager
def replacing(target: Path) -> Iterator[BinaryIO]:
    """Yield a binary file that replaces ``target`` if the block succeeds.

    Missing parent directories are created.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.stem, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            yield stream
        # A reader on Windows can block the rename for a short time. The lock is released between
        # the attempts, so that other files can be written during the wait.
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
    """Return the parsed content of a JSON file.

    On Windows, the rename lock is held only while the file is open, not during parsing.
    """
    with _replace_lock if os.name == "nt" else nullcontext():
        with open(target, encoding="utf-8") as stream:
            raw = stream.read()
    return json.loads(raw)


def write_json(target: Path, data: Any, **dump_options: Any) -> None:
    """Replace ``target`` with ``data`` as UTF-8 JSON."""
    with replacing(target) as stream:
        stream.write(json.dumps(data, **dump_options).encode("utf-8"))
