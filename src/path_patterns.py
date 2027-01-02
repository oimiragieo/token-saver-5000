"""Glob patterns for files in a directory tree.

``*`` and ``?`` match within one path segment and ``**`` matches any number of segments. A
pattern applies at any depth, so ``*.py`` matches ``src/app/main.py``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from fnmatch import fnmatch
from pathlib import Path

DEFAULT_EXCLUDES = (
    "**/node_modules/**",
    "**/__pycache__/**",
    "**/venv/**",
    "**/.venv/**",
    "**/.git/**",
)


def matches(path: str, pattern: str) -> bool:
    """Tell whether ``pattern`` matches the whole relative POSIX ``path``."""
    parts = [part for part in pattern.replace("\\", "/").split("/") if part not in ("", ".")]
    if not parts:
        return False
    parts.insert(0, "**")
    states = _skip_wildcards({0}, parts)
    for segment in path.split("/"):
        following = set()
        for state in states:
            if state == len(parts):
                continue
            if parts[state] == "**":
                following.add(state)
            elif fnmatch(segment, parts[state]):
                following.add(state + 1)
        states = _skip_wildcards(following, parts)
    return len(parts) in states


def _skip_wildcards(states: set[int], parts: Sequence[str]) -> set[int]:
    """Add the states that follow a ``**``, because it also matches no segment."""
    result = set(states)
    for state in states:
        while state < len(parts) and parts[state] == "**":
            state += 1
            result.add(state)
    return result


def find_files(
    root: Path, include: Iterable[str], exclude: Iterable[str]
) -> tuple[list[Path], int]:
    """Return the matching files in a stable order, and the number of excluded files.

    Excluded directories are not searched, and their files are not counted.
    """
    include, exclude = tuple(include), tuple(exclude)
    found = []
    excluded_count = 0
    for directory, subdirectories, names in os.walk(root):
        parent = Path(directory)
        base = parent.relative_to(root).as_posix()
        prefix = "" if base == "." else f"{base}/"

        def excluded(name: str, prefix: str = prefix) -> bool:
            return any(matches(prefix + name, pattern) for pattern in exclude)

        subdirectories[:] = [name for name in subdirectories if not excluded(name)]
        for name in names:
            path = parent / name
            if not any(matches(prefix + name, pattern) for pattern in include):
                continue
            if not path.is_file():
                continue
            if excluded(name):
                excluded_count += 1
            else:
                found.append(path)
    return sorted(found, key=Path.as_posix), excluded_count


def find_source_files(directory: str | Path, include: Iterable[str]) -> list[str]:
    """Return the sorted paths of the matching files in a directory.

    Hidden files, installed packages and the targets of linked directories are left out.
    """
    files, _ = find_files(Path(directory), include, (*DEFAULT_EXCLUDES, "**/.*"))
    return [str(path) for path in files]
