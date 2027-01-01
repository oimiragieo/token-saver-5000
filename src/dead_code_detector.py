"""Find Python files that no other file in a directory imports.

Imports are found with regular expressions, without parsing the code. Three kinds of imports are
missed: modules in ``from package import module``, all modules after the first one in
``import a, b``, and relative imports in subdirectories. Check a reported file before you delete it.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ENTRY_PATTERNS = [
    "main.py",
    "app.py",
    "server.py",
    "run.py",
    "manage.py",
    "wsgi.py",
    "asgi.py",
    "cli.py",
    "setup.py",
    "conftest.py",
    "__init__.py",
    "__main__.py",
]

DEFAULT_NEVER_DEAD_PATTERNS = [
    "test_",
    "tests/",
    "conftest",
    "__init__",
    "__main__",
    "setup.py",
    "manage.py",
    "migrations/",
]


@dataclass
class DeadCodeReport:
    total_files: int = 0
    dead_files: list[str] = field(default_factory=list)
    dead_file_count: int = 0
    live_files: list[str] = field(default_factory=list)
    live_file_count: int = 0
    tokens_saved: int = 0
    entry_points: list[str] = field(default_factory=list)


_TOKEN_ESTIMATOR = None


def _token_estimator():
    """Return a TokenEstimator that is created on first use.

    It loads the tiktoken encoding, which a scan without dead files does not need.
    """
    global _TOKEN_ESTIMATOR
    if _TOKEN_ESTIMATOR is None:
        from src.token_estimation import TokenEstimator

        _TOKEN_ESTIMATOR = TokenEstimator()
    return _TOKEN_ESTIMATOR


def _extract_imports(code: str) -> list[str]:
    """Return the names of the modules that Python code imports."""
    imports = []
    for m in re.finditer(r"^[ \t]*from\s+([\w.]+)\s+import", code, re.MULTILINE):
        imports.append(m.group(1))
    for m in re.finditer(r"^[ \t]*import\s+([\w.]+)", code, re.MULTILINE):
        imports.append(m.group(1))
    return imports


def _module_name_to_possible_files(module_name: str, directory: str) -> list[str]:
    """Return the paths at which a module could be stored in the directory."""
    parts = module_name.split(".")
    possibilities = []
    possibilities.append(os.path.join(directory, *parts) + ".py")
    possibilities.append(os.path.join(directory, *parts, "__init__.py"))
    if len(parts) > 0:
        possibilities.append(os.path.join(directory, parts[0] + ".py"))
    return possibilities


def _is_entry_point(file_path: str, entry_patterns: list[str]) -> bool:
    """Return whether the path of a file contains one of the entry point patterns."""
    name = os.path.basename(file_path)
    for pattern in entry_patterns:
        if name == pattern or pattern in file_path:
            return True
    return False


def _is_never_dead(file_path: str) -> bool:
    """Return whether tools use a file without importing it, such as a test."""
    name = os.path.basename(file_path)
    path_lower = file_path.replace("\\", "/").lower()
    for pattern in DEFAULT_NEVER_DEAD_PATTERNS:
        if pattern in name or pattern in path_lower:
            return True
    return False


def detect_dead_files(
    directory: str,
    files: list[str] | None = None,
    entry_patterns: list[str] | None = None,
) -> DeadCodeReport:
    """Find files that no other file imports.

    Entry points, tests and ``__init__.py`` files always count as live. A file also counts as live
    if only dead files import it.

    Args:
        directory: Root directory that module names are resolved against
        files: Files to examine (default: all ``.py`` files in the directory)
        entry_patterns: Parts of the paths of entry points (default: DEFAULT_ENTRY_PATTERNS)

    Returns:
        Report with the live and dead files and the number of tokens in the dead files
    """
    if entry_patterns is None:
        entry_patterns = DEFAULT_ENTRY_PATTERNS

    directory = str(Path(directory).resolve())

    if files is None:
        import glob

        files = sorted(glob.glob(os.path.join(directory, "**", "*.py"), recursive=True))

    if not files:
        return DeadCodeReport()

    report = DeadCodeReport(total_files=len(files))

    imported_by: dict[str, set[str]] = defaultdict(set)  # file -> set of files that import it
    file_contents: dict[str, str] = {}

    for fpath in files:
        try:
            content = Path(fpath).read_text(encoding="utf-8", errors="replace")
            file_contents[fpath] = content
        except OSError:
            continue

    # Resolve every file once. Resolving paths for each import would need a system call for every
    # pair of import and file, which is slow in large directories.
    resolved_targets: dict[str, str] = {}
    for target in files:
        try:
            resolved_targets.setdefault(str(Path(target).resolve()), target)
        except OSError:
            # Keep the original path of a broken link or a deleted file.
            resolved_targets.setdefault(target, target)

    for fpath in files:
        content = file_contents.get(fpath)
        if content is None:
            continue

        imports = _extract_imports(content)
        for module in imports:
            possible_files = _module_name_to_possible_files(module, directory)
            for possible in possible_files:
                try:
                    key = str(Path(possible).resolve()) if os.path.exists(possible) else possible
                except OSError:
                    key = possible
                target = resolved_targets.get(key)
                if target is not None:
                    imported_by[target].add(fpath)

    always_live: set[str] = set()
    for fpath in files:
        if _is_entry_point(fpath, entry_patterns) or _is_never_dead(fpath):
            always_live.add(fpath)
            report.entry_points.append(fpath)

    has_importers = {f for f, importers in imported_by.items() if importers}

    live = always_live | has_importers

    for fpath in files:
        if fpath in live:
            report.live_files.append(fpath)
        else:
            report.dead_files.append(fpath)
            # tokens_saved is part of the tool response, so use the same estimator as other tools.
            content = file_contents.get(fpath, "")
            report.tokens_saved += _token_estimator().count_tokens(content)

    report.dead_file_count = len(report.dead_files)
    report.live_file_count = len(report.live_files)

    return report
