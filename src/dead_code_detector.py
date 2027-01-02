"""Find Python files that no other file in a directory imports.

Imports that are computed at run time, such as calls of ``importlib.import_module``, are not found.
Check a reported file before you delete it.
"""

from __future__ import annotations

import ast
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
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

# Files that tools use without importing them. The patterns follow the rules of fnmatch.
NEVER_DEAD_FILE_NAMES = (
    "test_*.py",
    "*_test.py",
    "conftest.py",
    "__init__.py",
    "__main__.py",
    "setup.py",
    "manage.py",
)
NEVER_DEAD_DIRECTORIES = ("tests", "*_tests", "migrations")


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


def _extract_imports(code: str, package: tuple[str, ...] = ()) -> set[str]:
    """Return the names of the modules that Python code can import.

    Args:
        code: Source code. If it cannot be parsed, the imports are found with regular expressions.
        package: Names of the directories from the root to the file, which relative imports need
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError, MemoryError, ValueError):
        return _extract_imports_from_text(code)

    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > len(package) + 1:
                continue  # The import leaves the directory.
            base = list(package[: len(package) - node.level + 1]) if node.level else []
            base += node.module.split(".") if node.module else []
            if base:
                modules.add(".".join(base))
            # An imported name can be a module of the package.
            modules.update(".".join([*base, alias.name]) for alias in node.names)
    return modules


def _extract_imports_from_text(code: str) -> set[str]:
    """Return the modules in the import statements of code that cannot be parsed."""
    modules: set[str] = set()
    for match in re.finditer(r"^[ \t]*from\s+([\w.]+)\s+import\s+([\w, \t]+)", code, re.MULTILINE):
        modules.add(match[1])
        names = (name.split()[0] for name in match[2].split(",") if name.strip())
        modules.update(f"{match[1]}.{name}" for name in names)
    for match in re.finditer(r"^[ \t]*import\s+([\w.]+)", code, re.MULTILINE):
        modules.add(match[1])
    return modules


def _module_name_to_possible_files(module_name: str, directory: str) -> list[str]:
    """Return the paths at which a module could be stored in the directory."""
    path = os.path.join(directory, *module_name.split("."))
    return [path + ".py", os.path.join(path, "__init__.py")]


def _find_module(module: str, roots: set[str], targets: dict[str, str]) -> set[str]:
    """Return the examined files that a module name can mean.

    Args:
        module: Name with dots
        roots: Directories in which the top-level name can be
        targets: Examined files by their resolved path
    """
    found: set[str] = set()
    for root in roots:
        for possible in _module_name_to_possible_files(module, root):
            if possible not in targets:
                try:
                    if not os.path.exists(possible):
                        continue
                    possible = str(Path(possible).resolve())
                except OSError:
                    continue
            if possible in targets:
                found.add(targets[possible])
    return found


def _is_package(folder: Path) -> bool:
    return (folder / "__init__.py").is_file()


def _above_package(folder: Path) -> Path:
    """Return the directory that contains the top-level package of a folder.

    This is the folder itself if it is not a package.
    """
    while _is_package(folder) and folder != folder.parent:
        folder = folder.parent
    return folder


def _import_roots(folder: Path, directory: Path) -> set[str]:
    """Return the directories from which a file in a folder can import top-level modules.

    These are the directory of the scan, the directory above its package, and the folders around
    the file that are not packages, such as ``src``.
    """
    roots = {str(directory), str(_above_package(directory))}
    while folder != directory and directory in folder.parents:
        if not _is_package(folder):
            roots.add(str(folder))
        folder = folder.parent
    return roots


def _is_entry_point(file_path: str, entry_patterns: list[str]) -> bool:
    """Return whether the last parts of a path are one of the entry point patterns."""
    path = "/" + file_path.replace("\\", "/")
    return any(path.endswith("/" + pattern) for pattern in entry_patterns)


def _is_never_dead(file_path: str) -> bool:
    """Return whether tools use a file without importing it, such as a test."""
    *directories, name = file_path.replace("\\", "/").lower().split("/")
    return any(fnmatchcase(name, pattern) for pattern in NEVER_DEAD_FILE_NAMES) or any(
        fnmatchcase(part, pattern) for part in directories for pattern in NEVER_DEAD_DIRECTORIES
    )


def detect_dead_files(
    directory: str,
    files: list[str] | None = None,
    entry_patterns: list[str] | None = None,
) -> DeadCodeReport:
    """Find files that no other file imports.

    Entry points, tests and ``__init__.py`` files always count as live. A file also counts as live
    if only dead files import it.

    Args:
        directory: Directory of the project or package
        files: Files to examine (default: all ``.py`` files in the directory)
        entry_patterns: Names of entry points, such as ``main.py`` or ``app/main.py`` (default:
            DEFAULT_ENTRY_PATTERNS)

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
    for fpath in files:
        try:
            resolved_targets.setdefault(str(Path(fpath).resolve()), fpath)
        except OSError:
            # Keep the original path of a broken link or a deleted file.
            resolved_targets.setdefault(fpath, fpath)

    folders = {Path(path).parent for path in resolved_targets}
    roots_by_folder = {folder: _import_roots(folder, Path(directory)) for folder in folders}
    package_roots = {str(_above_package(folder)) for folder in folders if _is_package(folder)}

    for resolved, fpath in resolved_targets.items():
        source = file_contents.get(fpath)
        if source is None:
            continue

        folder = Path(resolved).parent
        try:
            package = folder.relative_to(directory).parts
        except ValueError:  # The file is outside the directory.
            package = ()
        for module in _extract_imports(source, package):
            # A file in another directory, such as a script, can import every package.
            found = _find_module(module, roots_by_folder[folder], resolved_targets) or _find_module(
                module, package_roots, resolved_targets
            )
            for imported in found - {fpath}:
                imported_by[imported].add(fpath)

    always_live: set[str] = set()
    for fpath in files:
        # The names of the directories above the root say nothing about a file.
        relative = os.path.relpath(fpath, directory)
        if _is_entry_point(relative, entry_patterns) or _is_never_dead(relative):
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
