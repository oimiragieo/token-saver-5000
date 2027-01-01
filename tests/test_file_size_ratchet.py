"""Limits on the size of files and functions.

Source files should have at most 1000 lines, test files at most 2000, and functions in ``src`` at
most 200. The baselines below are the number of files that exceed the limit. A higher count
fails. A lower count fails as well, so that the baseline is reduced together with the files.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]

# Maximum number of lines per file.
_CORE_CEILING = 1000
_TEST_CEILING = 2000

_FUNCTION_CEILING = 200

# Number of files above the limit. Reduce these values when files are split.
_CORE_BASELINE = 0
_TEST_BASELINE = 0

# Lower limit for the number of files found, in case the search finds nothing.
_MIN_CORE_FILES = 120
_MIN_TEST_FILES = 150


def _python_files(root: pathlib.Path) -> list[pathlib.Path]:
    return [p for p in root.rglob("*.py") if "__pycache__" not in p.parts]


def _over(root: pathlib.Path, ceiling: int) -> list[tuple[int, str]]:
    out = []
    for path in _python_files(root):
        try:
            n = sum(1 for _ in path.open("r", encoding="utf-8", errors="ignore"))
        except OSError:
            continue
        if n > ceiling:
            out.append((n, str(path.relative_to(_ROOT)).replace("\\", "/")))
    return sorted(out, reverse=True)


def test_the_walk_sees_a_real_population():
    """The search finds the source files."""
    core = _python_files(_ROOT / "src")
    tests = _python_files(_ROOT / "tests")
    assert len(core) >= _MIN_CORE_FILES, (
        f"only {len(core)} files found under src/; the walk is not seeing the tree, so "
        "the ratchet below is measuring nothing"
    )
    assert (
        len(tests) >= _MIN_TEST_FILES
    ), f"only {len(tests)} files found under tests/; the walk is not seeing the tree"


@pytest.mark.parametrize(
    ("subdir", "ceiling", "baseline", "label"),
    [
        ("src", _CORE_CEILING, _CORE_BASELINE, "core-logic"),
        ("tests", _TEST_CEILING, _TEST_BASELINE, "test"),
    ],
)
def test_oversized_file_count_only_ever_shrinks(
    subdir: str, ceiling: int, baseline: int, label: str
):
    """The number of files above the limit equals the baseline.

    If there are more, split a file. If there are fewer, lower the baseline in the same commit.
    """
    over = _over(_ROOT / subdir, ceiling)
    count = len(over)
    worst = "\n  ".join(f"{n:6d}  {p}" for n, p in over[:8])

    assert count <= baseline, (
        f"{count} {label} files exceed {ceiling} lines, baseline is {baseline}. "
        f"Largest:\n  {worst}\n"
        "Split a file; do not raise the baseline."
    )
    assert count >= baseline, (
        f"only {count} {label} files exceed {ceiling} lines but the baseline still says "
        f"{baseline}. Tighten it in this commit: set the baseline in "
        f"{pathlib.Path(__file__).name} to {count}."
    )


def test_functions_are_not_longer_than_the_limit():
    too_long = []
    for path in _python_files(_ROOT / "src"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                length = node.end_lineno - node.lineno + 1
                if length > _FUNCTION_CEILING:
                    too_long.append(
                        f"{path.relative_to(_ROOT)}:{node.lineno} {node.name}: {length}"
                    )
    assert too_long == [], "Split these functions: " + ", ".join(too_long)
