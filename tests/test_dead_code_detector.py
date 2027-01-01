"""Tests for the detection of unused files by means of the import graph.

The tests use the files in benchmarks/corpus/code/ or small temporary packages.
"""

from __future__ import annotations

import os
import pytest
import tempfile
from pathlib import Path

from src.dead_code_detector import (
    DeadCodeReport,
    detect_dead_files,
    _extract_imports,
    _is_entry_point,
    _is_never_dead,
    DEFAULT_ENTRY_PATTERNS,
)

CORPUS_DIR = Path(__file__).parent.parent / "benchmarks" / "corpus" / "code"


def test_extract_imports_from_statement():
    code = "import os\nimport sys\n"
    result = _extract_imports(code)
    assert "os" in result
    assert "sys" in result


def test_extract_from_imports():
    code = "from pathlib import Path\nfrom typing import Any\n"
    result = _extract_imports(code)
    assert "pathlib" in result
    assert "typing" in result


def test_is_entry_point_server():
    assert _is_entry_point("/project/server.py", DEFAULT_ENTRY_PATTERNS)


def test_is_entry_point_init():
    assert _is_entry_point("/pkg/__init__.py", DEFAULT_ENTRY_PATTERNS)


def test_is_never_dead_test_prefix():
    assert _is_never_dead("/project/test_auth.py")


def test_is_never_dead_conftest():
    assert _is_never_dead("/project/conftest.py")


def test_detect_report_fields():
    report = detect_dead_files(str(CORPUS_DIR))
    assert isinstance(report, DeadCodeReport)
    assert report.total_files > 0
    assert isinstance(report.dead_files, list)
    assert isinstance(report.live_files, list)
    assert isinstance(report.entry_points, list)
    assert report.dead_file_count == len(report.dead_files)
    assert report.live_file_count == len(report.live_files)
    assert report.dead_file_count + report.live_file_count == report.total_files


def test_detect_test_files_live():
    report = detect_dead_files(str(CORPUS_DIR))
    dead_basenames = {os.path.basename(f) for f in report.dead_files}
    for name in dead_basenames:
        assert not name.startswith("test_"), f"test file marked dead: {name}"


def test_detect_entry_points_live():
    report = detect_dead_files(str(CORPUS_DIR))
    dead_basenames = {os.path.basename(f) for f in report.dead_files}
    assert "__init__.py" not in dead_basenames
    assert "conftest.py" not in dead_basenames


def test_detect_tokens_saved_non_negative():
    report = detect_dead_files(str(CORPUS_DIR))
    assert report.tokens_saved >= 0


def test_detect_tokens_saved_positive_when_dead():
    report = detect_dead_files(str(CORPUS_DIR))
    if report.dead_file_count > 0:
        assert report.tokens_saved > 0


def test_detect_empty_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        report = detect_dead_files(tmpdir)
    assert report.total_files == 0
    assert report.dead_file_count == 0
    assert report.live_file_count == 0
    assert report.tokens_saved == 0


def test_detect_single_file_is_live():
    """The file "app.py" is an entry point, so it counts as used although nothing imports it."""
    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir) / "app.py"
        p.write_text("x = 1\n", encoding="utf-8")
        report = detect_dead_files(tmpdir)
    assert report.total_files == 1
    assert report.dead_file_count == 0


def test_detect_imported_files_live():
    with tempfile.TemporaryDirectory() as tmpdir:
        lib = Path(tmpdir) / "lib.py"
        lib.write_text("VALUE = 42\n", encoding="utf-8")
        main = Path(tmpdir) / "main.py"
        main.write_text("import lib\nprint(lib.VALUE)\n", encoding="utf-8")
        report = detect_dead_files(tmpdir)
    live_basenames = {os.path.basename(f) for f in report.live_files}
    assert "lib.py" in live_basenames
    assert "main.py" in live_basenames


def test_detect_unimported_file_is_dead():
    with tempfile.TemporaryDirectory() as tmpdir:
        orphan = Path(tmpdir) / "orphan.py"
        orphan.write_text("# this module is never used\ndef unused(): pass\n", encoding="utf-8")
        main = Path(tmpdir) / "main.py"
        main.write_text("print('hello')\n", encoding="utf-8")
        report = detect_dead_files(tmpdir)
    dead_basenames = {os.path.basename(f) for f in report.dead_files}
    assert "orphan.py" in dead_basenames


def test_detect_handles_missing_files():
    report = detect_dead_files(str(CORPUS_DIR), files=["/nonexistent/path.py"])
    # The file counts although it cannot be read.
    assert report.total_files == 1


def test_detect_all_entry_patterns_live():
    with tempfile.TemporaryDirectory() as tmpdir:
        for name in ["main.py", "app.py", "server.py"]:
            (Path(tmpdir) / name).write_text("x = 1\n", encoding="utf-8")
        report = detect_dead_files(tmpdir)
    assert report.dead_file_count == 0
    assert report.live_file_count == 3


def test_tokens_saved_matches_a_real_tokenizer():
    """`tokens_saved` is counted with tiktoken.

    ``len(content) // 4`` gives about 16% more for Python code, because tiktoken merges
    indentation and common keywords.
    """
    tiktoken = pytest.importorskip("tiktoken")
    enc = tiktoken.get_encoding("cl100k_base")

    # Enough Python code for a clear difference between the two ways to count
    body = "import os\n\n\n" + "".join(
        f"def helper_{i}(value):\n"
        f'    """Return a transformed value for case {i}."""\n'
        f"    result = value * {i}\n"
        f"    return result\n\n\n"
        for i in range(40)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        (Path(tmpdir) / "orphan_module.py").write_text(body, encoding="utf-8")
        report = detect_dead_files(tmpdir)

    # The file must be reported as unused, and the two ways to count must give different numbers.
    assert report.dead_file_count == 1, f"fixture was not classified dead: {report.dead_files}"
    real = len(enc.encode(body))
    heuristic = len(body) // 4
    assert heuristic != real, "fixture is too small for the two methods to diverge"

    assert (
        report.tokens_saved == real
    ), f"tokens_saved is {report.tokens_saved}, tiktoken counts {real}, len // 4 gives {heuristic}"
