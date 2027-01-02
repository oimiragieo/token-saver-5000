"""Forms of imports that the dead code detector must resolve."""

from pathlib import Path

import pytest

from src.dead_code_detector import detect_dead_files


def _dead(root: Path, files: dict[str, str]) -> set[str]:
    for name, code in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
    report = detect_dead_files(str(root))
    return {Path(path).relative_to(root).as_posix() for path in report.dead_files}


@pytest.mark.parametrize(
    "statement",
    [
        "from pkg import used",
        "from pkg import (\n    other,\n    used as alias,\n)",
        "import os, pkg.used",
        "import pkg.used as alias",
        "from pkg.used import name",
        "def f():\n    from pkg import used",
    ],
)
def test_absolute_imports_mark_the_file_as_used(tmp_path, statement):
    files = {"main.py": statement + "\n", "pkg/used.py": "", "pkg/unused.py": ""}
    assert _dead(tmp_path, files) == {"pkg/unused.py"}


@pytest.mark.parametrize("statement", ["from . import used", "from .used import name"])
def test_relative_imports_are_resolved_from_the_directory_of_the_file(tmp_path, statement):
    files = {
        "main.py": "import pkg.sub.module\n",
        "pkg/sub/module.py": statement + "\n",
        "pkg/sub/used.py": "",
        "used.py": "",
    }
    assert _dead(tmp_path, files) == {"used.py"}


def test_import_of_the_parent_package_is_resolved(tmp_path):
    files = {
        "main.py": "import pkg.sub.module\n",
        "pkg/sub/module.py": "from ..helpers import name\n",
        "pkg/helpers.py": "",
    }
    assert _dead(tmp_path, files) == set()


def test_code_that_cannot_be_parsed_still_marks_its_imports(tmp_path):
    files = {"main.py": "from pkg import used\nprint 'text'\n", "pkg/used.py": ""}
    assert _dead(tmp_path, files) == set()


def test_entry_points_match_the_complete_file_name(tmp_path):
    assert _dead(tmp_path, {"domain.py": "", "main.py": ""}) == {"domain.py"}


def test_names_that_only_contain_a_test_pattern_are_examined(tmp_path):
    files = {"latest_news.py": "", "test_news.py": "", "unit_tests/data.py": "", "attests/a.py": ""}
    assert _dead(tmp_path, files) == {"latest_news.py", "attests/a.py"}
