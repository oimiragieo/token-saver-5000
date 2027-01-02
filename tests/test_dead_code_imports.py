"""Forms of imports that the dead code detector must resolve."""

from pathlib import Path

import pytest

from src.dead_code_detector import detect_dead_files


def _dead(root: Path, files: dict[str, str], scanned: str = ".") -> set[str]:
    for name, code in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
    report = detect_dead_files(str(root / scanned))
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


@pytest.mark.parametrize("scanned", [".", "src", "src/shop"])
def test_absolute_imports_are_resolved_from_the_directory_above_the_package(tmp_path, scanned):
    files = {
        "src/shop/__init__.py": "",
        "src/shop/main.py": "from shop.store import Store\nfrom shop import prices\n",
        "src/shop/store.py": "from shop.models.item import Item\n",
        "src/shop/prices.py": "",
        "src/shop/models/__init__.py": "",
        "src/shop/models/item.py": "",
        "src/shop/orphan.py": "",
    }
    assert _dead(tmp_path, files, scanned) == {"src/shop/orphan.py"}


def test_imports_from_another_directory_find_a_package_in_src(tmp_path):
    files = {
        "src/shop/__init__.py": "",
        "src/shop/store.py": "",
        "src/shop/orphan.py": "",
        "tools/run.py": "from shop.store import Store\n",
    }
    assert _dead(tmp_path, files) == {"src/shop/orphan.py"}


def test_a_script_can_import_the_files_next_to_it(tmp_path):
    files = {"jobs/main.py": "import helpers\n", "jobs/helpers.py": "", "jobs/orphan.py": ""}
    assert _dead(tmp_path, files) == {"jobs/orphan.py"}


def test_packages_with_the_same_name_are_kept_apart(tmp_path):
    files = {
        "orders/app/__init__.py": "",
        "orders/app/main.py": "from app.store import Store\n",
        "orders/app/store.py": "",
        "users/app/__init__.py": "",
        "users/app/main.py": "",
        "users/app/store.py": "",
    }
    assert _dead(tmp_path, files) == {"users/app/store.py"}


def test_a_module_in_a_package_is_not_used_by_an_import_of_the_standard_library(tmp_path):
    files = {
        "shop/__init__.py": "",
        "shop/main.py": "import types\n",
        "shop/types.py": "import types\n",
    }
    assert _dead(tmp_path, files) == {"shop/types.py"}
