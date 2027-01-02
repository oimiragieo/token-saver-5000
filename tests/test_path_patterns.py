"""Include and exclude patterns apply to paths inside the scanned directory."""

import asyncio
import json
import os

import pytest

from src.handlers import compression_handlers_extended as handlers
from src.path_patterns import find_files, find_source_files, matches


@pytest.mark.parametrize(
    "path, pattern, expected",
    [
        ("main.py", "*.py", True),
        ("src/app/main.py", "*.py", True),
        ("src/app/main.py", "src/**/*.py", True),
        ("src/main.py", "src/**/*.py", True),
        ("src/app/main.py", "src/*.py", False),
        ("web/src/main.py", "src/*.py", True),
        ("main.pyc", "*.py", False),
        ("node_modules/a/index.js", "**/node_modules/**", True),
        ("web/node_modules/a/b/c/index.js", "**/node_modules/**", True),
        ("web/node_modules", "**/node_modules/**", True),
        ("web/node_modules", "node_modules/", True),
        ("web/node_modules/index.js", "node_modules", False),
        ("my_node_modules/index.js", "**/node_modules/**", False),
        ("tests/unit/test_a.py", "tests/**", True),
        ("contests/a.py", "tests/**", False),
        ("a/b/c.test.ts", "**/*.test.ts", True),
        ("a/b.py", "a/**/**/b.py", True),
        ("a/b.py", "", False),
    ],
)
def test_matches(path, pattern, expected):
    assert matches(path, pattern) is expected


def test_many_wildcards_are_matched_quickly():
    path = "/".join(["a"] * 60)
    assert not matches(path, "/".join(["**", "a"] * 30 + ["b"]))


def _tree(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value = 1\n", encoding="utf-8")


def test_excluded_directories_are_not_entered(tmp_path, monkeypatch):
    _tree(tmp_path, "b.py", "a/a.py", "web/node_modules/deep/er/c.py", ".venv/lib/d.py")
    visited = []
    scan = os.scandir
    monkeypatch.setattr(os, "scandir", lambda path: visited.append(str(path)) or scan(path))
    found, excluded_count = find_files(tmp_path, ["*.py"], ["**/node_modules/**", "**/.venv/**"])
    assert [path.relative_to(tmp_path).as_posix() for path in found] == ["a/a.py", "b.py"]
    assert excluded_count == 0
    assert not [path for path in visited if "node_modules" in path or ".venv" in path]


def test_ingest_directory_leaves_out_dependencies_by_default(
    tmp_path, handler_context, monkeypatch
):
    _tree(
        tmp_path,
        "src/app/main.py",
        "web/node_modules/pkg/lib/index.js",
        ".venv/lib/python3.12/site-packages/pkg/mod.py",
        "venv/lib/mod.py",
        ".git/hooks/hook.py",
        "src/__pycache__/deep/cached.py",
    )
    received = []

    async def ingest(_, documents, **__):
        received.extend(documents)
        raise RuntimeError("stop after discovery")

    monkeypatch.setattr(handlers, "ingest_batch", ingest)
    monkeypatch.setattr(handler_context["path_validator"], "validate", str)
    with pytest.raises(RuntimeError):
        asyncio.run(handlers.handle_ingest_directory(handler_context, {"directory": str(tmp_path)}))
    assert [document.file_id for document in received] == ["src/app/main.py"]


def test_schema_lists_the_exclusions_that_apply():
    from src.handlers.mcp_core.schemas_compression_batch import COMPRESSION_BATCH_TOOLS

    (tool,) = [tool for tool in COMPRESSION_BATCH_TOOLS if tool.name == "ingest_directory"]
    schema = tool.inputSchema["properties"]["exclude_patterns"]
    assert schema["default"] == list(handlers.DEFAULT_EXCLUDES)
    assert all(pattern in json.dumps(schema["description"]) for pattern in schema["default"])


def test_source_files_of_a_directory_with_special_characters_in_its_name(tmp_path):
    """Frameworks use names such as ``app/[id]``, which are patterns for ``glob``."""
    from src.dead_code_detector import detect_dead_files
    from src.handlers.compression_handlers_code_flow import _select_source_files
    from src.search_compress_pipeline import search_then_compress

    root = tmp_path / "app[id]"
    for name in ("main.py", "sub/billing.py", "node_modules/dep/index.js", ".cache/a.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("billing = 1\n", encoding="utf-8")
    expected = [str(root / "main.py"), str(root / "sub" / "billing.py")]

    assert find_source_files(root, ["*.py", "*.js"]) == expected
    assert search_then_compress(str(root), "billing").matched_files == expected
    assert detect_dead_files(str(root)).total_files == 2
    assert _select_source_files(str(root), None, 5, None)["selected_files"] == expected
