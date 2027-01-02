"""Regular expressions take time proportional to their input, whatever it contains."""

import ast
import base64
import random
import re
import time
from pathlib import Path

import pytest

from src.cli_output_optimizer import CLIOutputOptimizer
from src.identifier_preservation import extract_critical_identifiers

SOURCE = Path(__file__).parents[1] / "src"
FUNCTIONS = {"compile", "search", "match", "fullmatch", "finditer", "findall", "sub", "split"}
REPEATED = [
    "a",
    "A",
    "1",
    "a/",
    " ",
    "\n",
    " \n",
    "=",
    "=====a",
    "_",
    "-",
    "#",
    ".",
    "a.b",
    "1,",
    '"',
    "(",
    "[",
    "<",
    "`",
    "*",
    "|",
    "a:",
    "at ",
    "word ",
    "WORD_",
    "IMAGE ",
    "added ",
    "http://",
]


def _blob(size):
    return base64.b64encode(random.Random(1).randbytes(size)).decode()[:size]


def _patterns():
    """Return every constant pattern that the source passes to ``re``."""
    found = {}
    for path in SOURCE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "re"
                and node.func.attr in FUNCTIONS
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                flags = 0
                for item in [*node.args[1:], *(k.value for k in node.keywords)]:
                    if re.fullmatch(r"re\.[A-Z]+( \| re\.[A-Z]+)*", ast.unparse(item)):
                        flags = eval(ast.unparse(item), {"re": re})
                pattern = re.compile(node.args[0].value, flags)
                scan = pattern.fullmatch if node.func.attr == "fullmatch" else pattern.sub
                found[scan] = f"{path.relative_to(SOURCE)}:{node.lineno}"
    return found


def test_patterns_are_linear():
    size = 12_000
    inputs = [_blob(size), *((unit * size)[:size] for unit in REPEATED)]
    patterns = _patterns()
    assert len(patterns) > 150
    slow = []
    for scan, location in patterns.items():
        for text in inputs:
            empty = ""
            if isinstance(scan.__self__.pattern, bytes):
                text, empty = text.encode(), b""
            start = time.process_time()
            scan(text) if scan.__name__ == "fullmatch" else scan(empty, text)
            if time.process_time() - start > 0.15:
                slow.append((location, scan.__self__.pattern, text[:12]))
                break
    assert not slow


@pytest.mark.parametrize(
    "text",
    [_blob(100_000), "added " * 16_000, "=" * 100_000, "1" * 100_000],
    ids=["base64", "words", "equals", "digits"],
)
def test_large_unbroken_output_is_processed_quickly(text):
    start = time.process_time()
    CLIOutputOptimizer().filter(text)
    extract_critical_identifiers(text)
    assert time.process_time() - start < 2


def test_paths_with_positions_are_kept():
    text = "see /srv/app/api.v2/main.test.ts:98:5 and src/my-app/util_1.py:12, not archive.tar.gz"
    found = extract_critical_identifiers(text)
    assert "srv/app/api.v2/main.test.ts:98:5" in found
    assert "src/my-app/util_1.py:12" in found


@pytest.mark.parametrize("opening", ["[", '{"a":'])
def test_deeply_nested_json_is_returned_unchanged(opening):
    text = opening * 100_000
    assert CLIOutputOptimizer().filter(text).filtered_text == text
    assert CLIOutputOptimizer().filter(text, command_hint="json_output").filtered_text == text


def test_json_structure_shows_booleans_as_json():
    text = '{"enabled": true, "count": 2, "items": [1, 2], "padding": "' + "x" * 300 + '"}'
    structure = CLIOutputOptimizer().filter(text, command_hint="json_output").filtered_text
    assert "enabled: true" in structure
