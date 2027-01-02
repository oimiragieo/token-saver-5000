"""Structural summaries of code: imports, classes, signatures and fields without function bodies.

The tests use benchmarks/corpus/code/auth.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.structural_summary import (
    StructuralSummary,
    generate_structural_summary,
    _detect_language,
)

CORPUS_DIR = Path(__file__).parent.parent / "benchmarks" / "corpus" / "code"
AUTH_PY = CORPUS_DIR / "auth.py"


def _auth_code() -> str:
    return AUTH_PY.read_text(encoding="utf-8")


def _auth_path() -> str:
    return str(AUTH_PY)


def test_detect_python():
    assert _detect_language("foo.py") == "python"


def test_detect_javascript():
    assert _detect_language("foo.js") == "javascript"


def test_detect_typescript():
    assert _detect_language("bar.ts") == "typescript"


def test_detect_unknown():
    assert _detect_language("README.md") == "unknown"


def test_detect_no_extension():
    assert _detect_language("") == "unknown"


def test_summary_contains_class_name():
    code = _auth_code()
    result = generate_structural_summary(code, _auth_path())
    assert "AuthConfig" in result.summary_text


def test_summary_contains_function_names():
    code = _auth_code()
    result = generate_structural_summary(code, _auth_path())
    assert "generate_token" in result.summary_text
    assert "verify_token" in result.summary_text


def test_summary_no_function_bodies():
    """The summary contains no code from function bodies."""
    code = _auth_code()
    result = generate_structural_summary(code, _auth_path())
    # auth.py calls this function in a function body.
    assert "pbkdf2_hmac" not in result.summary_text
    assert "hmac.new" not in result.summary_text


def test_summary_has_imports():
    """The summary contains the imports of the file."""
    code = _auth_code()
    result = generate_structural_summary(code, _auth_path())
    assert "import" in result.summary_text.lower()


def test_summary_preserves_type_hints():
    """The signatures contain the type annotations."""
    code = _auth_code()
    result = generate_structural_summary(code, _auth_path())
    assert "str" in result.summary_text


def test_summary_savings_above_80pct():
    """The saving for auth.py is at least 80%."""
    code = _auth_code()
    result = generate_structural_summary(code, _auth_path())
    assert result.savings_pct >= 80.0, f"savings_pct={result.savings_pct} < 80%"


def test_summary_token_count_smaller():
    code = _auth_code()
    result = generate_structural_summary(code, _auth_path())
    assert result.summary_tokens < result.original_tokens


def test_summary_result_fields():
    code = _auth_code()
    result = generate_structural_summary(code, _auth_path())
    assert isinstance(result, StructuralSummary)
    assert result.file_path == _auth_path()
    assert result.language == "python"
    assert result.line_count > 0
    assert result.symbol_count > 0
    assert result.summary_text != ""
    assert result.summary_tokens >= 0
    assert result.original_tokens > 0


def test_summary_line_count_correct():
    code = _auth_code()
    result = generate_structural_summary(code, _auth_path())
    assert result.line_count == len(code.splitlines())


def test_summary_dataclass_fields_shown():
    code = _auth_code()
    result = generate_structural_summary(code, _auth_path())
    assert "secret_key" in result.summary_text or "algorithm" in result.summary_text


def test_summary_empty_file():
    result = generate_structural_summary("", "empty.py")
    assert isinstance(result, StructuralSummary)
    assert result.line_count == 0
    assert result.original_tokens == 0


def test_summary_syntax_error_fallback():
    """Code with a syntax error is summarized with regular expressions."""
    bad_code = "def broken(\n    pass\n"  # Invalid Python
    result = generate_structural_summary(bad_code, "broken.py")
    assert isinstance(result, StructuralSummary)
    assert result.summary_text is not None


def test_summary_generic_fallback_non_python():
    """Languages other than Python are summarized with regular expressions."""
    js_code = """
import { foo } from 'bar';
class MyClass {
  constructor() {}
  myMethod() { return 42; }
}
function helper(x) { return x + 1; }
"""
    result = generate_structural_summary(js_code, "app.js")
    assert result.language == "javascript"
    assert "MyClass" in result.summary_text or "helper" in result.summary_text


def test_signature_contains_every_kind_of_parameter():
    code = "def f(a, b: int = 1, /, c=2, *, d: str, e=None, **kw): pass\n"
    summary = generate_structural_summary(code, "module.py").summary_text
    assert "def f(a, b: int = ..., /, c = ..., *, d: str, e = ..., **kw): ..." in summary


def test_signature_with_variable_arguments_before_keywords():
    code = "def f(*args: int, flag: bool = False): pass\n"
    summary = generate_structural_summary(code, "module.py").summary_text
    assert "def f(*args: int, flag: bool = ...): ..." in summary


def test_imports_are_listed_once_and_keep_their_level():
    code = (
        "import os\nfrom . import sibling\nfrom ..package.module import name\n"
        "def f():\n    import os\n    from . import sibling\n"
    )
    lines = generate_structural_summary(code, "module.py").summary_text.split("\n")
    assert [line for line in lines if "import" in line] == [
        "import os",
        "from . import sibling",
        "from ..package.module import name",
    ]


def test_deeply_nested_code_gets_a_generic_summary():
    code = "value = " + "-" * 100_000 + "1\n"
    summary = generate_structural_summary(code, "nested.py")
    assert summary.summary_text.startswith("# nested.py (1 lines)")


SOURCES = {
    "app.js": (
        "import a from 'a';\nexport default function App() {}\nexport const load = async (id) => get(id);\n"
        "const add = (a, b) => a + b;\nlet run = function () {};\nfunction* items() {}\n"
        "export default class Store extends Base {}\nconst limit = 3;\nconst total = (1 + 2) * 3;\n",
        {"Store"},
        {"App", "load", "add", "run", "items"},
    ),
    "app.ts": (
        "export abstract class Repo<T> {}\nexport type Id = string;\ndeclare function init(): void;\n"
        "export const size = (x: string[]): number => x.length;\nexport const enum Color { Red }\n",
        {"Repo", "Id", "Color"},
        {"init", "size"},
    ),
    "main.go": (
        'package main\n\nimport "fmt"\n\ntype Server struct {}\n\n'
        "func (s *Server) Start(port int) error { return nil }\nfunc main() {}\n",
        {"Server"},
        {"Start", "main"},
    ),
    "Store.java": (
        "import java.util.List;\npublic final class Store {\n  public Store() {}\n"
        "  private static Map<String, Integer> load(String key) { return null; }\n"
        "  public int size = count();\n}\nenum Mode { A }\npublic record Point(int x) {}\n",
        {"Store", "Mode", "Point"},
        {"Store", "load"},
    ),
    "lib.rs": (
        "use std::io;\npub struct Store;\npub(crate) fn load() {}\npub async unsafe fn run() {}\n"
        "pub trait Source {}\nimpl Store {\n    fn new() -> Self { Store }\n}\n",
        {"Store", "Source"},
        {"load", "run", "new"},
    ),
    "User.kt": (
        "data class User(val id: Int)\nsuspend fun load(id: Int): User = get(id)\nobject Registry\n",
        {"User", "Registry"},
        {"load"},
    ),
    "Repo.cs": (
        "using System;\npublic sealed partial class Repo {\n"
        "  public async Task<int> LoadAsync(int id) { return 1; }\n  protected virtual void Close() {}\n}\n",
        {"Repo"},
        {"LoadAsync", "Close"},
    ),
    "Repo.php": (
        "<?php\nuse App\\Model;\nfinal class Repo {\n  public static function load($id) {}\n}\n",
        {"Repo"},
        {"load"},
    ),
    "item.swift": (
        "import UIKit\npublic struct Item {}\nprotocol Source {}\nfileprivate func load() {}\n",
        {"Item", "Source"},
        {"load"},
    ),
    "point.c": (
        "#include <stdio.h>\nstruct point { int x; };\ntypedef int size;\n",
        {"point"},
        set(),
    ),
}


@pytest.mark.parametrize("name", SOURCES)
def test_the_outline_of_other_languages_has_all_declarations(name):
    code, classes, functions = SOURCES[name]
    result = generate_structural_summary(code, name)

    assert set(re.findall(r"^class (\w+): \.\.\.$", result.summary_text, re.M)) == classes
    assert set(re.findall(r"^def (\w+)\(\.\.\.\): \.\.\.$", result.summary_text, re.M)) == functions
    assert result.symbol_count == len(classes) + len(functions)


def test_words_in_imports_are_not_counted_as_symbols():
    result = generate_structural_summary("import { a } from './class a';\nclass B {}\n", "a.js")
    assert result.symbol_count == 1


def test_a_form_feed_does_not_start_a_line():
    assert generate_structural_summary("x = 1\n\x0c\ny = 2\n", "a.py").line_count == 3


def test_the_language_of_every_tested_file_is_known():
    languages = {name: generate_structural_summary("", name).language for name in SOURCES}
    assert "unknown" not in languages.values()
    assert generate_structural_summary("", "view.TSX").language == "typescript"
    assert generate_structural_summary("", "types.pyi").language == "python"
    assert generate_structural_summary("", "notes.txt").language == "unknown"
