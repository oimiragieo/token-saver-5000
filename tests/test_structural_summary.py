"""Structural summaries of code: imports, classes, signatures and fields without function bodies.

The tests use benchmarks/corpus/code/auth.py.
"""

from __future__ import annotations

from pathlib import Path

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
