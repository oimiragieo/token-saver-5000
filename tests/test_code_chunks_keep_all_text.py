"""The chunks of a source file contain every character that is not white space."""

import re
import time
from collections import Counter

import pytest

from src.code_compressor import CodeLanguage, CodeSemanticCompressor, _signature


@pytest.fixture
def split(monkeypatch):
    """Return a function that splits source code without loading an embedding model."""
    compressor = CodeSemanticCompressor.__new__(CodeSemanticCompressor)

    def chunks(code, language):
        if language is CodeLanguage.PYTHON:
            return compressor.chunk_python_code(code, "f")
        return compressor.chunk_javascript_code(code, "f")

    return chunks


PYTHON = {
    "comment after the last line": (
        "class A:\n    x = 1  # the unit is seconds\n\n\ndef f():\n    return 1  # never None\n"
    ),
    "second statement in the line": "def f(): return 1\nclass B: y = 2; z = 3  # both\nf(); g = f\n",
    "decorators": (
        "import app\n\n\nclass A:\n    @app.route(\n        '/x',  # the path\n    )\n"
        "    @app.auth  # required\n    def f(self):\n        return 1  # done\n"
    ),
    "form feed": "import os\n\f\n@wraps  # first\ndef f():\n    return 1\n\f\n@other\ndef g():\n    pass\n",
    "line separator in a string": (
        's = "a\u2028b\x0bc\x1cd"\n\n\n@wraps\ndef f():\n    return "\u2029"  # a mark\n\nx = f()\n'
    ),
    "Windows line endings": "import os\r\n\r\n@deco\r\ndef f():\r\n    return 1  # ok\r\n\r\nx = 2\r\n",
    "old Mac line endings": "import os\r\r@deco\rdef f():\r    return 1  # ok\r\rx = 2\r",
}

JAVASCRIPT = {
    "text after a function": "const f = () => { return 1; }, limit = 20;\nrun(f);\n",
    "text before a function": "let count = 0; function add() { count += 1; } // adds one\n",
    "two functions in a line": "const a = () => { one(); }; const b = () => { two(); }; start(a, b);\n",
    "minified": "var x=1;function a(){return x}var y=2;function b(){return y}module.exports={a,b};",
    "text before a comment": "setup(); /** Adds {x}. */ function add(x) { return x; }\n",
    "import and function": "import a from 'a'; function f() { return a; } f();\n",
    "typed functions": (
        "export function load<T>(id: string): Promise<T | null> { return get(id); } // typed\n"
        "const size = (items: string[]): number => { return items.length; }; // arrow\n"
    ),
    "Windows line endings": "/** Doc. */\r\nfunction f() {\r\n  return 1;\r\n} // end\r\nf();\r\n",
    "old Mac line endings": "function f() {\r  return 1;\r} // end\rconst limit = 2;\r",
}


def _characters(text):
    return Counter(re.sub(r"\s", "", text))


@pytest.mark.parametrize(
    ("code", "language"),
    [(code, CodeLanguage.PYTHON) for code in PYTHON.values()]
    + [(code, CodeLanguage.JAVASCRIPT) for code in JAVASCRIPT.values()],
    ids=[f"py-{name}" for name in PYTHON] + [f"js-{name}" for name in JAVASCRIPT],
)
def test_no_text_is_lost(split, code, language):
    chunks = split(code, language)
    missing = _characters(code) - sum((_characters(chunk.code) for chunk in chunks), Counter())
    assert not missing
    assert any(chunk.chunk_type == "function" for chunk in chunks)
    for chunk in chunks:
        if chunk.chunk_type != "import":  # This chunk joins lines from several places.
            assert chunk.code in code


@pytest.mark.parametrize("code", JAVASCRIPT.values(), ids=JAVASCRIPT.keys())
def test_functions_in_the_same_line_do_not_share_text(split, code):
    chunks = [c for c in split(code, CodeLanguage.JAVASCRIPT) if c.chunk_type != "import"]
    position = 0
    for chunk in sorted(chunks, key=lambda c: code.index(c.code)):
        start = code.index(chunk.code)
        assert start >= position
        position = start + len(chunk.code)


def test_typed_functions_are_chunks_of_their_own(split):
    names = {c.name for c in split(JAVASCRIPT["typed functions"], CodeLanguage.TYPESCRIPT)}
    assert names == {"load", "size"}


def test_lines_are_counted_like_an_editor_counts_them(split):
    for name in ("form feed", "line separator in a string", "old Mac line endings"):
        code = PYTHON[name]
        lines = re.split(r"\r\n|\r|\n", code)
        for chunk in split(code, CodeLanguage.PYTHON):
            if chunk.chunk_type == "function":
                assert lines[chunk.start_line - 1].startswith("@")
                assert f"def {chunk.name}" in lines[chunk.start_line]


@pytest.mark.parametrize(
    ("code", "signature"),
    [
        (
            "    @app.auth\n    def f(self, x=1):\n        '''a\nb'''\n        return x",
            "def f(self, x=1):",
        ),
        ("    async def f(self) -> int:\n        return 1", "async def f(self) -> int:"),
        ("/** Uses {x}. */\nfunction add(x) { return x; }", "function add(x)"),
        ("let n = 0; export async function add(x) { n += x; }", "export async function add(x)"),
        (
            "const size = (items: string[]): number => { return 1; }",
            "const size = (items: string[]): number =>",
        ),
    ],
)
def test_the_signature_shows_only_the_declaration(code, signature):
    assert _signature(code) == signature


def test_a_long_class_is_split_into_blocks(split):
    """Before, a class was one chunk of any size, because only functions were recognized."""
    methods = "\n".join(f"  method{i}() {{\n    return {i};\n  }}" for i in range(100))
    code = f"class Service {{\n{methods}\n}}\n"
    blocks = split(code, CodeLanguage.JAVASCRIPT)

    assert "\n".join(block.code for block in blocks) == code.rstrip("\n")
    assert max(block.end_line - block.start_line + 1 for block in blocks) <= 50


@pytest.mark.parametrize(
    ("code", "modules", "lines"),
    [
        ("import {\n  a,\n  b as c,\n} from './x.js';\nrun(a);\n", ["./x.js"], (1, 4)),
        ("import a from\"a\";import{b}from'b';start()", ["a", "b"], (1, 1)),
        ("import 'styles.css';\nexport * from './all';\n", ["styles.css", "./all"], (1, 2)),
        (
            "const fs = require('fs');\nconst { join } = require( \"path\" );\n",
            ["fs", "path"],
            (1, 2),
        ),
    ],
    ids=["several lines", "minified", "without names", "CommonJS"],
)
def test_imports_are_recognized(split, code, modules, lines):
    (chunk,) = [c for c in split(code, CodeLanguage.JAVASCRIPT) if c.chunk_type == "import"]
    assert chunk.dependencies == modules
    assert (chunk.start_line, chunk.end_line) == lines


@pytest.mark.parametrize(
    "code",
    [
        "export default 'import';\n",
        "const important = 'a';\n",
        "function load() {\n  return import('./x.js');\n}\n",
    ],
)
def test_other_statements_are_not_imports(split, code):
    assert all(c.chunk_type != "import" for c in split(code, CodeLanguage.JAVASCRIPT))


def test_an_apostrophe_in_jsx_does_not_hide_the_end_of_a_function(split):
    code = (
        "function Notice() {\n  return <p>Don't close this {name}.</p>;\n}\n"
        "function Other() {\n  return 1;\n}\n"
    )
    chunks = split(code, CodeLanguage.JAVASCRIPT)
    assert [(c.name, c.start_line, c.end_line) for c in chunks] == [
        ("Notice", 1, 3),
        ("Other", 4, 6),
    ]


def test_a_function_starts_in_its_own_line(split):
    """Before, a function after an empty line started one line too early."""
    _, function = sorted(
        split("run();\n\nfunction f() {\n  return 1;\n}\n", CodeLanguage.JAVASCRIPT),
        key=lambda chunk: chunk.start_line,
    )
    assert (function.start_line, function.end_line) == (3, 5)
    assert function.code.startswith("function f()")


@pytest.mark.parametrize(
    "code",
    [
        "let a(" * 40_000,
        "let a = (x" * 25_000,
        "let a(){" * 30_000,
        "export\n" * 30_000,
        "import " * 40_000,
        "/** x " * 40_000 + "function f(){}",
        "let a" + " " * 200_000 + "x",
        "function" + " " * 200_000,
    ],
    ids=["open", "arrow", "unclosed", "export", "import", "comment", "space", "keyword"],
)
def test_incomplete_code_is_split_in_a_short_time(split, code):
    """The time must not grow with the square of the size. Some of these took several minutes."""
    start = time.perf_counter()
    split(code, CodeLanguage.JAVASCRIPT)
    _signature(code)
    assert time.perf_counter() - start < 10
