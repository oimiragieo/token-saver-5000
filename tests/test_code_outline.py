"""Every line of a source file must stay available after ingestion."""

import pytest

from src.code_compression_adapter import CodeCompressionAdapter
from src.code_compressor import CodeSemanticCompressor

PYTHON = '''import os
from package import (
    first,
    second,
)

# This import is important.
LIMIT = 10


@cached(size=LIMIT)
def load(path, options={"a": 1}):
    """Read a file."""
    return path, options


class Store:
    @property
    def size(self):
        return self._size

    @size.setter
    def size(self, value):
        self._size = value


if __name__ == "__main__":
    load("x")
'''

JAVASCRIPT = """import { a } from "a";

const LIMIT = 10;

function load(path) {
  return path;
}

class Store {
  size() { return LIMIT; }
}
"""


class _Model:
    def encode(self, texts, **_):
        import numpy as np

        return np.array([[1.0, float(i + 1)] for i in range(len(texts))])


@pytest.fixture
def compressor(monkeypatch):
    monkeypatch.setattr(
        "src.code_compressor.EmbeddingManager.get_code_embedder", lambda *_, **__: _Model()
    )
    return CodeSemanticCompressor()


@pytest.mark.parametrize(("code", "path"), [(PYTHON, "m.py"), (JAVASCRIPT, "m.js")])
def test_every_line_is_part_of_a_chunk(compressor, code, path):
    compressor.ingest_code_file(code, "m", path)

    stored = "\n".join(chunk.code for chunk in compressor.chunks.values())

    assert [line for line in code.splitlines() if line.strip() and line.strip() not in stored] == []


def test_imports_contain_import_statements_only(compressor):
    compressor.ingest_code_file(PYTHON, "m", "m.py")

    assert compressor.chunks["m::imports"].code == (
        "import os\nfrom package import (\n    first,\n    second,\n)"
    )


def test_skeleton_shows_complete_signatures_and_counts(compressor):
    stats = compressor.ingest_code_file(PYTHON, "m", "m.py")
    everything = compressor.generate_code_skeleton("m", show_top_n=stats["total_chunks"])
    nothing_but_imports = compressor.generate_code_skeleton("m", show_top_n=0)

    assert "Signature: def load(path, options={'a': 1}):" in everything
    assert "HIDDEN" not in everything
    assert f"[HIDDEN] {stats['total_chunks'] - 1} additional chunks" in nothing_but_imports


def test_a_code_skeleton_reports_the_size_of_the_source(compressor):
    adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
    adapter._code_compressor = compressor
    compressor.ingest_code_file(PYTHON, "m", "m.py")

    skeleton = adapter._generate_code_skeleton("m")

    assert skeleton.total_tokens == len(PYTHON.split())
    assert skeleton.compression_ratio == pytest.approx(
        skeleton.total_tokens / skeleton.skeleton_tokens, abs=0.01
    )
