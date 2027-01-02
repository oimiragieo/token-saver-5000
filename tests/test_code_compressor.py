"""Tests for the AST-based compression of code. The embedding model is a mock."""

import ast

import pytest
import numpy as np
from unittest.mock import Mock, patch
from src.code_compressor import (
    CodeSemanticCompressor,
    CodeLanguage,
    _definition_source,
)

SAMPLE_PYTHON_CODE = '''
import numpy as np
from sklearn.metrics import accuracy_score

def preprocess_data(data, normalize=True):
    """
    Preprocess input data for model training.

    Args:
        data: Input data array
        normalize: Whether to normalize the data

    Returns:
        Preprocessed data
    """
    if normalize:
        data = (data - np.mean(data)) / np.std(data)
    return data

class NeuralNetwork:
    """Simple neural network implementation."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        self.weights1 = np.random.randn(input_dim, hidden_dim)
        self.weights2 = np.random.randn(hidden_dim, output_dim)

    def forward(self, x):
        """Forward pass through the network"""
        hidden = np.dot(x, self.weights1)
        output = np.dot(hidden, self.weights2)
        return output
'''

SAMPLE_PYTHON_SYNTAX_ERROR = """
def broken_function(
    # Missing closing parenthesis and body
"""

SAMPLE_JAVASCRIPT_CODE = """
import React from 'react';
import { useState } from 'react';

/**
 * Main app component
 */
function App() {
    const [count, setCount] = useState(0);
    return <div>Count: {count}</div>;
}

const increment = () => {
    setCount(count + 1);
};
"""


class TestCodeLanguageDetection:
    def setup_method(self):
        with patch("src.code_compressor.EmbeddingManager"):
            self.compressor = CodeSemanticCompressor()

    def test_detect_python_language(self):
        assert self.compressor.detect_language("test.py") == CodeLanguage.PYTHON

    def test_detect_javascript_language(self):
        assert self.compressor.detect_language("app.js") == CodeLanguage.JAVASCRIPT
        assert self.compressor.detect_language("app.jsx") == CodeLanguage.JAVASCRIPT

    def test_detect_typescript_language(self):
        assert self.compressor.detect_language("app.ts") == CodeLanguage.TYPESCRIPT
        assert self.compressor.detect_language("app.tsx") == CodeLanguage.TYPESCRIPT

    def test_detect_java_language(self):
        assert self.compressor.detect_language("Main.java") == CodeLanguage.JAVA

    def test_detect_cpp_language(self):
        assert self.compressor.detect_language("main.cpp") == CodeLanguage.CPP
        assert self.compressor.detect_language("main.cc") == CodeLanguage.CPP
        assert self.compressor.detect_language("main.h") == CodeLanguage.CPP
        assert self.compressor.detect_language("main.hpp") == CodeLanguage.CPP

    def test_detect_go_language(self):
        assert self.compressor.detect_language("main.go") == CodeLanguage.GO

    def test_detect_rust_language(self):
        assert self.compressor.detect_language("main.rs") == CodeLanguage.RUST

    def test_detect_unknown_language(self):
        assert self.compressor.detect_language("unknown.xyz") == CodeLanguage.UNKNOWN
        assert self.compressor.detect_language("README.md") == CodeLanguage.UNKNOWN


class TestPythonCodeChunking:
    def setup_method(self):
        with patch("src.code_compressor.EmbeddingManager"):
            self.compressor = CodeSemanticCompressor()

    def test_chunk_python_code_extracts_imports(self):
        chunks = self.compressor.chunk_python_code(SAMPLE_PYTHON_CODE, "test_file")

        import_chunks = [c for c in chunks if c.chunk_type == "import"]
        assert len(import_chunks) == 1

        import_chunk = import_chunks[0]
        assert import_chunk.name == "imports"
        assert "numpy" in import_chunk.dependencies
        assert "sklearn.metrics.accuracy_score" in import_chunk.dependencies

    def test_chunk_python_code_extracts_functions(self):
        chunks = self.compressor.chunk_python_code(SAMPLE_PYTHON_CODE, "test_file")

        func_chunks = [c for c in chunks if c.chunk_type == "function"]
        assert len(func_chunks) >= 1

        preprocess_chunk = next(c for c in func_chunks if c.name == "preprocess_data")
        assert preprocess_chunk.chunk_type == "function"
        assert preprocess_chunk.docstring is not None
        assert "Preprocess input data" in preprocess_chunk.docstring
        assert "def preprocess_data" in preprocess_chunk.code
        assert preprocess_chunk.start_line > 0
        assert preprocess_chunk.end_line > preprocess_chunk.start_line

    def test_chunk_python_code_extracts_classes(self):
        chunks = self.compressor.chunk_python_code(SAMPLE_PYTHON_CODE, "test_file")

        class_chunks = [c for c in chunks if c.chunk_type == "class"]
        assert len(class_chunks) >= 1

        nn_chunk = next(c for c in class_chunks if c.name == "NeuralNetwork")
        assert nn_chunk.chunk_type == "class"
        assert nn_chunk.docstring is not None
        assert "Simple neural network" in nn_chunk.docstring
        assert "class NeuralNetwork" in nn_chunk.code
        # Methods are listed as dependencies of their class.
        assert "__init__" in nn_chunk.dependencies
        assert "forward" in nn_chunk.dependencies

    def test_chunk_python_code_extracts_function_dependencies(self):
        """A called function is a dependency of the function that calls it."""
        chunks = self.compressor.chunk_python_code(SAMPLE_PYTHON_CODE, "test_file")

        forward_chunk = next(
            (c for c in chunks if c.chunk_type == "function" and c.name == "forward"),
            None,
        )
        if forward_chunk:
            assert "dot" in forward_chunk.dependencies

    def test_chunk_python_code_with_syntax_error_falls_back(self):
        chunks = self.compressor.chunk_python_code(SAMPLE_PYTHON_SYNTAX_ERROR, "broken_file")

        assert len(chunks) > 0
        # Chunks that are made by line have the type "block".
        assert all(c.chunk_type == "block" for c in chunks)

    def test_chunk_python_code_deeply_nested_source_falls_back_not_crashes(self):
        """Source that ast.parse cannot process is chunked by line instead of raising.

        Deep expression trees raise RecursionError on some Python versions and parse on
        others, so each exception is raised by a patch. The deep source itself must return
        without an error on every version.
        """
        # Each of these exceptions leads to chunks by line.
        real_source = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"
        for exc_type in (RecursionError, MemoryError, ValueError, SyntaxError):
            with patch(
                "src.code_compressor.ast.parse",
                side_effect=exc_type("forced for the fallback test"),
            ):
                chunks = self.compressor.chunk_python_code(real_source, "malicious_file")

            assert len(chunks) > 0, (
                f"{exc_type.__name__} produced no chunks - the line-based "
                f"fallback did not run, so a crafted payload would propagate "
                f"out of the parser"
            )
            assert all(c.chunk_type == "block" for c in chunks), (
                f"{exc_type.__name__} fell back but did not use line-based "
                f"block chunking: {[c.chunk_type for c in chunks]}"
            )

        # Without the patch the same source is parsed and has no "block" chunks.
        normal = self.compressor.chunk_python_code(real_source, "normal_file")
        assert normal, "the control source produced no chunks at all"
        assert not all(
            c.chunk_type == "block" for c in normal
        ), "unpatched parsing also yields only 'block' chunks - the arms above cannot discriminate"

        # Deep source must return, whether this interpreter parses it or not.
        deeply_nested = "-" * 4000 + "1"
        result = self.compressor.chunk_python_code(deeply_nested, "malicious_file")
        assert isinstance(result, list), (
            "a crafted deeply-nested payload must return a list, not propagate "
            "an exception to the worker"
        )

    def test_chunk_python_code_preserves_chunk_ids(self):
        """Every chunk ID starts with the file ID and ``::``."""
        chunks = self.compressor.chunk_python_code(SAMPLE_PYTHON_CODE, "test_file")

        for chunk in chunks:
            assert chunk.chunk_id.startswith("test_file::")
            if chunk.chunk_type == "import":
                assert chunk.chunk_id == "test_file::imports"
            # Methods are qualified with their class, top-level functions are not.
            elif chunk.chunk_type == "function":
                assert chunk.chunk_id == f"test_file::{chunk.name}" or chunk.chunk_id.endswith(
                    f".{chunk.name}"
                )
            elif chunk.chunk_type == "class":
                assert chunk.chunk_id == f"test_file::{chunk.name}"

    def test_same_named_methods_across_classes_do_not_collide(self):
        """A.foo and B.foo have different chunk IDs, so neither replaces the other."""
        code = (
            "class A:\n"
            "    def foo(self):\n"
            "        return 1\n"
            "\n\n"
            "class B:\n"
            "    def foo(self):\n"
            "        return 2\n"
        )
        chunks = self.compressor.chunk_python_code(code, "test_file")
        method_ids = [c.chunk_id for c in chunks if c.chunk_type == "function" and c.name == "foo"]
        assert len(method_ids) == 2
        assert len(set(method_ids)) == 2
        assert "test_file::A.foo" in method_ids
        assert "test_file::B.foo" in method_ids

    def test_same_named_nested_functions_do_not_collide(self):
        """Inner functions with the same name have different chunk IDs.

        Decorators often contain a function called `wrapper`.
        """
        code = (
            "def my_decorator(func):\n"
            "    def wrapper(*args, **kwargs):\n"
            "        return func(*args, **kwargs)\n"
            "    return wrapper\n"
            "\n\n"
            "def another_decorator(func):\n"
            "    def wrapper(*args, **kwargs):\n"
            "        return func(*args, **kwargs)\n"
            "    return wrapper\n"
        )
        chunks = self.compressor.chunk_python_code(code, "test_file")
        wrapper_ids = [
            c.chunk_id for c in chunks if c.chunk_type == "function" and c.name == "wrapper"
        ]
        assert len(wrapper_ids) == 2, (
            "both nested `wrapper` functions must be chunked, not collision-"
            f"dropped — got {wrapper_ids}"
        )
        assert len(set(wrapper_ids)) == 2, f"chunk_ids must be distinct — got {wrapper_ids}"
        assert "test_file::my_decorator.wrapper" in wrapper_ids
        assert "test_file::another_decorator.wrapper" in wrapper_ids

    def test_same_named_nested_classes_do_not_collide(self):
        """Nested classes with the same name, such as Meta, have different chunk IDs."""
        code = (
            "class A:\n"
            "    class Meta:\n"
            "        x = 1\n"
            "\n\n"
            "class B:\n"
            "    class Meta:\n"
            "        y = 2\n"
        )
        chunks = self.compressor.chunk_python_code(code, "test_file")
        meta_ids = [c.chunk_id for c in chunks if c.chunk_type == "class" and c.name == "Meta"]
        assert len(meta_ids) == 2
        assert len(set(meta_ids)) == 2
        assert "test_file::A.Meta" in meta_ids
        assert "test_file::B.Meta" in meta_ids


def test_decorators_are_kept_after_a_form_feed():
    """A form feed separates pages in some source files and does not end a line."""
    code = "import functools\n\x0c\n@functools.cache\ndef first(value):\n    return value + 1\n"
    node = ast.parse(code).body[1]
    source, first_line = _definition_source(code, node)
    assert source.startswith("@functools.cache\ndef first(value):")
    assert first_line == 3


class TestJavaScriptCodeChunking:
    def setup_method(self):
        with patch("src.code_compressor.EmbeddingManager"):
            self.compressor = CodeSemanticCompressor()

    def test_chunk_javascript_code_extracts_imports(self):
        chunks = self.compressor.chunk_javascript_code(SAMPLE_JAVASCRIPT_CODE, "app.js")

        import_chunks = [c for c in chunks if c.chunk_type == "import"]
        assert len(import_chunks) == 1

        import_chunk = import_chunks[0]
        assert import_chunk.name == "imports"
        assert len(import_chunk.dependencies) >= 1

    def test_chunk_javascript_code_extracts_functions(self):
        chunks = self.compressor.chunk_javascript_code(SAMPLE_JAVASCRIPT_CODE, "app.js")

        func_chunks = [c for c in chunks if c.chunk_type == "function"]
        assert len(func_chunks) >= 1

    def test_chunk_javascript_code_extracts_jsdoc(self):
        """A JSDoc comment is the docstring of the function that follows it."""
        chunks = self.compressor.chunk_javascript_code(SAMPLE_JAVASCRIPT_CODE, "app.js")

        docs = {c.name: c.docstring for c in chunks if c.chunk_type == "function"}
        assert "Main app component" in docs["App"]
        assert docs["increment"] is None

    def test_jsdoc_attaches_only_to_the_next_declaration(self):
        code = """
        /** unrelated */ const size = 1;
        function plain() {}
        /** fetches data */
        export default async function fetchData() {}
        /** formats data */
        export const formatData = (data) => { return data; };
        """
        chunks = self.compressor.chunk_javascript_code(code, "app.js")
        assert {c.name: c.docstring for c in chunks if c.chunk_type == "function"} == {
            "plain": None,
            "fetchData": "/** fetches data */",
            "formatData": "/** formats data */",
        }


class TestLineBasedChunking:
    def setup_method(self):
        with patch("src.code_compressor.EmbeddingManager"):
            self.compressor = CodeSemanticCompressor()

    def test_chunk_by_lines_creates_blocks(self):
        code = "\n".join([f"line {i}" for i in range(100)])
        chunks = self.compressor._chunk_by_lines(code, "test_file", lines_per_chunk=25)

        # 100 lines in chunks of 25 lines
        assert len(chunks) == 4
        assert all(c.chunk_type == "block" for c in chunks)

    def test_chunk_by_lines_respects_chunk_size(self):
        code = "\n".join([f"line {i}" for i in range(100)])
        chunks = self.compressor._chunk_by_lines(code, "test_file", lines_per_chunk=30)

        for i in range(3):
            chunk_lines = chunks[i].code.split("\n")
            assert len(chunk_lines) == 30

        # The last chunk contains the remaining 10 lines.
        last_chunk_lines = chunks[-1].code.split("\n")
        assert len(last_chunk_lines) == 10

    def test_chunk_by_lines_assigns_correct_line_numbers(self):
        code = "\n".join([f"line {i}" for i in range(100)])
        chunks = self.compressor._chunk_by_lines(code, "test_file", lines_per_chunk=25)

        assert chunks[0].start_line == 1
        assert chunks[0].end_line == 25

        assert chunks[1].start_line == 26
        assert chunks[1].end_line == 50

    def test_chunk_by_lines_handles_small_files(self):
        code = "line 1\nline 2\nline 3"
        chunks = self.compressor._chunk_by_lines(code, "small_file", lines_per_chunk=50)

        assert len(chunks) == 1
        assert chunks[0].end_line == 3


@patch("src.code_compressor.EmbeddingManager")
class TestCodeIngestion:
    def setup_method(self):
        self.mock_embedding_manager = Mock()
        self.mock_model = Mock()

        def encode_side_effect(texts, show_progress_bar=False):
            return np.random.rand(len(texts), 384)

        self.mock_model.encode.side_effect = encode_side_effect
        self.mock_embedding_manager.get_code_embedder.return_value = self.mock_model

    def test_ingest_python_code_file(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        stats = compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="test_py", filepath="test.py"
        )

        assert stats["file_id"] == "test_py"
        assert stats["language"] == "python"
        assert stats["total_chunks"] > 0
        assert stats["chunk_types"]["imports"] >= 1
        assert stats["chunk_types"]["functions"] >= 1
        assert stats["chunk_types"]["classes"] >= 1
        assert stats["graph_nodes"] > 0

        assert len(compressor.chunks) > 0

        assert "test_py" in compressor.graphs

    def test_ingest_javascript_code_file(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        stats = compressor.ingest_code_file(
            code=SAMPLE_JAVASCRIPT_CODE, file_id="app_js", filepath="app.js"
        )

        assert stats["file_id"] == "app_js"
        assert stats["language"] == "javascript"
        assert stats["total_chunks"] > 0

    def test_ingest_code_with_unknown_language(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        stats = compressor.ingest_code_file(
            code="some random text\nmore text\n", file_id="unknown", filepath="file.xyz"
        )

        assert stats["file_id"] == "unknown"
        assert stats["language"] == "unknown"
        assert stats["chunk_types"]["blocks"] > 0

    def test_ingest_code_without_filepath(self, mock_embedding_manager_class):
        """Without a path the language is unknown."""
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        stats = compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="no_path", filepath=None
        )

        assert stats["language"] == "unknown"

    def test_ingest_code_generates_embeddings(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="embed_test", filepath="test.py"
        )

        for chunk in compressor.chunks.values():
            assert chunk.embedding is not None
            assert chunk.embedding.shape == (384,)  # Dimension of the embeddings from the mock

    def test_ingest_code_builds_dependency_graph(self, mock_embedding_manager_class):
        """A function that calls another one has an edge to it."""
        mock_embedding_manager_class.return_value = self.mock_embedding_manager
        code = "def load():\n    return 1\n\n\ndef report():\n    return load()\n"

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(code=code, file_id="dep_test", filepath="test.py")

        edges = compressor._build_dependency_edges(list(compressor.chunks.values()))
        assert edges == [("dep_test::report", "dep_test::load")]
        assert compressor.graphs["dep_test"].has_edge(*edges[0])

    def test_ingest_code_calculates_importance_scores(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="importance_test", filepath="test.py"
        )

        for chunk in compressor.chunks.values():
            assert chunk.importance >= 0.0
            assert chunk.importance <= 1.0

    def test_ingest_code_stores_metadata(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        metadata = {"author": "test_user", "version": "1.0"}
        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE,
            file_id="meta_test",
            filepath="test.py",
            metadata=metadata,
        )

        assert compressor.file_metadata["meta_test"] == metadata


@patch("src.code_compressor.EmbeddingManager")
class TestCodeSkeleton:
    def setup_method(self):
        self.mock_embedding_manager = Mock()
        self.mock_model = Mock()

        def encode_side_effect(texts, show_progress_bar=False):
            return np.random.rand(len(texts), 384)

        self.mock_model.encode.side_effect = encode_side_effect
        self.mock_embedding_manager.get_code_embedder.return_value = self.mock_model

    def test_generate_code_skeleton_shows_imports(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="skel_test", filepath="test.py"
        )

        skeleton = compressor.generate_code_skeleton("skel_test")

        assert "IMPORTS" in skeleton
        assert "numpy" in skeleton or "sklearn" in skeleton

    def test_generate_code_skeleton_shows_top_chunks(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(code=SAMPLE_PYTHON_CODE, file_id="top_test", filepath="test.py")

        skeleton = compressor.generate_code_skeleton("top_test", show_top_n=2)

        assert "FUNCTION" in skeleton or "CLASS" in skeleton

    def test_generate_code_skeleton_includes_importance_scores(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="score_test", filepath="test.py"
        )

        # One of the two chunks can be the import chunk, which is listed without its importance.
        skeleton = compressor.generate_code_skeleton("score_test", show_top_n=2)

        # Functions and classes are listed with their importance.
        assert "importance:" in skeleton

    def test_generate_code_skeleton_shows_docstrings(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(code=SAMPLE_PYTHON_CODE, file_id="doc_test", filepath="test.py")

        skeleton = compressor.generate_code_skeleton("doc_test", show_top_n=5)
        assert "Doc: Preprocess input data for model training." in skeleton
        assert "Doc: Simple neural network implementation." in skeleton

    @pytest.mark.parametrize("kind, heading", [("def", "FUNCTION"), ("class", "CLASS")])
    def test_generate_code_skeleton_uses_the_first_docstring_sentence(
        self, mock_embedding_manager_class, kind, heading
    ):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager
        compressor = CodeSemanticCompressor()
        declaration = "def example():" if kind == "def" else "class example:"
        code = f'{declaration}\n    """First sentence.\n    More details."""\n    pass\n'
        compressor.ingest_code_file(code=code, file_id="doc_test", filepath="test.py")

        [chunk] = compressor.chunks.values()
        assert chunk.docstring == "First sentence.\nMore details."
        skeleton = compressor.generate_code_skeleton("doc_test", show_top_n=1)
        assert f"[{heading}] example " in skeleton
        assert "Doc: First sentence." in skeleton
        assert "More details." not in skeleton

    def test_generate_code_skeleton_without_docstrings(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager
        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(
            code="def plain():\n    pass\n", file_id="plain", filepath="test.py"
        )
        skeleton = compressor.generate_code_skeleton("plain", show_top_n=1)
        assert "[FUNCTION] plain " in skeleton
        assert "Doc:" not in skeleton

    def test_generate_code_skeleton_for_nonexistent_file(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        with pytest.raises(ValueError, match="not found"):
            compressor.generate_code_skeleton("nonexistent_file")


@patch("src.code_compressor.EmbeddingManager")
class TestCodeSearch:
    def setup_method(self):
        self.mock_embedding_manager = Mock()
        self.mock_model = Mock()

        self.embedding_map = {}

        def encode_side_effect(texts, show_progress_bar=False):
            embeddings = []
            for text in texts:
                # The same text always gets the same embedding.
                if text not in self.embedding_map:
                    self.embedding_map[text] = np.random.rand(384)
                embeddings.append(self.embedding_map[text])
            return np.array(embeddings)

        self.mock_model.encode.side_effect = encode_side_effect
        self.mock_embedding_manager.get_code_embedder.return_value = self.mock_model

    def test_search_code_returns_results(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="search_test", filepath="test.py"
        )

        results = compressor.search_code("neural network training", top_k=3)

        assert len(results) <= 3
        assert len(results) > 0

        for chunk_id, score in results:
            assert isinstance(chunk_id, str)
            assert 0.0 <= score <= 1.0

    def test_search_code_filters_by_file_id(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(code=SAMPLE_PYTHON_CODE, file_id="file1", filepath="test1.py")
        compressor.ingest_code_file(code=SAMPLE_PYTHON_CODE, file_id="file2", filepath="test2.py")

        results = compressor.search_code("data preprocessing", file_id="file1", top_k=5)

        for chunk_id, _score in results:
            assert chunk_id.startswith("file1::")

    def test_search_code_returns_sorted_results(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="sort_test", filepath="test.py"
        )

        results = compressor.search_code("machine learning", top_k=5)

        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)


@patch("src.code_compressor.EmbeddingManager")
class TestCodeChunkRetrieval:
    def setup_method(self):
        self.mock_embedding_manager = Mock()
        self.mock_model = Mock()

        def encode_side_effect(texts, show_progress_bar=False):
            return np.random.rand(len(texts), 384)

        self.mock_model.encode.side_effect = encode_side_effect
        self.mock_embedding_manager.get_code_embedder.return_value = self.mock_model

    def test_get_code_chunk_returns_full_code(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(code=SAMPLE_PYTHON_CODE, file_id="get_test", filepath="test.py")

        chunk_ids = list(compressor.chunks.keys())
        chunk_id = chunk_ids[0]

        result = compressor.get_code_chunk(chunk_id)

        chunk = compressor.chunks[chunk_id]
        assert chunk.chunk_type.upper() in result
        assert chunk.name in result
        assert "Code:" in result

    def test_get_code_chunk_includes_docstring(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="doc_get_test", filepath="test.py"
        )

        chunk_with_doc = next(
            (c for c in compressor.chunks.values() if c.docstring is not None), None
        )

        if chunk_with_doc:
            result = compressor.get_code_chunk(chunk_with_doc.chunk_id)
            assert "Documentation:" in result

    def test_get_code_chunk_shows_line_numbers(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="line_test", filepath="test.py"
        )

        chunk_id = list(compressor.chunks.keys())[0]
        result = compressor.get_code_chunk(chunk_id)

        assert "Lines:" in result

    def test_get_code_chunk_shows_dependencies(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()
        compressor.ingest_code_file(
            code=SAMPLE_PYTHON_CODE, file_id="dep_get_test", filepath="test.py"
        )

        chunk_with_deps = next((c for c in compressor.chunks.values() if c.dependencies), None)

        if chunk_with_deps:
            result = compressor.get_code_chunk(chunk_with_deps.chunk_id)
            assert "Dependencies:" in result

    def test_get_code_chunk_for_nonexistent_chunk(self, mock_embedding_manager_class):
        """An unknown chunk ID gives an error message instead of an exception."""
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        result = compressor.get_code_chunk("nonexistent_chunk_id")

        assert "not found" in result


@patch("src.code_compressor.EmbeddingManager")
class TestCodeCompressorEdgeCases:
    def setup_method(self):
        self.mock_embedding_manager = Mock()
        self.mock_model = Mock()

        def encode_side_effect(texts, show_progress_bar=False):
            return np.random.rand(len(texts), 384)

        self.mock_model.encode.side_effect = encode_side_effect
        self.mock_embedding_manager.get_code_embedder.return_value = self.mock_model

    def test_empty_code_file(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        stats = compressor.ingest_code_file(code="", file_id="empty", filepath="empty.py")

        assert stats["file_id"] == "empty"
        assert stats["total_chunks"] >= 0

    def test_code_with_only_comments(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        comment_only_code = "# This is a comment\n# Another comment\n# More comments"
        stats = compressor.ingest_code_file(
            code=comment_only_code, file_id="comments", filepath="comments.py"
        )

        assert stats["file_id"] == "comments"

    def test_very_long_code_file(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        functions = []
        for i in range(100):
            functions.append(f'''
def function_{i}(x):
    """Function number {i}"""
    return x + {i}
''')
        long_code = "\n".join(functions)

        stats = compressor.ingest_code_file(code=long_code, file_id="long_file", filepath="long.py")

        assert stats["total_chunks"] > 0
        assert stats["chunk_types"]["functions"] == 100

    def test_code_with_unicode_characters(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        unicode_code = '''
def greet(name):
    """Say hello in multiple languages"""
    return f"Hello {name}! 你好! こんにちは! 안녕하세요!"
'''

        stats = compressor.ingest_code_file(
            code=unicode_code, file_id="unicode", filepath="unicode.py"
        )

        assert stats["file_id"] == "unicode"
        assert stats["total_chunks"] > 0

    def test_search_with_no_chunks(self, mock_embedding_manager_class):
        mock_embedding_manager_class.return_value = self.mock_embedding_manager

        compressor = CodeSemanticCompressor()

        results = compressor.search_code("query")

        assert len(results) == 0
