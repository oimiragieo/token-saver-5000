"""Tests for CodeCompressionAdapter: skeletons, fidelity levels, search and deletion."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
import pytest
import os


class TestCodeSkeletonWithNodeMap:
    """Skeletons of code files have a node_map that describes each chunk."""

    def test_code_skeleton_has_populated_node_map(self):
        with (
            patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls,
            patch("src.code_compression_adapter.CodeSemanticCompressor"),
        ):

            mock_text = Mock()
            mock_text.graphs = {}
            mock_text.chunks = {}
            mock_text.model = Mock()
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter
            from src.semantic_compressor import SkeletonResponse

            adapter = CodeCompressionAdapter()

            mock_code = Mock()
            mock_code.graphs = {"src/main.py": Mock()}
            mock_code.count_words.return_value = 100
            mock_code.chunks = {
                "src/main.py::main": Mock(
                    name="main",
                    chunk_type="function",
                    start_line=1,
                    end_line=10,
                    docstring="Main entry point",
                ),
                "src/main.py::helper": Mock(
                    name="helper",
                    chunk_type="function",
                    start_line=12,
                    end_line=20,
                    docstring="Helper function",
                ),
            }
            mock_code.graphs["src/main.py"].nodes.return_value = [
                "src/main.py::main",
                "src/main.py::helper",
            ]
            adapter._code_compressor = mock_code
            adapter._code_file_ids.add("src/main.py")

            skeleton = adapter._convert_code_stats_to_skeleton(
                stats={
                    "total_chunks": 2,
                    "total_tokens": 100,
                    "compression_ratio": 5.0,
                },
                file_id="src/main.py",
            )

            assert isinstance(skeleton, SkeletonResponse)

            assert skeleton.node_map is not None
            assert len(skeleton.node_map) > 0

            assert "src/main.py::main" in skeleton.node_map
            assert "src/main.py::helper" in skeleton.node_map

    def test_code_skeleton_node_map_has_descriptive_values(self):
        """Each value contains the type or the name of its chunk."""
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            mock_text.graphs = {}
            mock_text.chunks = {}
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter()

            mock_code = Mock()
            mock_code.graphs = {"src/main.py": Mock()}
            mock_code.count_words.return_value = 100
            mock_chunk = Mock()
            mock_chunk.name = "main"
            mock_chunk.chunk_type = "function"
            mock_chunk.docstring = "A main function"  # A plain string supports slicing.
            mock_chunk.start_line = 1
            mock_chunk.end_line = 10
            mock_code.chunks = {"src/main.py::main": mock_chunk}
            mock_code.graphs["src/main.py"].nodes.return_value = ["src/main.py::main"]
            adapter._code_compressor = mock_code
            adapter._code_file_ids.add("src/main.py")

            skeleton = adapter._convert_code_stats_to_skeleton(
                stats={"total_chunks": 1, "total_tokens": 50, "compression_ratio": 2.0},
                file_id="src/main.py",
            )

            for _node_id, desc in skeleton.node_map.items():
                assert isinstance(desc, str)
                assert len(desc) > 0
                assert "function" in desc.lower() or "main" in desc.lower()


def test_search_filters_exact_file_before_ranking_and_skips_unused_models():
    from src.code_compression_adapter import CodeCompressionAdapter

    with patch("src.code_compression_adapter.SemanticCompressor") as text:
        adapter = CodeCompressionAdapter()
        text.return_value.model.encode.return_value = [np.array([1.0, 0.0])]
        text.return_value.chunks = {
            "notes_old_n0": Mock(embedding=np.array([1.0, 0.0])),
            "notes_n0": Mock(embedding=np.array([0.0, 1.0])),
            "notes_n1": Mock(embedding=None),
        }
        adapter._code_compressor = Mock(
            chunks={"notes_tools::main": Mock(embedding=np.array([1.0, 0.0]))}
        )
        assert adapter.search_semantic("q", file_id="notes", top_k=1) == ["notes_n0"]
        adapter._code_compressor.model.encode.assert_not_called()


def test_search_ranks_across_batches_and_uses_one_query_per_model():
    from src.code_compression_adapter import CodeCompressionAdapter

    with patch("src.code_compression_adapter.SemanticCompressor") as text:
        adapter = CodeCompressionAdapter()
        text.return_value.model.encode.return_value = [np.array([1.0, 0.0])]
        text.return_value.chunks = {
            f"notes_n{i}": Mock(embedding=np.array([0.0, 1.0])) for i in range(1100)
        }
        text.return_value.chunks["notes_n1100"] = Mock(embedding=np.array([1.0, 0.0]))
        code = adapter._code_compressor = Mock(
            chunks={"tools::run": Mock(embedding=np.array([1.0, 1.0, 0.0]))}
        )
        code.model.encode.return_value = [np.array([0.0, 1.0, 0.0])]
        assert adapter.search_semantic("q", top_k=3) == ["notes_n1100", "tools::run", "notes_n0"]
        text.return_value.model.encode.assert_called_once_with(["q"])
        code.model.encode.assert_called_once_with(["q"])


class TestFileIdWithSlashes:
    """A file_id may contain slashes, such as src/main.py."""

    def test_search_filters_text_nodes_correctly(self):
        """A file ID that is a prefix of another one only matches its own nodes."""
        from src.code_compression_adapter import CodeCompressionAdapter

        adapter = CodeCompressionAdapter()
        for file_id in ("src/module", "src/module.py", "other/file"):
            asyncio.run(
                adapter._text_compressor.ingest_file_async(f"Notes about {file_id}.", file_id)
            )

        results = adapter.search_semantic_with_scores("notes", file_id="src/module.py", top_k=5)

        assert [node_id for node_id, _ in results] == ["src/module.py_n0"]

    def test_search_filters_code_nodes_with_double_colon(self):
        """Only nodes of the given file are returned, not those of src/main_other.py."""
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            mock_text.chunks = {}
            mock_text.model = Mock()
            mock_text.model.encode.return_value = [np.array([0.2] * 384)]
            mock_text.graphs = {}
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter()

            mock_code = Mock()
            mock_code.chunks = {
                "src/main.py::main": Mock(embedding=np.array([0.1] * 384)),
                "src/main.py::helper": Mock(embedding=np.array([0.2] * 384)),
                "src/main_other.py::func": Mock(embedding=np.array([0.3] * 384)),
            }
            mock_code.model = Mock()
            mock_code.model.encode.return_value = [np.array([0.2] * 384)]
            adapter._code_compressor = mock_code

            results = adapter.search_semantic_with_scores(
                query="test query", file_id="src/main.py", top_k=5
            )

            node_ids = [r[0] for r in results]

            for node_id in node_ids:
                assert node_id.startswith("src/main.py::") or node_id.startswith(
                    "src/main.py_"
                ), f"Unexpected node: {node_id}"


class TestModulateRegionForCodeFiles:
    def test_modulate_code_returns_markdown_fences(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            mock_text.graphs = {}
            mock_text.chunks = {}
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter
            from src.semantic_compressor import FidelityLevel

            adapter = CodeCompressionAdapter()

            mock_code = Mock()
            mock_code.chunks = {
                "src/util.py::process": Mock(
                    name="process",
                    chunk_type="function",
                    start_line=1,
                    end_line=15,
                    docstring="Process data transformation",
                    code="def process(data):\n    return transformed",
                ),
            }
            adapter._code_compressor = mock_code

            result = adapter._modulate_code_region(
                node_ids=["src/util.py::process"], fidelity=FidelityLevel.RAW
            )

            assert "```" in result
            assert "process" in result

    def test_modulate_code_detailed_fidelity(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter
            from src.semantic_compressor import FidelityLevel

            adapter = CodeCompressionAdapter()

            mock_code = Mock()
            mock_code.chunks = {
                "src/util.py::process": Mock(
                    name="process",
                    chunk_type="function",
                    start_line=1,
                    end_line=15,
                    docstring="Process data transformation",
                    code="def process(data):\n    return transformed",
                ),
            }
            adapter._code_compressor = mock_code

            result = adapter._modulate_code_region(
                node_ids=["src/util.py::process"], fidelity=FidelityLevel.DETAILED
            )

            assert "```" in result

    def test_modulate_code_structure_fidelity(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter
            from src.semantic_compressor import FidelityLevel

            adapter = CodeCompressionAdapter()
            # Mock uses the argument `name` for itself, so the chunk is a simple object.
            chunk = SimpleNamespace(
                name="process",
                chunk_type="function",
                start_line=1,
                end_line=15,
                docstring="Process data transformation",
                code="def process(data):\n    return transformed",
            )
            adapter._code_compressor = Mock(chunks={"src/util.py::process": chunk})

            result = adapter._modulate_code_region(
                node_ids=["src/util.py::process"], fidelity=FidelityLevel.STRUCTURE
            )

        assert "- `process` (function, L1-15)" in result
        assert "Process data transformation" in result
        assert "return transformed" not in result


class TestValidateNodeIdsWithSlashesAndColons:
    """The file ID of a node is the text before ``::`` or before the last ``_n``."""


class TestSkeletonTokensDocumentation:
    """skeleton_tokens is a word count, which approximates the number of tokens."""

    def test_skeleton_tokens_is_word_count(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            mock_text.graphs = {}
            mock_text.chunks = {}
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter()

            mock_code = Mock()
            mock_code.graphs = {"test.py": Mock()}
            mock_code.count_words.return_value = 50
            mock_code.chunks = {
                "test.py::func": Mock(
                    name="func",
                    chunk_type="function",
                    start_line=1,
                    end_line=5,
                    docstring="Test function",
                )
            }
            mock_code.graphs["test.py"].nodes.return_value = ["test.py::func"]
            adapter._code_compressor = mock_code
            adapter._code_file_ids.add("test.py")

            skeleton = adapter._convert_code_stats_to_skeleton(
                stats={"total_chunks": 1, "total_tokens": 50, "compression_ratio": 2.0},
                file_id="test.py",
            )

            expected_word_count = len(skeleton.skeleton_text.split())
            assert skeleton.skeleton_tokens == expected_word_count
            # The ratio compares two word counts.
            assert skeleton.compression_ratio == 50 / expected_word_count


class TestFidelityLevelBalancedDoesNotExist:
    """The name "balanced" belongs to a profile, not to a fidelity level."""

    def test_balanced_fidelity_not_in_enum(self):
        from src.semantic_compressor import FidelityLevel

        assert not hasattr(FidelityLevel, "BALANCED")

        assert hasattr(FidelityLevel, "ABSTRACT")
        assert hasattr(FidelityLevel, "OUTLINE")
        assert hasattr(FidelityLevel, "STRUCTURE")
        assert hasattr(FidelityLevel, "DETAILED")
        assert hasattr(FidelityLevel, "RAW")


class TestDeletionDoesNotOverreach:
    """Deleting a document keeps the files whose IDs start with the same text."""

    def test_text_deletion_does_not_affect_similar_prefix(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            mock_text.graphs = {"src/mod": Mock(), "src/module.py": Mock()}
            mock_text.chunks = {
                "src/mod_old_n0": Mock(),
                "src/mod_n0": Mock(),
                "src/mod_n1": Mock(),
                "src/module.py_n0": Mock(),
                "src/module.py_n1": Mock(),
            }
            mock_text.file_metadata = {"src/mod": {}, "src/module.py": {}}
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter()

            result = adapter.delete_document("src/mod")

            assert result is True
            assert "src/mod" not in mock_text.graphs
            assert "src/module.py" in mock_text.graphs

            # The file ID of "src/mod_old_n0" is "src/mod_old", so this chunk stays.
            assert "src/mod_old_n0" in mock_text.chunks
            assert "src/mod_n0" not in mock_text.chunks
            assert "src/mod_n1" not in mock_text.chunks

            assert "src/module.py_n0" in mock_text.chunks
            assert "src/module.py_n1" in mock_text.chunks

    def test_code_deletion_does_not_affect_similar_prefix(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            mock_text.graphs = {}
            mock_text.chunks = {}
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter()

            mock_code = Mock()
            mock_code.graphs = {"src/mod.py": Mock(), "src/module.py": Mock()}
            mock_code.chunks = {
                "src/mod.py::main": Mock(),
                "src/mod.py::helper": Mock(),
                "src/module.py::process": Mock(),
                "src/module.py::run": Mock(),
            }
            mock_code.file_metadata = {"src/mod.py": {}, "src/module.py": {}}
            adapter._code_compressor = mock_code
            adapter._code_file_ids = {"src/mod.py", "src/module.py"}

            result = adapter.delete_document("src/mod.py")

            assert result is True
            assert "src/mod.py" not in mock_code.graphs
            assert "src/module.py" in mock_code.graphs

            assert "src/mod.py::main" not in mock_code.chunks
            assert "src/mod.py::helper" not in mock_code.chunks

            assert "src/module.py::process" in mock_code.chunks
            assert "src/module.py::run" in mock_code.chunks

            assert "src/module.py" in adapter._code_file_ids
            assert "src/mod.py" not in adapter._code_file_ids


class TestDeleteDocumentFromMemory:
    """delete_document_from_memory removes chunks from the underlying compressors.

    ``chunks``, ``graphs`` and ``file_metadata`` of the adapter return copies, so deleting
    from them would have no effect.
    """

    def test_property_chunks_returns_copy_not_reference(self):
        """Deleting from ``adapter.chunks`` does not change the compressor."""
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            real_chunks = {"doc1_n0": Mock(), "doc1_n1": Mock()}
            mock_text.chunks = real_chunks
            mock_text.graphs = {}
            mock_text.file_metadata = {}
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter()

            copy_a = adapter.chunks
            del copy_a["doc1_n0"]

            assert "doc1_n0" in mock_text.chunks, "chunks returned a reference, not a copy"

    def test_delete_document_from_memory_spares_prefix_sibling_documents(self):
        """Documents whose IDs start with the same text keep their chunks."""
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            # Only foo_n0 and foo_n1 belong to 'foo'. The other two documents share its prefix.
            real_chunks = {
                "foo_n0": Mock(),
                "foo_n1": Mock(),
                "foobar_n0": Mock(),
                "foo_bar_baz_n0": Mock(),
            }
            mock_text.chunks = real_chunks
            mock_text.graphs = {"foo": Mock(), "foobar": Mock()}
            mock_text.file_metadata = {"foo": {"size": 1}, "foobar": {"size": 2}}
            mock_text_cls.return_value = mock_text

            # 'foo::a' belongs to 'foo', and 'foobar::b' belongs to another document.
            mock_code = Mock()
            mock_code.chunks = {"foo::a": Mock(), "foobar::b": Mock()}
            mock_code.graphs = {}
            mock_code.file_metadata = {}

            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter()
            adapter._code_compressor = mock_code

            removed = adapter.delete_document_from_memory("foo")

            # foo_n0 and foo_n1 from the text compressor, and foo::a from the code compressor
            assert removed == 3, f"Expected 3 removed (foo's own), got {removed}"
            assert "foo_n0" not in mock_text.chunks
            assert "foo_n1" not in mock_text.chunks
            assert "foo::a" not in mock_code.chunks
            assert "foobar_n0" in mock_text.chunks, "foobar_n0 belongs to another document"
            assert (
                "foo_bar_baz_n0" in mock_text.chunks
            ), "foo_bar_baz_n0 belongs to another document"
            assert "foobar::b" in mock_code.chunks, "foobar::b belongs to another document"
            assert "foobar" in mock_text.graphs
            assert "foobar" in mock_text.file_metadata

    def test_delete_document_from_memory_mutates_real_underlying_dict(self):
        """Chunks are removed from the dictionary of the text compressor."""
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            real_chunks = {
                "my_doc_n0": Mock(),
                "my_doc_n1": Mock(),
                "other_doc_n0": Mock(),
            }
            real_graphs = {"my_doc": Mock(), "other_doc": Mock()}
            real_metadata = {"my_doc": {"size": 100}, "other_doc": {"size": 200}}
            mock_text.chunks = real_chunks
            mock_text.graphs = real_graphs
            mock_text.file_metadata = real_metadata
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter()

            assert hasattr(
                adapter, "delete_document_from_memory"
            ), "delete_document_from_memory() not found on CodeCompressionAdapter"

            removed = adapter.delete_document_from_memory("my_doc")

            assert removed == 2, f"Expected 2 removed, got {removed}"

            assert (
                "my_doc_n0" not in mock_text.chunks
            ), "my_doc_n0 still in underlying chunks after delete_document_from_memory"
            assert (
                "my_doc_n1" not in mock_text.chunks
            ), "my_doc_n1 still in underlying chunks after delete_document_from_memory"
            assert "my_doc" not in mock_text.graphs
            assert "my_doc" not in mock_text.file_metadata
            assert "other_doc_n0" in mock_text.chunks
            assert "other_doc" in mock_text.graphs
            assert "other_doc" in mock_text.file_metadata

    def test_delete_document_from_memory_with_code_compressor(self):
        """Chunks are removed from the code compressor as well."""
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            mock_text.chunks = {"code_file.py_n0": Mock()}
            mock_text.graphs = {}
            mock_text.file_metadata = {}
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter()

            mock_code = Mock()
            real_code_chunks = {
                "code_file.py::main": Mock(),
                "code_file.py::helper": Mock(),
                "other_file.py::run": Mock(),
            }
            real_code_graphs = {"code_file.py": Mock()}
            real_code_metadata = {"code_file.py": {}}
            mock_code.chunks = real_code_chunks
            mock_code.graphs = real_code_graphs
            mock_code.file_metadata = real_code_metadata
            adapter._code_compressor = mock_code
            adapter._code_file_ids = {"code_file.py"}

            removed = adapter.delete_document_from_memory("code_file.py")

            assert removed == 3, f"Expected 3 removed, got {removed}"

            assert "code_file.py::main" not in real_code_chunks
            assert "code_file.py::helper" not in real_code_chunks
            assert "other_file.py::run" in real_code_chunks
            assert "code_file.py" not in adapter._code_file_ids

    def test_list_documents_excludes_deleted_after_delete_from_memory(self):
        """A deleted document is missing from file_metadata."""
        with patch("src.code_compression_adapter.SemanticCompressor") as mock_text_cls:
            mock_text = Mock()
            real_chunks = {
                "keep_me_n0": Mock(),
                "keep_me_n1": Mock(),
                "delete_me_n0": Mock(),
                "delete_me_n1": Mock(),
            }
            real_graphs = {"keep_me": Mock(), "delete_me": Mock()}
            real_metadata = {
                "keep_me": {"created": "2026-01-01"},
                "delete_me": {"created": "2026-01-02"},
            }
            mock_text.chunks = real_chunks
            mock_text.graphs = real_graphs
            mock_text.file_metadata = real_metadata
            mock_text_cls.return_value = mock_text

            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter()

            file_ids_before = set(adapter.file_metadata.keys())
            assert "delete_me" in file_ids_before
            assert "keep_me" in file_ids_before

            adapter.delete_document_from_memory("delete_me")

            file_ids_after = set(adapter.file_metadata.keys())

            assert (
                "delete_me" not in file_ids_after
            ), "delete_me is still in file_metadata after delete_document_from_memory"
            assert "keep_me" in file_ids_after, "keep_me was incorrectly deleted"


def _make_code_chunk(
    name="func", chunk_type="function", code="def f(): pass", docstring="", start_line=1, end_line=5
):
    chunk = MagicMock()
    chunk.name = name
    chunk.chunk_type = chunk_type
    chunk.code = code
    chunk.docstring = docstring
    chunk.start_line = start_line
    chunk.end_line = end_line
    return chunk


class TestCodeCompressionAdapter:
    def _make_adapter(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as MockSC:
            with patch("src.code_compression_adapter.CodeSemanticCompressor"):
                mock_text = MockSC.return_value
                mock_text.graphs = {}
                mock_text.chunks = {}
                mock_text.file_metadata = {}
                mock_text.model = MagicMock()
                adapter = self._create_adapter_instance(MockSC)
                return adapter, mock_text

    def _create_adapter_instance(self, MockSC):
        from src.code_compression_adapter import CodeCompressionAdapter

        return CodeCompressionAdapter(preload_code_model=False)

    def test_load_code_compressor_success(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            with patch("src.code_compression_adapter.CodeSemanticCompressor") as MockCSC:
                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                mock_code = MockCSC.return_value
                result = adapter._load_code_compressor()
                assert result is mock_code
                assert adapter._code_model_available is True

    def test_load_code_compressor_already_loaded(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            with patch("src.code_compression_adapter.CodeSemanticCompressor") as MockCSC:
                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                adapter._load_code_compressor()
                result = adapter._load_code_compressor()
                assert result is not None
                assert MockCSC.call_count == 1

    def test_load_code_compressor_failure(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            with patch(
                "src.code_compression_adapter.CodeSemanticCompressor",
                side_effect=Exception("no torch"),
            ):
                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                result = adapter._load_code_compressor()
                assert result is None
                assert adapter._code_model_available is False
                assert adapter._code_model_error == "no torch"

    def test_load_code_compressor_already_failed(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            with patch(
                "src.code_compression_adapter.CodeSemanticCompressor", side_effect=Exception("err")
            ):
                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                adapter._load_code_compressor()
                result = (
                    adapter._load_code_compressor()
                )  # The second call does not load the model again.
                assert result is None

    @pytest.mark.asyncio
    async def test_ingest_file_async_text_path(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as MockSC:
            with patch("src.code_compression_adapter.CodeSemanticCompressor"):
                mock_text = MockSC.return_value
                mock_text.graphs = {}
                mock_text.chunks = {}
                mock_text.file_metadata = {}
                mock_text.ingest_file_async = AsyncMock(return_value="skeleton")
                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                result = await adapter.ingest_file_async("hello", "doc1", file_path="readme.txt")
                assert result == "skeleton"
                mock_text.ingest_file_async.assert_called_once()

    @pytest.mark.asyncio
    async def test_ingest_file_async_code_path(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as MockSC:
            with patch("src.code_compression_adapter.CodeSemanticCompressor") as MockCSC:
                mock_text = MockSC.return_value
                mock_text.graphs = {}
                mock_text.chunks = {}
                mock_text.file_metadata = {}
                mock_code = MockCSC.return_value
                mock_code.graphs = {"main.py": MagicMock()}
                mock_code.chunks = {}
                mock_code.file_metadata = {}
                mock_code.ingest_code_file.return_value = {
                    "total_chunks": 5,
                    "total_tokens": 200,
                    "compression_ratio": 3.0,
                }
                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                result = await adapter.ingest_file_async(
                    "def foo(): pass", "main.py", file_path="main.py"
                )
                assert result is not None
                assert "main.py" in adapter._code_file_ids

    @pytest.mark.asyncio
    async def test_ingest_file_async_code_fallback_to_text(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as MockSC:
            with patch(
                "src.code_compression_adapter.CodeSemanticCompressor",
                side_effect=Exception("no torch"),
            ):
                mock_text = MockSC.return_value
                mock_text.graphs = {}
                mock_text.chunks = {}
                mock_text.file_metadata = {}
                mock_text.ingest_file_async = AsyncMock(return_value="fallback")
                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                result = await adapter.ingest_file_async(
                    "def foo(): pass", "main.py", file_path="main.py"
                )
                assert result == "fallback"

    def test_generate_code_skeleton(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as MockSC:
            with patch("src.code_compression_adapter.CodeSemanticCompressor") as MockCSC:
                mock_text = MockSC.return_value
                mock_text.graphs = {}
                mock_text.chunks = {}
                mock_text.file_metadata = {}

                mock_code = MockCSC.return_value
                mock_graph = MagicMock()
                mock_graph.nodes.return_value = ["main.py::func1"]
                mock_code.graphs = {"main.py": mock_graph}
                mock_code.chunks = {}
                mock_code.file_metadata = {}

                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                adapter._load_code_compressor()
                adapter._code_file_ids.add("main.py")

                result = adapter._generate_code_skeleton("main.py")
                assert result is not None

    def test_generate_code_skeleton_not_found(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as MockSC:
            with patch(
                "src.code_compression_adapter.CodeSemanticCompressor", side_effect=Exception("err")
            ):
                mock_text = MockSC.return_value
                mock_text.graphs = {}
                mock_text.chunks = {}
                mock_text.file_metadata = {}
                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                with pytest.raises(ValueError, match="not found"):
                    adapter._generate_code_skeleton("nonexistent.py")

    def test_modulate_region_text_nodes(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as MockSC:
            with patch("src.code_compression_adapter.CodeSemanticCompressor"):
                mock_text = MockSC.return_value
                mock_text.graphs = {}
                mock_text.chunks = {"doc_n0": MagicMock()}
                mock_text.file_metadata = {}
                mock_text.modulate_region.return_value = "text content"
                from src.code_compression_adapter import CodeCompressionAdapter, FidelityLevel

                adapter = CodeCompressionAdapter(preload_code_model=False)
                result = adapter.modulate_region(["doc_n0"], FidelityLevel.STRUCTURE)
                assert result == "text content"

    def test_modulate_region_code_nodes(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as MockSC:
            with patch("src.code_compression_adapter.CodeSemanticCompressor") as MockCSC:
                mock_text = MockSC.return_value
                mock_text.graphs = {}
                mock_text.chunks = {}
                mock_text.file_metadata = {}

                mock_code = MockCSC.return_value
                mock_chunk = MagicMock()
                mock_chunk.name = "my_func"
                mock_chunk.chunk_type = "function"
                mock_chunk.start_line = 1
                mock_chunk.end_line = 10
                mock_chunk.docstring = "A function"
                mock_chunk.code = "def my_func():\n    pass"
                mock_code.chunks = {"file::my_func": mock_chunk}
                mock_code.graphs = {}
                mock_code.file_metadata = {}

                from src.code_compression_adapter import CodeCompressionAdapter, FidelityLevel

                adapter = CodeCompressionAdapter(preload_code_model=False)
                adapter._load_code_compressor()

                result = adapter.modulate_region(["file::my_func"], FidelityLevel.STRUCTURE)
                assert "my_func" in result

    def test_get_stats_aggregate(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as MockSC:
            with patch("src.code_compression_adapter.CodeSemanticCompressor") as MockCSC:
                mock_text = MockSC.return_value
                mock_text.graphs = {}
                mock_text.chunks = {}
                mock_text.file_metadata = {}
                mock_text.get_stats.return_value = {
                    "total_documents": 1,
                    "total_nodes": 10,
                    "total_tokens": 500,
                }

                mock_code = MockCSC.return_value
                mock_graph = MagicMock()
                mock_graph.nodes.return_value = ["f.py::func1"]
                mock_code.graphs = {"f.py": mock_graph}
                mock_code.chunks = {}
                mock_code.file_metadata = {}

                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                adapter._load_code_compressor()
                adapter._code_file_ids.add("f.py")

                stats = adapter.get_stats()
                assert stats["text_documents"] == 1
                assert stats["code_model_available"] is True

    def test_get_stats_specific_code_file(self):
        with patch("src.code_compression_adapter.SemanticCompressor") as MockSC:
            with patch("src.code_compression_adapter.CodeSemanticCompressor") as MockCSC:
                mock_text = MockSC.return_value
                mock_text.graphs = {}
                mock_text.chunks = {}
                mock_text.file_metadata = {}

                mock_code = MockCSC.return_value
                mock_chunk = MagicMock()
                mock_chunk.start_line = 1
                mock_chunk.end_line = 20
                mock_chunk.chunk_type = "function"
                mock_graph = MagicMock()
                mock_graph.nodes.return_value = ["app.py::main"]
                mock_graph.number_of_edges.return_value = 3
                mock_code.graphs = {"app.py": mock_graph}
                mock_code.chunks = {"app.py::main": mock_chunk}
                mock_code.file_metadata = {"app.py": {"language": "python"}}

                from src.code_compression_adapter import CodeCompressionAdapter

                adapter = CodeCompressionAdapter(preload_code_model=False)
                adapter._load_code_compressor()
                adapter._code_file_ids.add("app.py")

                stats = adapter.get_stats("app.py")
                assert stats["type"] == "code"
                assert stats["total_nodes"] == 1
                assert stats["total_lines"] == 19


class TestCodeCompressionAdapterProperties:
    def test_graphs_with_code_compressor(self):
        import networkx as nx

        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._text_compressor = MagicMock()
            adapter._text_compressor.graphs = {"text_doc": nx.Graph()}
            adapter._code_compressor = MagicMock()
            adapter._code_compressor.graphs = {"code_doc": nx.Graph()}
            result = adapter.graphs
            assert "text_doc" in result
            assert "code_doc" in result

    def test_chunks_with_code_compressor(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._text_compressor = MagicMock()
            adapter._text_compressor.chunks = {"t1": "text_chunk"}
            adapter._code_compressor = MagicMock()
            adapter._code_compressor.chunks = {"c1": "code_chunk"}
            result = adapter.chunks
            assert "t1" in result
            assert "c1" in result

    def test_file_metadata_with_code_compressor(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._text_compressor = MagicMock()
            adapter._text_compressor.file_metadata = {"t1": {}}
            adapter._code_compressor = MagicMock()
            adapter._code_compressor.file_metadata = {"c1": {"lang": "python"}}
            result = adapter.file_metadata
            assert "c1" in result

    def test_model_property(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._text_compressor = MagicMock()
            adapter._text_compressor.model = "mock_model"
            assert adapter.model == "mock_model"

    def test_is_code_model_available_not_tried(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._code_model_available = None
            adapter._code_compressor = None
            adapter._code_model_name = "test"
            adapter._code_similarity_threshold = 0.7
            adapter._code_model_error = None
            with patch.object(adapter, "_load_code_compressor", return_value=None):
                assert adapter.is_code_model_available() is False

    def test_is_code_model_available_already_tried(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._code_model_available = True
            assert adapter.is_code_model_available() is True

    def test_get_code_model_status(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._code_model_available = True
            adapter._code_compressor = MagicMock()
            adapter._code_model_name = "codebert"
            adapter._code_model_error = None
            adapter._code_file_ids = {"a.py", "b.py"}
            status = adapter.get_code_model_status()
            assert status["available"] is True
            assert status["code_files_ingested"] == 2

    @pytest.mark.parametrize(("value", "loads"), [("true", 1), ("false", 0)])
    def test_preload_code_model_env(self, value, loads):
        from src.code_compression_adapter import CodeCompressionAdapter

        with patch("src.code_compression_adapter.SemanticCompressor"):
            with patch.dict(os.environ, {"PRELOAD_CODE_MODEL": value}):
                with patch.object(CodeCompressionAdapter, "_load_code_compressor") as load:
                    CodeCompressionAdapter()

        assert load.call_count == loads


class TestCodeCompressionAdapterSkeleton:
    def test_generate_skeleton_routes_to_code(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._text_compressor = MagicMock()
            adapter._code_compressor = MagicMock()
            adapter._code_file_ids = {"main.py"}
            mock_result = MagicMock()
            with patch.object(adapter, "_generate_code_skeleton", return_value=mock_result):
                result = adapter._generate_skeleton("main.py")
                assert result == mock_result

    def test_generate_skeleton_routes_to_text(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._text_compressor = MagicMock()
            adapter._code_compressor = None
            adapter._code_file_ids = set()
            adapter._generate_skeleton("readme.md")
            adapter._text_compressor._generate_skeleton.assert_called_once_with("readme.md")

    def test_convert_code_stats_skeleton_with_chunks(self):
        import networkx as nx

        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._text_compressor = MagicMock()

            graph = nx.Graph()
            graph.add_node("main.py::imports")
            graph.add_node("main.py::MyClass")
            graph.add_node("main.py::my_func")
            graph.add_node("main.py::block1")

            import_chunk = _make_code_chunk("os_import", "import")
            class_chunk = _make_code_chunk(
                "MyClass", "class", docstring="A class for testing things"
            )
            func_chunk = _make_code_chunk("my_func", "function", docstring="")
            block_chunk = _make_code_chunk("", "block")
            block_chunk.name = ""

            code_compressor = MagicMock()
            code_compressor.graphs = {"main.py": graph}
            code_compressor.chunks = {
                "main.py::imports": import_chunk,
                "main.py::MyClass": class_chunk,
                "main.py::my_func": func_chunk,
                "main.py::block1": block_chunk,
            }
            code_compressor.file_metadata = {"main.py": {"language": "python"}}
            adapter._code_compressor = code_compressor

            stats = {
                "total_chunks": 4,
                "total_tokens": 100,
                "compression_ratio": 2.0,
            }
            result = adapter._convert_code_stats_to_skeleton(stats, "main.py")
            assert result.file_id == "main.py"
            assert "Imports" in result.skeleton_text
            assert "Classes" in result.skeleton_text
            assert "Code Blocks" in result.skeleton_text


class TestCodeCompressionAdapterCodeNodes:
    def test_modulate_code_region_no_compressor(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._code_compressor = None
            from src.semantic_compressor import FidelityLevel

            result = adapter._modulate_code_region(["n1"], FidelityLevel.RAW)
            assert "Error" in result

    def test_modulate_code_region_skip_missing(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._code_compressor = MagicMock()
            adapter._code_compressor.chunks = {}
            from src.semantic_compressor import FidelityLevel

            result = adapter._modulate_code_region(["missing_node"], FidelityLevel.RAW)
            assert result == ""

    def test_modulate_code_region_detailed_with_long_code(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            code_compressor = MagicMock()
            long_code = "\n".join([f"line {i}" for i in range(20)])
            chunk = _make_code_chunk("big_func", "function", code=long_code, docstring="docs")
            code_compressor.chunks = {"f1::big_func": chunk}
            adapter._code_compressor = code_compressor
            from src.semantic_compressor import FidelityLevel

            result = adapter._modulate_code_region(["f1::big_func"], FidelityLevel.DETAILED)
            assert "..." in result

    def test_modulate_code_region_abstract(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            chunk = _make_code_chunk("small_func", "function")
            code_compressor = MagicMock()
            code_compressor.chunks = {"f1::small_func": chunk}
            adapter._code_compressor = code_compressor
            from src.semantic_compressor import FidelityLevel

            result = adapter._modulate_code_region(["f1::small_func"], FidelityLevel.ABSTRACT)
            assert "small_func" in result

    def test_search_semantic_delegates(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            with patch.object(
                adapter, "search_semantic_with_scores", return_value=[("n1", 0.9), ("n2", 0.8)]
            ):
                result = adapter.search_semantic("test query", top_k=2)
                assert result == ["n1", "n2"]

    def test_generate_summary_delegates(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._text_compressor = MagicMock()
            adapter._text_compressor._generate_summary.return_value = "summary"
            assert adapter._generate_summary("text") == "summary"

    def test_get_stats_code_file(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._text_compressor = MagicMock()
            adapter._code_file_ids = {"main.py"}
            adapter._code_compressor = MagicMock()
            with patch.object(adapter, "_get_code_stats", return_value={"type": "code"}):
                result = adapter.get_stats("main.py")
                assert result["type"] == "code"

    def test_cleanup(self):
        with patch("src.code_compression_adapter.SemanticCompressor"):
            from src.code_compression_adapter import CodeCompressionAdapter

            adapter = CodeCompressionAdapter.__new__(CodeCompressionAdapter)
            adapter._executor = MagicMock()
            adapter.cleanup()
            adapter._executor.shutdown.assert_called_once_with(wait=False)
