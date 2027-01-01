"""Tests for CodeCompressionAdapter: skeletons, fidelity levels, search and deletion."""

import asyncio
from unittest.mock import Mock, patch
import numpy as np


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

            for node_id, desc in skeleton.node_map.items():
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
                node_ids=["src/util.py::process"], fidelity=FidelityLevel.STRUCTURE
            )

            # The STRUCTURE level uses inline code.
            assert "`" in result
            assert "process" in result


class TestValidateNodeIdsWithSlashesAndColons:
    """The file ID of a node is the text before ``::`` or before the last ``_n``."""

    def test_extract_file_id_from_code_node(self):
        node_id = "src/utils/helpers.py::format_data"

        if "::" in node_id:
            file_id = node_id.split("::")[0]
        elif "_n" in node_id:
            file_id = node_id.rsplit("_n", 1)[0]
        else:
            file_id = node_id

        assert file_id == "src/utils/helpers.py"

    def test_extract_file_id_from_text_node(self):
        node_id = "src/readme.md_n5"

        if "::" in node_id:
            file_id = node_id.split("::")[0]
        elif "_n" in node_id:
            file_id = node_id.rsplit("_n", 1)[0]
        else:
            file_id = node_id

        assert file_id == "src/readme.md"

    def test_file_id_with_underscores_in_name(self):
        node_id = "src/my_utils_helper_n3"

        # rsplit splits only at the last "_n".
        if "::" in node_id:
            file_id = node_id.split("::")[0]
        elif "_n" in node_id:
            file_id = node_id.rsplit("_n", 1)[0]
        else:
            file_id = node_id

        assert file_id == "src/my_utils_helper"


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
