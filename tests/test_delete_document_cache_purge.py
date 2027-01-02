from src.semantic_compressor import SemanticCompressor
from src.semantic_compressor_types import CompressorState
from src.code_compression_adapter import CodeCompressionAdapter


def test_semantic_compressor_purge_document_caches():
    """Only the cached values of the given document are removed."""
    compressor = object.__new__(SemanticCompressor)
    CompressorState.__init__(compressor)
    compressor._baseline_skeleton_cache = {"doc_1": "skeleton_1", "doc_2": "skeleton_2"}
    compressor._baseline_skeleton_stats = {
        "doc_1": {"skeleton_tokens": 10, "ratio": 0.5},
        "doc_2": {"skeleton_tokens": 20, "ratio": 0.4},
    }
    compressor._pagerank_cache = {
        "pagerank_doc_1_abc123": {"node1": 0.5},
        "pagerank_doc_1_old_abc123": {"node3": 0.6},
        "pagerank_doc_2_def456": {"node2": 0.8},
    }

    assert hasattr(
        compressor, "purge_document_caches"
    ), "purge_document_caches missing on SemanticCompressor"
    compressor.purge_document_caches("doc_1")

    assert "doc_1" not in compressor._baseline_skeleton_cache
    assert "doc_1" not in compressor._baseline_skeleton_stats
    assert "pagerank_doc_1_abc123" not in compressor._pagerank_cache
    assert "pagerank_doc_1_old_abc123" in compressor._pagerank_cache

    assert "doc_2" in compressor._baseline_skeleton_cache
    assert "doc_2" in compressor._baseline_skeleton_stats
    assert "pagerank_doc_2_def456" in compressor._pagerank_cache


def test_code_compression_adapter_deletes_document_caches():
    """Deleting a document also removes its cached skeleton, statistics and PageRank values."""
    tc = object.__new__(SemanticCompressor)
    CompressorState.__init__(tc)
    tc.chunks = {}
    tc.graphs = {}
    tc.file_metadata = {}
    tc._file_skeleton_ratio_overrides = {}
    tc._baseline_skeleton_cache = {"doc_1": "skeleton_1"}
    tc._baseline_skeleton_stats = {"doc_1": {"skeleton_tokens": 10, "ratio": 0.5}}
    tc._pagerank_cache = {"pagerank_doc_1_abc": {"node1": 0.5}}

    adapter = object.__new__(CodeCompressionAdapter)
    adapter._text_compressor = tc
    adapter._code_compressor = None
    adapter._code_file_ids = set()

    adapter.delete_document_from_memory("doc_1")

    assert "doc_1" not in tc._baseline_skeleton_cache
    assert "doc_1" not in tc._baseline_skeleton_stats
    assert "pagerank_doc_1_abc" not in tc._pagerank_cache
