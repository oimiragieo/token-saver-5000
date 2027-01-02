"""Tests for building the similarity graph in blocks.

The result must equal the edges from the full similarity matrix, and the peak memory for a
document with hundreds of chunks must stay below 2 GB instead of growing quadratically.
"""

import sys
import os
import tracemalloc

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.code_compressor import CodeSemanticCompressor
from src.semantic_compressor import SemanticCompressor, _SIMILARITY_BLOCK_SIZE, _MAX_GRAPH_CHUNKS


def _make_l2_normalised(n: int, dim: int = 64, seed: int = 42) -> np.ndarray:
    """Return `n` random unit vectors as a float32 array with `dim` columns."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return raw / norms


def _reference_edges(
    embeddings: np.ndarray,
    node_ids: list,
    threshold: float,
) -> set:
    """Return the edges from the full similarity matrix of scikit-learn.

    Weights are rounded to 5 decimal places, because the two calculations differ in the last float32
    digits.
    """
    sim_matrix = cosine_similarity(embeddings)
    n = len(node_ids)
    edges = set()
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i][j] > threshold:
                edges.add((node_ids[i], node_ids[j], round(float(sim_matrix[i][j]), 5)))
    return edges


def _blockwise_edges(
    embeddings: np.ndarray,
    node_ids: list,
    threshold: float,
    block_size: int = _SIMILARITY_BLOCK_SIZE,
    max_chunks: int = _MAX_GRAPH_CHUNKS,
) -> set:
    """Return the edges of `_build_similarity_edges` with weights rounded to 5 decimal places."""
    raw = SemanticCompressor._build_similarity_edges(
        embeddings=embeddings,
        node_ids=node_ids,
        similarity_threshold=threshold,
        block_size=block_size,
        max_chunks=max_chunks,
    )
    return {(src, dst, round(w, 5)) for src, dst, w in raw}


class TestBlockWiseEdgeEquivalence:
    """The calculation in blocks returns the same edges as the full similarity matrix."""

    @pytest.mark.parametrize("compressor", [SemanticCompressor, CodeSemanticCompressor])
    def test_order_and_strict_float32_cutoff_across_blocks(self, compressor):
        # float32(0.6) is slightly above the Python float 0.6. Rounding the cutoff loses edges.
        vectors = np.array(
            [[1, 0], [0, 1], [0.6, 0.8], [1, 0], [0, 0], [1, 0], [1, 0]], dtype=np.float32
        )
        ids = list("abcdefg")
        x, y = vectors[2].tolist()
        build = compressor._build_similarity_edges
        edges = build(vectors, ids, 0.6, block_size=2, max_chunks=6)
        assert edges == [
            ("a", "c", x),
            ("a", "d", 1.0),
            ("a", "f", 1.0),
            ("b", "c", y),
            ("c", "d", x),
            ("c", "f", x),
            ("d", "f", 1.0),
        ]
        assert all(type(weight) is float for _, _, weight in edges)
        assert build(vectors, ids, 1.0, block_size=3) == []

    @pytest.mark.parametrize("compressor", [SemanticCompressor, CodeSemanticCompressor])
    def test_missing_embedding_cannot_silently_truncate_graph(self, compressor):
        vectors = np.ones((2, 1))
        with pytest.raises(ValueError, match="embedding"):
            compressor._build_similarity_edges(vectors, ["a", "b", "c"], 0.5)

    def test_edges_match_reference_small_doc(self):
        n = 30
        embeddings = _make_l2_normalised(n, dim=64, seed=1)
        node_ids = [f"doc_n{i}" for i in range(n)]
        threshold = 0.5

        ref = _reference_edges(embeddings, node_ids, threshold)
        bw = _blockwise_edges(embeddings, node_ids, threshold)

        assert bw == ref, (
            f"Block-wise edge set differs from full-matrix reference.\n"
            f"Only in block-wise: {bw - ref}\n"
            f"Only in reference:  {ref - bw}"
        )

    def test_edges_match_reference_threshold_zero(self):
        """With a threshold of 0, all pairs with a positive similarity become edges."""
        n = 20
        embeddings = _make_l2_normalised(n, dim=32, seed=7)
        node_ids = [f"x_n{i}" for i in range(n)]
        threshold = 0.0

        ref = _reference_edges(embeddings, node_ids, threshold)
        bw = _blockwise_edges(embeddings, node_ids, threshold)

        assert bw == ref

    def test_edges_match_reference_threshold_one(self):
        """The similarity of different vectors does not exceed 1.0, so there are no edges."""
        n = 40
        embeddings = _make_l2_normalised(n, dim=64, seed=13)
        node_ids = [f"y_n{i}" for i in range(n)]
        threshold = 1.0

        ref = _reference_edges(embeddings, node_ids, threshold)
        bw = _blockwise_edges(embeddings, node_ids, threshold)

        assert bw == ref
        assert len(bw) == 0

    def test_edges_match_reference_block_size_1(self):
        n = 25
        embeddings = _make_l2_normalised(n, dim=64, seed=21)
        node_ids = [f"z_n{i}" for i in range(n)]
        threshold = 0.3

        ref = _reference_edges(embeddings, node_ids, threshold)
        bw = _blockwise_edges(embeddings, node_ids, threshold, block_size=1)

        assert bw == ref

    def test_edges_match_reference_block_size_larger_than_n(self):
        """A block size above the number of nodes gives a single block."""
        n = 15
        embeddings = _make_l2_normalised(n, dim=64, seed=99)
        node_ids = [f"w_n{i}" for i in range(n)]
        threshold = 0.4

        ref = _reference_edges(embeddings, node_ids, threshold)
        bw = _blockwise_edges(embeddings, node_ids, threshold, block_size=1000)

        assert bw == ref

    def test_weight_precision_matches_reference(self):
        """The weights agree with the reference to 5 decimal places."""
        n = 10
        embeddings = _make_l2_normalised(n, dim=128, seed=55)
        node_ids = [f"p_n{i}" for i in range(n)]
        threshold = 0.1

        ref = _reference_edges(embeddings, node_ids, threshold)
        bw = _blockwise_edges(embeddings, node_ids, threshold)

        # The tuples contain the weights.
        assert bw == ref

    def test_max_chunks_ceiling_limits_edges(self):
        """Nodes beyond max_chunks get no edges."""
        n = 60
        max_chunks = 20
        embeddings = _make_l2_normalised(n, dim=64, seed=77)
        node_ids = [f"c_n{i}" for i in range(n)]
        threshold = 0.0  # all pairs with a positive similarity get an edge

        bw = _blockwise_edges(embeddings, node_ids, threshold, max_chunks=max_chunks)

        for src, dst, _ in bw:
            src_idx = int(src.split("_n")[1])
            dst_idx = int(dst.split("_n")[1])
            assert src_idx < max_chunks, f"src={src} exceeds max_chunks={max_chunks}"
            assert dst_idx < max_chunks, f"dst={dst} exceeds max_chunks={max_chunks}"


@pytest.mark.slow
class TestGraphBuildingMemoryBound:
    @staticmethod
    def _make_large_text(target_chunks: int = 300) -> str:
        """Return a document of `target_chunks` paragraphs with about 70 words each."""
        paragraphs = []
        topics = [
            "quantum computing",
            "machine learning",
            "distributed systems",
            "graph algorithms",
            "natural language processing",
            "neural networks",
            "compiler design",
            "operating systems",
            "cryptography",
            "computer vision",
        ]
        for i in range(target_chunks):
            topic = topics[i % len(topics)]
            paragraphs.append(
                f"Paragraph {i} discusses {topic} in detail. "
                f"This paragraph covers the fundamentals of {topic} and explores "
                f"advanced techniques used in modern {topic} research. "
                f"Practitioners of {topic} rely on rigorous mathematical foundations "
                f"and empirical validation. The field of {topic} has grown rapidly "
                f"over the past decade, with new breakthroughs emerging regularly. "
                f"Understanding {topic} requires both theoretical insight and practical "
                f"experience with real-world systems and datasets in context {i}."
            )
        return "\n\n".join(paragraphs)

    def test_peak_memory_stays_under_2gb(self):
        """Ingesting 300 paragraphs allocates less than 2 GB, measured with tracemalloc."""
        text = self._make_large_text(target_chunks=300)

        tracemalloc.start()
        try:
            compressor = SemanticCompressor()
            compressor.ingest_file(text, "large_doc_oom_test")
        finally:
            _current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        peak_gb = peak / 1_000_000_000
        assert peak < 2_000_000_000, (
            f"Peak tracemalloc allocation was {peak_gb:.3f} GB — "
            f"exceeds 2 GB ceiling. Memory may grow quadratically."
        )

    def test_block_wise_helper_peak_memory_scales_subquadratically(self):
        """The similarity buffer holds one block of 256 rows instead of the full matrix."""
        dim = 384  # size of the embeddings of the default model
        node_ids_500 = [f"n{i}" for i in range(500)]
        emb_500 = _make_l2_normalised(500, dim=dim, seed=42)

        tracemalloc.start()
        SemanticCompressor._build_similarity_edges(
            embeddings=emb_500,
            node_ids=node_ids_500,
            similarity_threshold=0.5,
            block_size=256,
            max_chunks=_MAX_GRAPH_CHUNKS,
        )
        _curr, peak_500 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        node_ids_1000 = [f"n{i}" for i in range(1000)]
        emb_1000 = _make_l2_normalised(1000, dim=dim, seed=42)

        tracemalloc.start()
        SemanticCompressor._build_similarity_edges(
            embeddings=emb_1000,
            node_ids=node_ids_1000,
            similarity_threshold=0.5,
            block_size=256,
            max_chunks=_MAX_GRAPH_CHUNKS,
        )
        _curr, peak_1000 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Twice as many nodes must not need four times the memory. The similarity buffer
        # should grow about linearly, because the block size stays the same.
        assert peak_1000 < 4 * peak_500, (
            f"Peak memory scaled too aggressively: "
            f"N=500 -> {peak_500 / 1024:.0f} KB, "
            f"N=1000 -> {peak_1000 / 1024:.0f} KB  "
            f"(ratio {peak_1000 / peak_500:.1f}× — expected <4×). "
            f"Memory may grow quadratically."
        )
