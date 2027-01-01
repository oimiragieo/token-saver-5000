"""Tests for building the code similarity graph in blocks.

The edges must equal those from the full similarity matrix, also for embeddings that are not
normalized, and the peak memory must not grow quadratically. ``_build_similarity_edges`` works
on arrays, so no model is needed. tests/test_graph_memory_bound.py covers the text compressor.
"""

import tracemalloc

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.code_compressor import (
    CodeSemanticCompressor,
    _MAX_GRAPH_CHUNKS,
    _SIMILARITY_BLOCK_SIZE,
)


def _emb(n, dim=768, seed=42, normalised=True):
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n, dim)).astype(np.float32)
    if not normalised:
        return raw
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def _reference_edges(embeddings, chunk_ids, threshold):
    """Edges from the full similarity matrix, with weights rounded to 5 decimal places."""
    sim = cosine_similarity(embeddings)
    n = len(chunk_ids)
    return {
        (chunk_ids[i], chunk_ids[j], round(float(sim[i][j]), 5))
        for i in range(n)
        for j in range(i + 1, n)
        if sim[i][j] > threshold
    }


def _blockwise_edges(
    embeddings,
    chunk_ids,
    threshold,
    block_size=_SIMILARITY_BLOCK_SIZE,
    max_chunks=_MAX_GRAPH_CHUNKS,
):
    raw = CodeSemanticCompressor._build_similarity_edges(
        embeddings=embeddings,
        chunk_ids=chunk_ids,
        similarity_threshold=threshold,
        block_size=block_size,
        max_chunks=max_chunks,
    )
    return {(src, dst, round(w, 5)) for src, dst, w in raw}


class TestCodeBlockWiseEdgeEquivalence:
    def test_edges_match_reference_normalised(self):
        n = 30
        e = _emb(n, seed=1, normalised=True)
        ids = [f"file.py::chunk_{i}" for i in range(n)]
        ref = _reference_edges(e, ids, 0.70)
        assert _blockwise_edges(e, ids, 0.70) == ref

    def test_edges_match_reference_NON_normalised(self):
        # CodeBERT embeddings are not normalized, so the helper must normalize them.
        n = 25
        e = _emb(n, seed=2, normalised=False)
        assert not np.allclose(np.linalg.norm(e, axis=1), 1.0)
        ids = [f"file.py::chunk_{i}" for i in range(n)]
        ref = _reference_edges(e, ids, 0.10)
        assert _blockwise_edges(e, ids, 0.10) == ref

    def test_edges_match_reference_threshold_zero(self):
        n = 20
        e = _emb(n, dim=64, seed=7)
        ids = [f"x::n{i}" for i in range(n)]
        assert _blockwise_edges(e, ids, 0.0) == _reference_edges(e, ids, 0.0)

    def test_edges_match_reference_block_size_1(self):
        n = 25
        e = _emb(n, dim=64, seed=21)
        ids = [f"z::n{i}" for i in range(n)]
        assert _blockwise_edges(e, ids, 0.3, block_size=1) == _reference_edges(e, ids, 0.3)

    def test_max_chunks_ceiling_limits_edges(self):
        # Only the first max_chunks chunks are compared.
        n, cap = 60, 20
        e = _emb(n, dim=64, seed=77)
        ids = [f"c::n{i}" for i in range(n)]
        bw = _blockwise_edges(e, ids, 0.0, max_chunks=cap)
        for src, dst, _w in bw:
            assert int(src.split("::n")[1]) < cap
            assert int(dst.split("::n")[1]) < cap

    def test_single_chunk_returns_no_edges(self):
        e = _emb(1, dim=64, seed=5)
        assert (
            CodeSemanticCompressor._build_similarity_edges(
                embeddings=e, chunk_ids=["only::n0"], similarity_threshold=0.5
            )
            == []
        )


class TestCodeGraphBuildingMemoryBound:
    def test_peak_memory_scales_subquadratically(self):
        dim = 768
        tracemalloc.start()
        CodeSemanticCompressor._build_similarity_edges(
            embeddings=_emb(500, dim=dim),
            chunk_ids=[f"n{i}" for i in range(500)],
            similarity_threshold=0.5,
            block_size=256,
            max_chunks=_MAX_GRAPH_CHUNKS,
        )
        _c, peak_500 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        CodeSemanticCompressor._build_similarity_edges(
            embeddings=_emb(1000, dim=dim),
            chunk_ids=[f"n{i}" for i in range(1000)],
            similarity_threshold=0.5,
            block_size=256,
            max_chunks=_MAX_GRAPH_CHUNKS,
        )
        _c, peak_1000 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Twice as many nodes must not need four times the memory.
        assert peak_1000 < 4 * peak_500, (
            f"N=500->{peak_500 // 1024}KB N=1000->{peak_1000 // 1024}KB "
            f"ratio {peak_1000 / peak_500:.1f}x (expected <4x), so memory may grow quadratically"
        )

    def test_blockwise_below_full_matrix(self):
        dim, n = 768, 1200
        e = _emb(n, dim=dim, seed=99)
        tracemalloc.start()
        cosine_similarity(e)
        _c, peak_full = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        CodeSemanticCompressor._build_similarity_edges(
            embeddings=e,
            chunk_ids=[f"n{i}" for i in range(n)],
            similarity_threshold=0.5,
            block_size=256,
            max_chunks=_MAX_GRAPH_CHUNKS,
        )
        _c, peak_bw = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak_bw < peak_full
