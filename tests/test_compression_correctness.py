"""Correctness of ingestion, retrieval, statistics and the embedding fallback."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from tests.search_ranking_helpers import restore_search_ranking, set_search_ranking


class _FakeEmbedder:
    """Deterministic embeddings whose seed is the sum of the character codes."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for text in texts:
            seed = sum(ord(c) for c in text) % (2**31)
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(8).astype(np.float32)
            norm = np.linalg.norm(v)
            vecs.append(v / max(norm, 1e-9))
        return np.array(vecs, dtype=np.float32)


@pytest.fixture()
def fake_embedder():
    return _FakeEmbedder()


def _make_compressor_with_chunks(
    chunks: dict[str, dict[str, Any]],
    embedder: _FakeEmbedder,
) -> Any:
    """Return a SemanticCompressor with the given chunks and without a real model."""
    from src.semantic_compressor import SemanticCompressor, SemanticNode
    from src.semantic_compressor_types import CompressorState

    compressor = object.__new__(SemanticCompressor)
    CompressorState.__init__(compressor)
    compressor.model = embedder
    compressor.embedding_model = "test-model"
    compressor.chunks = {}
    for node_id, data in chunks.items():
        node = object.__new__(SemanticNode)
        node.text = data["text"]
        node.importance = data.get("importance", 0.5)
        node.metadata = {"tokens": len(data["text"].split()), "entities": []}
        node.embedding = embedder.encode([data["text"]])[0]
        compressor.chunks[node_id] = node
    compressor.graphs = {}
    compressor._access_tracker = None
    return compressor


# ---------------------------------------------------------------------------
# Sufficiency threshold with BM25 and rank fusion (GOTCONTEXT_SEARCH_RANKING=hybrid)
# ---------------------------------------------------------------------------


class TestRrfSufficiencyReachable:
    """retrieve_evidence() can report sufficient evidence with the ranker path hybrid.

    Fused scores are at most 2/61, so they cannot be compared with the cosine threshold of 0.35.
    """

    def test_rrf_sufficient_reachable(self, fake_embedder):
        chunks = {
            # This text equals the query, so it has the best rank in both rankings.
            "doc_a_n0": {"text": "python fastapi async endpoint routing", "importance": 0.5},
            "doc_a_n1": {"text": "database migration alembic postgresql", "importance": 0.5},
            "doc_a_n2": {"text": "redis cache invalidation strategy ttl", "importance": 0.5},
        }
        compressor = _make_compressor_with_chunks(chunks, fake_embedder)

        orig = set_search_ranking("hybrid")
        try:
            evidence = compressor.retrieve_evidence(
                query="python fastapi async endpoint routing",
                file_id="doc_a",
                top_k=3,
            )
            # The fused score of about 0.03 must not be compared with the cosine threshold of 0.35.
            assert evidence.sufficient is True, (
                "With the hybrid ranking, a high-relevance query must be able to report "
                f"sufficient=True; got best_score={evidence.best_score!r} "
                f"threshold={evidence.threshold!r}"
            )
        finally:
            restore_search_ranking(orig)

    def test_rrf_irrelevant_query_reports_insufficient(self, fake_embedder):
        """An unrelated query reports sufficient=False when rank fusion is enabled.

        A fused score expresses the rank, not the relevance: the first node of any document
        scores at least 1/61. Sufficiency must therefore compare the cosine similarity of the
        first node with min_similarity.
        """
        chunks = {
            "doc_a_n0": {"text": "python fastapi async endpoint routing", "importance": 0.5},
            "doc_a_n1": {"text": "database migration alembic postgresql", "importance": 0.5},
            "doc_a_n2": {"text": "redis cache invalidation strategy ttl", "importance": 0.5},
        }
        compressor = _make_compressor_with_chunks(chunks, fake_embedder)

        orig = set_search_ranking("hybrid")
        try:
            evidence = compressor.retrieve_evidence(
                query="zzzqqq gibberish nonsense xylophone quasar wibble",
                file_id="doc_a",
                top_k=3,
                # No pair of fake embeddings reaches this similarity.
                min_similarity=0.999,
            )
            assert evidence.sufficient is False, (
                "With the hybrid ranking, an irrelevant low-cosine query must report "
                f"sufficient=False; got best_score={evidence.best_score!r} "
                f"threshold={evidence.threshold!r}. The sufficiency gate is "
                "thresholding on the RRF fusion score (rank position), not the "
                "dense cosine magnitude."
            )
        finally:
            restore_search_ranking(orig)

    def test_cosine_threshold_unchanged_under_path_a(self, fake_embedder):
        """The vector ranking compares the cosine similarity with min_similarity."""
        chunks = {
            "doc_a_n0": {"text": "alpha beta gamma", "importance": 0.5},
            "doc_a_n1": {"text": "delta epsilon zeta", "importance": 0.5},
        }
        compressor = _make_compressor_with_chunks(chunks, fake_embedder)

        orig = set_search_ranking("vector")
        try:
            evidence = compressor.retrieve_evidence(
                query="completely unrelated xylophone quasar",
                file_id="doc_a",
                top_k=2,
                min_similarity=0.99,  # Higher than the similarity of the query to both texts
            )
            assert evidence.sufficient is False
            assert evidence.threshold == 0.99
        finally:
            restore_search_ranking(orig)


# ---------------------------------------------------------------------------
# MIG re-ranking must not change the importance that nodes share
# ---------------------------------------------------------------------------


class TestMigDoesNotMutateImportance:
    def test_fresh_importance_per_query(self):
        """The importance from PageRank is the same before and after a query with MIG re-ranking."""
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        doc = (
            "# Authentication\n\n"
            "The login flow validates the bearer token against the JWKS endpoint. "
            "Sessions are issued as signed JWTs with a short TTL.\n\n"
            "# Billing\n\n"
            "Polar is the merchant of record. Checkout and webhooks are Svix-signed. "
            "Overage metering runs nightly via a cron sweep.\n\n"
            "# Storage\n\n"
            "Postgres with pgvector holds the semantic cache entries and HNSW index."
        )
        file_id = "p1_4_doc"
        compressor.ingest_file(doc, file_id)

        before = {nid: n.importance for nid, n in compressor.chunks.items()}

        compressor.read_skeleton(file_id, query="authentication token", selection_strategy="mig")

        after = {nid: n.importance for nid, n in compressor.chunks.items()}

        assert after == before, (
            "MIG re-ranking corrupted shared node.importance in place. "
            "Compute a query-local importance_override instead of writing node.importance."
        )

    def test_second_query_not_poisoned_by_first(self):
        """Two queries in a row leave the importance of the nodes unchanged."""
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        doc = (
            "# Authentication\n\n"
            "Login validates the bearer token against the JWKS endpoint.\n\n"
            "# Billing\n\n"
            "Polar checkout and Svix-signed webhooks drive plan changes.\n\n"
            "# Storage\n\n"
            "Postgres with pgvector holds the semantic cache entries."
        )
        file_id = "p1_4_doc_b"
        compressor.ingest_file(doc, file_id)

        baseline = {nid: n.importance for nid, n in compressor.chunks.items()}

        compressor.read_skeleton(file_id, query="authentication token", selection_strategy="mig")
        compressor.read_skeleton(file_id, query="billing webhooks", selection_strategy="mig")

        after = {nid: n.importance for nid, n in compressor.chunks.items()}
        assert after == baseline, "Sequential MIG queries poisoned node.importance."


# ---------------------------------------------------------------------------
# Isolation of file IDs that share a prefix
# ---------------------------------------------------------------------------


class TestFileIdPrefixIsolation:
    def test_file_id_prefix_isolation(self):
        """Nodes of the document 'foobar' never appear in results for 'foo'."""
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        foo_text = (
            "Foo service handles authentication tokens and session lifetimes. "
            "It exposes a login endpoint and a refresh endpoint for clients."
        )
        foobar_text = (
            "Foobar analytics pipeline aggregates billing events and emits "
            "Prometheus counters for the dashboard. Completely unrelated to foo."
        )
        compressor.ingest_file(foo_text, "foo")
        compressor.ingest_file(foobar_text, "foobar")

        skeleton = compressor.read_skeleton("foo")
        assert "foobar_n" not in skeleton, "foo skeleton leaked foobar_* nodes"

        results = compressor.search_semantic_with_scores(
            "billing analytics dashboard", file_id="foo", top_k=10
        )
        leaked = [nid for nid, _ in results if nid.startswith("foobar")]
        assert leaked == [], f"foo-scoped search leaked foobar nodes: {leaked}"

        stats = compressor.get_stats("foo")
        foobar_node_count = sum(1 for nid in compressor.chunks if nid.startswith("foobar"))
        assert foobar_node_count > 0
        assert stats["total_nodes"] == sum(
            1 for nid in compressor.chunks if nid.startswith("foo_n")
        ), "get_stats('foo') counted foobar_* nodes due to prefix collision"

    def test_diff_reingest_does_not_touch_sibling_prefix(self):
        """The comparison with a new version of 'foo' ignores the chunks of 'foobar'."""
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        compressor.ingest_file("foo alpha content one two three four five", "foo")
        compressor.ingest_file("foobar beta content six seven eight nine ten", "foobar")

        foobar_nodes_before = {nid for nid in compressor.chunks if nid.startswith("foobar_n")}
        diff_stats = compressor._compute_diff_stats("foo", "foo alpha content one two three")
        foobar_texts = {compressor.chunks[nid].text for nid in foobar_nodes_before}
        assert not (
            set(diff_stats["preserved"].keys()) & foobar_texts
        ), "diff stats for 'foo' preserved 'foobar' chunk text (prefix collision)"

    @pytest.mark.asyncio
    async def test_prune_by_relevance_handler_excludes_prefix_sibling(self):
        """handle_prune_by_relevance selects nodes by file ID, not by a shared prefix."""
        from types import SimpleNamespace
        from unittest.mock import Mock

        from src.handlers import compression_handlers as ch

        compressor = Mock()
        compressor.graphs = {"report": object(), "report_archive": object()}
        compressor.chunks = {
            "report_n0": SimpleNamespace(embedding=np.array([1.0, 0.0], dtype=np.float32)),
            "report_n1": SimpleNamespace(embedding=np.array([0.0, 1.0], dtype=np.float32)),
            "report_archive_n0": SimpleNamespace(embedding=np.array([1.0, 1.0], dtype=np.float32)),
        }
        fake_mgr = Mock()
        fake_mgr.encode.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
        compressor.model_for_file.return_value = fake_mgr

        result = json.loads(
            await ch.handle_prune_by_relevance(
                {"compressor": compressor},
                {"doc_id": "report", "query": "auth", "keep_ratio": 0.5},
            )
        )
        assert (
            result["total_nodes"] == 2
        ), "prune_by_relevance counted report_archive_* nodes via bare startswith"
        compressor.model_for_file.assert_called_once_with("report")
        leaked = [nid for nid in result["kept_node_ids"] if nid.startswith("report_archive")]
        assert leaked == [], f"prune leaked prefix-sibling nodes: {leaked}"

    @pytest.mark.asyncio
    async def test_multi_level_skeleton_handler_excludes_prefix_sibling(self):
        """handle_multi_level_skeleton selects nodes by file ID, not by a shared prefix."""
        from types import SimpleNamespace
        from unittest.mock import Mock

        from src.handlers import compression_handlers as ch

        compressor = Mock()
        compressor.graphs = {"report": object(), "report_archive": object()}
        compressor.chunks = {
            "report_n0": SimpleNamespace(
                text="auth tokens login refresh", importance=0.9, metadata={}
            ),
            "report_archive_n0": SimpleNamespace(
                text="ZZZSENTINEL billing cold storage aggregation", importance=0.9, metadata={}
            ),
        }

        result = json.loads(
            await ch.handle_multi_level_skeleton({"compressor": compressor}, {"doc_id": "report"})
        )
        # This word occurs only in the other document.
        assert "ZZZSENTINEL" not in json.dumps(
            result["levels"]
        ), "multi_level_skeleton contains nodes of report_archive"


# ---------------------------------------------------------------------------
# No silent fallback to TF-IDF when SBERT and ONNX fail
# ---------------------------------------------------------------------------


class TestTfidfSilentFallbackRaises:
    def test_encode_with_fallback_raises_when_sbert_and_onnx_fail(self, monkeypatch):
        """An ONNX request raises an error if no neural backend works."""
        from src import embeddings as emb_mod
        from src.embeddings import EmbeddingManager, EmbeddingTier

        EmbeddingManager.reset_for_testing()
        mgr = EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=False)

        boom = RuntimeError("model load failed")

        def _fail_standard(texts, normalize):
            raise boom

        def _fail_onnx(texts, normalize):
            raise RuntimeError("onnx unavailable")

        monkeypatch.setattr(mgr, "_encode_standard", _fail_standard)
        monkeypatch.setattr(mgr, "_encode_onnx", _fail_onnx)
        monkeypatch.setattr(emb_mod, "ONNX_AVAILABLE", True)
        monkeypatch.setattr(emb_mod, "TFIDF_AVAILABLE", True)

        with pytest.raises(RuntimeError):
            # Both tiers fail, so this must raise instead of returning TF-IDF vectors.
            mgr._encode_with_fallback(["some text to embed"], EmbeddingTier.ONNX, normalize=True)
        EmbeddingManager.reset_for_testing()

    def test_explicit_tfidf_tier_still_allowed(self, monkeypatch):
        """TF-IDF vectors are returned if the caller requests them."""
        from src.embeddings import EmbeddingManager, EmbeddingTier

        EmbeddingManager.reset_for_testing()
        mgr = EmbeddingManager(tier=EmbeddingTier.TFIDF, enable_cache=False)
        try:
            vecs = mgr.encode(["hello world", "foo bar baz"], tier=EmbeddingTier.TFIDF)
            assert vecs.shape[0] == 2
        finally:
            EmbeddingManager.reset_for_testing()


class TestEmbeddingManagerSingletonTier:
    def test_reset_for_testing_clears_singleton(self):
        from src.embeddings import EmbeddingManager, EmbeddingTier

        EmbeddingManager.reset_for_testing()
        first = EmbeddingManager(tier=EmbeddingTier.TFIDF, enable_cache=False)
        assert EmbeddingManager._instance is first
        EmbeddingManager.reset_for_testing()
        assert EmbeddingManager._instance is None
        second = EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=False)
        assert second is not first
        EmbeddingManager.reset_for_testing()

    def test_conflicting_tier_second_construction_warns(self, caplog):
        """Requesting another tier than the one in use logs a critical message."""
        import logging

        from src.embeddings import EmbeddingManager, EmbeddingTier

        EmbeddingManager.reset_for_testing()
        EmbeddingManager(tier=EmbeddingTier.TFIDF, enable_cache=False)
        with caplog.at_level(logging.CRITICAL, logger="src.embeddings"):
            EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=False)
        critical = [r for r in caplog.records if r.levelno >= logging.CRITICAL]
        assert critical, "a second manager with another tier must log a critical message"
        EmbeddingManager.reset_for_testing()

    def test_same_tier_second_construction_silent(self, caplog):
        """Requesting the tier in use logs nothing critical."""
        import logging

        from src.embeddings import EmbeddingManager, EmbeddingTier

        EmbeddingManager.reset_for_testing()
        EmbeddingManager(tier=EmbeddingTier.TFIDF, enable_cache=False)
        with caplog.at_level(logging.CRITICAL, logger="src.embeddings"):
            EmbeddingManager(tier=EmbeddingTier.TFIDF, enable_cache=False)
        assert not [r for r in caplog.records if r.levelno >= logging.CRITICAL]
        EmbeddingManager.reset_for_testing()


# ---------------------------------------------------------------------------
# score_type names the ranker that ran
# ---------------------------------------------------------------------------


class TestScoreTypeOfTheHybridRanking:
    @pytest.mark.asyncio
    async def test_score_type_rrf_under_path_c_even_when_evidence_aware(self, fake_embedder):
        from src.handlers.compression_handlers import handle_search_semantic

        chunks = {
            "doc_a_n0": {"text": "bm25 rrf hybrid retrieval ranking search", "importance": 0.5},
            "doc_a_n1": {"text": "cosine similarity vector embedding space", "importance": 0.5},
        }
        compressor = _make_compressor_with_chunks(chunks, fake_embedder)
        compressor._generate_summary = lambda text, max_length=100: text[:max_length]
        context = {"compressor": compressor}

        orig = set_search_ranking("hybrid")
        try:
            args = {
                "query": "bm25 ranking",
                "file_id": "doc_a",
                "top_k": 2,
                "evidence_aware": True,  # This option must not change the score type.
            }
            response = json.loads(await handle_search_semantic(context, args))
            assert (
                response["score_type"] == "rrf"
            ), f"with the hybrid ranking the score_type must be 'rrf', got {response['score_type']!r}"
            for result in response["results"]:
                assert result["score_type"] == "rrf"
        finally:
            restore_search_ranking(orig)


# ---------------------------------------------------------------------------
# get_stats() must not generate a skeleton
# ---------------------------------------------------------------------------


class TestGetStatsNoSkeletonSideEffect:
    def test_get_stats_does_not_invoke_skeleton_generation(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        compressor.ingest_file(
            "# Title\n\nAlpha section content.\n\n# Two\n\nBeta section content here.",
            "p2_4_doc",
        )

        calls = {"n": 0}
        original = compressor._generate_skeleton

        def _spy(*a, **k):
            calls["n"] += 1
            return original(*a, **k)

        compressor._generate_skeleton = _spy
        stats = compressor.get_stats("p2_4_doc")

        assert calls["n"] == 0, (
            "get_stats() must serve from ingested/cached data — it invoked "
            f"_generate_skeleton {calls['n']} time(s)."
        )
        for key in (
            "file_id",
            "total_nodes",
            "total_edges",
            "total_tokens",
            "skeleton_tokens",
            "compression_ratio",
        ):
            assert key in stats, f"get_stats lost the '{key}' field"

    def test_get_stats_does_not_mutate_importance(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        compressor.ingest_file(
            "# Title\n\nAlpha content paragraph.\n\n# Two\n\nBeta content paragraph.",
            "p2_4_doc_b",
        )
        before = {nid: n.importance for nid, n in compressor.chunks.items()}
        compressor.get_stats("p2_4_doc_b")
        after = {nid: n.importance for nid, n in compressor.chunks.items()}
        assert after == before, "get_stats() mutated node.importance as a side effect"

    def test_get_stats_cold_baseline_cache_reports_the_same_numbers(self):
        """get_stats() returns the same numbers if the baseline statistics are not cached.

        This is the state after a document has been restored from disk.
        """
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        # Long sections give several nodes, so the skeleton contains only some of them.
        sections = []
        for name in ("Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"):
            body = " ".join(f"{name.lower()}word{i}" for i in range(120))
            sections.append(f"# {name}\n\n{body}")
        compressor.ingest_file("\n\n".join(sections), "p2_4_cold_doc")

        before = compressor.get_stats("p2_4_cold_doc")
        importance = {nid: n.importance for nid, n in compressor.chunks.items()}

        # The same state as after a restore: graph and chunks exist, the statistics do not.
        compressor._baseline_skeleton_stats.pop("p2_4_cold_doc", None)
        compressor._baseline_skeleton_cache.pop("p2_4_cold_doc", None)

        stats = compressor.get_stats("p2_4_cold_doc")

        assert stats == before
        assert stats["compression_ratio"] > 1.0
        assert importance == {nid: n.importance for nid, n in compressor.chunks.items()}

    def test_skeleton_tokens_count_the_complete_text(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        text = "# Title\n\n" + "\n\n".join(f"## Part {i}\n\nContent {i}." for i in range(6))
        skeletons = [
            compressor.ingest_file(text, "doc"),
            compressor._generate_skeleton("doc"),
            compressor._generate_skeleton("doc", query="Which part has the content 3?"),
        ]
        for skeleton in skeletons:
            tokens = compressor._count_tokens(skeleton.skeleton_text)
            assert skeleton.skeleton_tokens == tokens
            assert skeleton.compression_ratio == skeleton.total_tokens / tokens
        assert compressor.get_stats("doc")["skeleton_tokens"] == skeletons[0].skeleton_tokens


class TestBm25PrefixMatch:
    def test_bm25_python_does_not_match_pythonic(self):
        from src.bm25_utils import bm25_term_freq_with_stemming

        freq = bm25_term_freq_with_stemming("python", ["pythonic", "guidelines", "apply"])
        assert freq == 0, "'python' falsely matched 'pythonic' (prefix collision)"

    def test_bm25_exact_match_still_counts(self):
        from src.bm25_utils import bm25_term_freq_with_stemming

        freq = bm25_term_freq_with_stemming("python", ["python", "is", "python"])
        assert freq == 2, "an exact token must match"

    def test_bm25_genuine_long_stem_still_matches(self):
        from src.bm25_utils import bm25_term_freq_with_stemming

        freq = bm25_term_freq_with_stemming("authentication", ["authenticating", "the", "request"])
        assert freq >= 1, "a long variant of the word must match"
