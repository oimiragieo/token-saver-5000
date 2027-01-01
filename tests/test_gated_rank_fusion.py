"""Tests for gated rank fusion, ``GOTCONTEXT_SEARCH_RANKING=auto`` (experimental).

``vector`` ranks by embedding similarity, ``hybrid`` always fuses it with BM25, and ``auto``
fuses only if the query looks like a keyword search. The tests need no model. They cover:

1. The gate: ``query_has_lexical_shape`` and ``bm25_top1_is_discriminative`` in
   ``src/bm25_utils.py`` and ``_query_needs_keywords`` in the compressor.
2. The results: ``auto`` must equal ``vector`` while the gate is closed and ``hybrid`` while
   it is open. A fake embedder replaces the model.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict

import numpy as np
import pytest

from src.bm25_utils import (
    _query_has_quoted_phrase,
    bm25_idf,
    bm25_scores,
    bm25_tokenize,
    bm25_top1_is_discriminative,
    query_has_lexical_shape,
)

# ===========================================================================
# query_has_lexical_shape: looks only at the query
# ===========================================================================


class TestQueryHasLexicalShape:
    def test_bare_digit_token_gates_open(self) -> None:
        assert query_has_lexical_shape("8000") is True

    def test_digit_embedded_in_word_gates_open(self) -> None:
        assert query_has_lexical_shape("port8080") is True

    def test_underscore_identifier_gates_open(self) -> None:
        assert query_has_lexical_shape("API_KEY_HMAC_SECRET") is True

    def test_camel_case_identifier_gates_open(self) -> None:
        assert query_has_lexical_shape("getUserById") is True

    def test_double_quoted_phrase_gates_open(self) -> None:
        assert query_has_lexical_shape('"release_command runs alembic"') is True

    def test_single_quoted_text_does_not_open_via_quoted_phrase_path(self) -> None:
        # Only double quotes mark a phrase, because a single quote can be an apostrophe.
        assert query_has_lexical_shape("find the 'default value' parameter") is False

    def test_pure_natural_language_paraphrase_gates_closed(self) -> None:
        query = "how does it stop someone calling too often"
        assert query_has_lexical_shape(query) is False

    def test_plain_keyword_nl_without_identifiers_gates_closed(self) -> None:
        query = "what is the default rank fusion constant value"
        assert query_has_lexical_shape(query) is False

    def test_empty_query_gates_closed(self) -> None:
        assert query_has_lexical_shape("") is False


class TestOnlyDoubleQuotesMarkAPhrase:
    """A phrase needs a balanced pair of straight or smart double quotes around a word.

    Single quotes do not count, because they cannot be told apart from contractions and
    possessives, as in ``'don't retry'``.
    """

    # --- Double quotes mark a phrase ---
    def test_straight_double_quoted_phrase_signals(self) -> None:
        assert _query_has_quoted_phrase('"release_command runs alembic"') is True

    def test_smart_double_quoted_phrase_signals(self) -> None:
        assert _query_has_quoted_phrase("“Retry-After header”") is True

    # --- Single quotes and apostrophes ---
    def test_balanced_single_quoted_phrase_does_not_signal(self) -> None:
        assert _query_has_quoted_phrase("look up the 'retry backoff' section") is False

    def test_single_quoted_phrase_with_internal_apostrophe_does_not_signal(self) -> None:
        assert _query_has_quoted_phrase("'don't retry'") is False

    def test_open_single_quote_no_close_does_not_signal(self) -> None:
        assert _query_has_quoted_phrase("'don't retry") is False

    def test_whats_contraction_does_not_signal(self) -> None:
        assert _query_has_quoted_phrase("what's the rate limit behavior") is False

    def test_dont_contraction_does_not_signal(self) -> None:
        assert _query_has_quoted_phrase("why don't the retries fire") is False

    def test_its_contraction_does_not_signal(self) -> None:
        assert _query_has_quoted_phrase("where it's stored and how") is False

    def test_smart_apostrophe_contraction_does_not_signal(self) -> None:
        assert _query_has_quoted_phrase("what’s the cache eviction policy") is False

    def test_plural_possessive_apostrophe_does_not_signal(self) -> None:
        assert _query_has_quoted_phrase("how are the users' records purged") is False

    # --- Full-predicate consequences ---
    def test_whats_contraction_gates_closed_end_to_end(self) -> None:
        # The query has no digit or identifier either, so the gate stays closed.
        assert query_has_lexical_shape("what's the rate limit behavior") is False

    def test_double_quote_still_opens_full_predicate(self) -> None:
        assert query_has_lexical_shape('"release_command runs alembic"') is True

    def test_single_quote_around_identifier_still_opens_via_identifier_path(self) -> None:
        # A quoted identifier opens the gate through the identifier rule, not the phrase rule.
        query = "look up 'API_KEY_HMAC_SECRET' handling"
        assert _query_has_quoted_phrase(query) is False
        assert query_has_lexical_shape(query) is True


# ===========================================================================
# bm25_top1_is_discriminative: looks at the IDF of the matched terms
# ===========================================================================


class TestBm25Top1IsDiscriminative:
    """Six sections with terms that most of them share and one term that only one contains."""

    _CANDIDATE_TEXTS = [
        "the system calling convention uses stack frames",  # section 0 (decoy, common terms)
        "the system calling thread pool handles requests",  # section 1 (decoy, common terms)
        "webhook retry backoff uses jitter and calling code",  # section 2
        "rate limiter enforces a token bucket per calling key",  # section 3
        "cache invalidation runs on ttl expiry for stale entries",  # section 4 (rare terms)
        "the system logs every calling attempt for audit",  # section 5 (decoy, common terms)
    ]

    def test_common_term_across_most_sections_is_not_discriminative(self) -> None:
        # "system" and "calling" occur in at least 4 of 6 sections, and the score is below the
        # floor, so only the IDF check applies.
        query = "how does it stop someone calling too often"
        top1_text = self._CANDIDATE_TEXTS[0]  # a decoy, not the true rate-limit answer
        result = bm25_top1_is_discriminative(
            query,
            top1_text,
            self._CANDIDATE_TEXTS,
            top1_score=0.3,
            idf_tau=0.8,
            score_floor=5.0,
        )
        assert result is False

        # Sanity-check the IDF math directly: "calling" appears in 5/6 docs.
        tokenized = [bm25_tokenize(t) for t in self._CANDIDATE_TEXTS]
        idf_calling = bm25_idf("calling", tokenized)
        assert idf_calling < 0.8, f"expected low IDF for a near-universal term, got {idf_calling}"

    def test_rare_discriminative_term_gates_open(self) -> None:
        # "invalidation" appears in exactly 1/6 sections -- high IDF.
        query = "cache invalidation strategy"
        top1_text = self._CANDIDATE_TEXTS[4]
        result = bm25_top1_is_discriminative(
            query,
            top1_text,
            self._CANDIDATE_TEXTS,
            top1_score=0.3,
            idf_tau=0.8,
            score_floor=5.0,
        )
        assert result is True

        tokenized = [bm25_tokenize(t) for t in self._CANDIDATE_TEXTS]
        idf_invalidation = bm25_idf("invalidation", tokenized)
        assert (
            idf_invalidation >= 0.8
        ), f"expected high IDF for a 1-of-6 term, got {idf_invalidation}"

    def test_score_floor_alone_opens_gate_even_without_idf_match(self) -> None:
        # No query term overlaps top1_text at all (IDF check can't fire),
        # but the raw BM25 score already clears the floor.
        result = bm25_top1_is_discriminative(
            "zzz_no_overlap_query",
            "totally unrelated text",
            self._CANDIDATE_TEXTS,
            top1_score=12.0,
            idf_tau=0.8,
            score_floor=5.0,
        )
        assert result is True

    def test_empty_query_terms_never_gate_open(self) -> None:
        result = bm25_top1_is_discriminative(
            "   ",
            self._CANDIDATE_TEXTS[0],
            self._CANDIDATE_TEXTS,
            top1_score=0.3,
            idf_tau=0.8,
            score_floor=5.0,
        )
        assert result is False

    def test_idf_formula_matches_bm25_idf_directly(self) -> None:
        """The gate uses the same smoothed IDF as bm25_idf."""
        tokenized_docs = [bm25_tokenize(t) for t in self._CANDIDATE_TEXTS]
        n = len(tokenized_docs)
        df = sum(1 for doc in tokenized_docs if "invalidation" in doc)
        expected = math.log(1 + (n - df + 0.5) / (df + 0.5))
        assert bm25_idf("invalidation", tokenized_docs) == pytest.approx(expected)


class TestGateUsesPrefixMatchingOfBm25Scorer:
    """The gate compares terms by the same prefix rule (8 characters) as the BM25 scorer.

    An exact comparison would miss that ``authentication`` matches ``authenticate`` and would
    close the gate although BM25 found the section.
    """

    # Six sections. "authenticate" occurs in one of them and shares its first 8 characters with
    # the query "authentication", so BM25 finds that section.
    _CANDIDATE_TEXTS = [
        "the module handles authenticate flows for inbound requests",  # gold
        "billing runs through the merchant of record integration",
        "the cache stores entries with a ttl and hnsw index",
        "webhooks retry with an exponential backoff schedule",
        "rate limits protect the endpoint from abusive callers",
        "logging captures every request for later audit review",
    ]

    def test_prefix_stem_match_opens_gate_where_exact_membership_would_close(self) -> None:
        query = "authentication"
        gold_text = self._CANDIDATE_TEXTS[0]

        # "authentication" does not occur literally in gold_text.
        assert "authentication" not in bm25_tokenize(gold_text)
        # BM25 scores gold_text above zero because of the common prefix.
        assert bm25_scores(query, [gold_text])[0] > 0.0

        # top1_score is below the minimum, so only the IDF check decides.
        assert (
            bm25_top1_is_discriminative(
                query,
                gold_text,
                self._CANDIDATE_TEXTS,
                top1_score=0.3,
                idf_tau=0.8,
                score_floor=5.0,
            )
            is True
        )

    def test_gate_predicate_matches_bm25_scorer_prefix_behavior(self) -> None:
        """The gate reports a match exactly when BM25 scores the term above zero."""
        gold_text = self._CANDIDATE_TEXTS[0]

        # BM25 matches by prefix, and the gate opens.
        assert bm25_scores("authentication", [gold_text])[0] > 0.0
        assert bm25_top1_is_discriminative(
            "authentication",
            gold_text,
            self._CANDIDATE_TEXTS,
            top1_score=0.3,
            idf_tau=0.8,
            score_floor=5.0,
        )

        # A term that does not occur: no score, and the gate stays closed.
        assert bm25_scores("kubernetes", [gold_text])[0] == 0.0
        assert not bm25_top1_is_discriminative(
            "kubernetes",
            gold_text,
            self._CANDIDATE_TEXTS,
            top1_score=0.3,
            idf_tau=0.8,
            score_floor=5.0,
        )


# ===========================================================================
# _query_needs_keywords: combines both conditions
# ===========================================================================


class TestGateShouldFuseGCombinator:
    def _import(self):
        from src.semantic_compressor import _query_needs_keywords

        return _query_needs_keywords

    def test_query_shape_alone_opens_gate(self) -> None:
        gate = self._import()
        assert gate("API_KEY_HMAC_SECRET") is True

    def test_no_lexical_shape_gates_closed(self) -> None:
        gate = self._import()
        assert gate("how does it stop someone calling too often") is False

    def test_no_lexical_shape_gate_closed_even_when_bm25_would_look_discriminative(self) -> None:
        """A query without digits, identifiers or quoted phrases keeps the gate closed.

        The gate looks only at the query, before BM25 runs. In a small document a single rare
        word can look discriminative by chance.
        """
        gate = self._import()
        assert gate("cache invalidation strategy") is False

    def test_all_caps_acronym_and_kebab_identifier_stay_closed_on_path_a(self) -> None:
        """Acronyms (``JWKS``) and kebab-case names (``acme-cli``) do not open the gate.

        Embedding similarity alone already finds such identifiers.
        """
        gate = self._import()
        assert gate("JWKS") is False
        assert gate("acme-cli") is False

    def test_digit_shaped_lexical_trap_still_opens_gate(self) -> None:
        """A bare number opens the gate, whichever section BM25 ranks first."""
        gate = self._import()
        assert gate("8000") is True


# ---------------------------------------------------------------------------
# auto returns the results of vector (gate closed) or of hybrid (gate open)
# ---------------------------------------------------------------------------


class _FakeEmbedder:
    """Deterministic hash-based embeddings -- reproducible without models."""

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


def _make_compressor_with_chunks(chunks: Dict[str, Dict[str, Any]], embedder: _FakeEmbedder):
    from src.semantic_compressor import SemanticCompressor, SemanticNode
    from src.semantic_compressor_types import CompressorState

    compressor = object.__new__(SemanticCompressor)
    CompressorState.__init__(compressor)
    compressor.model = embedder
    compressor.chunks = {}
    for node_id, data in chunks.items():
        node = object.__new__(SemanticNode)
        node.text = data["text"]
        node.importance = data.get("importance", 0.5)
        node.metadata = {"tokens": len(data["text"].split())}
        node.embedding = embedder.encode([data["text"]])[0]
        compressor.chunks[node_id] = node
    compressor.graphs = {}
    return compressor


_GATE_CLOSED_CHUNKS = {
    "doc_a_n1": {"text": "the system calling convention uses stack frames"},
    "doc_a_n2": {"text": "the system calling thread pool handles requests"},
    "doc_a_n3": {"text": "webhook retry backoff uses jitter and calling code"},
    "doc_a_n4": {"text": "rate limiter enforces a token bucket per calling key"},
    "doc_a_n5": {"text": "the system logs every calling attempt for audit"},
}
_GATE_CLOSED_QUERY = "how does it stop someone calling too often"

_GATE_OPEN_CHUNKS = {
    "doc_b_n1": {"text": "authentication resolves via a Clerk session JWT"},
    "doc_b_n2": {"text": "billing runs through Polar as merchant of record"},
    "doc_b_n3": {"text": "the semantic cache uses API_KEY_HMAC_SECRET for hashing"},
    "doc_b_n4": {"text": "webhooks retry with exponential backoff starting at 250 ms"},
    "doc_b_n5": {"text": "rate limits raise RateLimitExceededError with Retry-After"},
}
_GATE_OPEN_QUERY = "API_KEY_HMAC_SECRET"


def _set_ranking(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    import src.constants as _constants

    monkeypatch.setattr(_constants, "SEARCH_RANKING", path)


class TestAutoEqualsVectorWhenGateClosed:
    def test_gate_closed_query_g_equals_a(self, fake_embedder, monkeypatch) -> None:
        compressor_a = _make_compressor_with_chunks(_GATE_CLOSED_CHUNKS, fake_embedder)
        compressor_g = _make_compressor_with_chunks(_GATE_CLOSED_CHUNKS, fake_embedder)

        _set_ranking(monkeypatch, "vector")
        results_a = compressor_a.search_semantic_with_scores(
            _GATE_CLOSED_QUERY, file_id="doc_a", top_k=5
        )

        _set_ranking(monkeypatch, "auto")
        results_g = compressor_g.search_semantic_with_scores(
            _GATE_CLOSED_QUERY, file_id="doc_a", top_k=5
        )

        assert results_g == results_a, (
            "auto must return the results of vector if the query has no identifier, "
            "number or quoted phrase"
        )


class TestAutoEqualsHybridWhenGateOpen:
    def test_gate_open_query_g_equals_c(self, fake_embedder, monkeypatch) -> None:
        compressor_a = _make_compressor_with_chunks(_GATE_OPEN_CHUNKS, fake_embedder)
        compressor_c = _make_compressor_with_chunks(_GATE_OPEN_CHUNKS, fake_embedder)
        compressor_g = _make_compressor_with_chunks(_GATE_OPEN_CHUNKS, fake_embedder)

        _set_ranking(monkeypatch, "vector")
        results_a = compressor_a.search_semantic_with_scores(
            _GATE_OPEN_QUERY, file_id="doc_b", top_k=5
        )

        _set_ranking(monkeypatch, "hybrid")
        results_c = compressor_c.search_semantic_with_scores(
            _GATE_OPEN_QUERY, file_id="doc_b", top_k=5
        )

        _set_ranking(monkeypatch, "auto")
        results_g = compressor_g.search_semantic_with_scores(
            _GATE_OPEN_QUERY, file_id="doc_b", top_k=5
        )

        assert results_g == results_c, (
            "auto must return the results of hybrid if the query has an identifier, "
            "a number or a quoted phrase"
        )
        # Fused scores are based on ranks, so they differ from cosine similarities.
        assert (
            results_g != results_a
        ), "auto and hybrid returned the results of vector: nothing was fused"


class TestRankingsWithoutAGate:
    """``vector`` never fuses and hybrid always does."""

    def test_path_a_returns_cosine_scores(self, fake_embedder, monkeypatch) -> None:
        compressor = _make_compressor_with_chunks(_GATE_OPEN_CHUNKS, fake_embedder)
        _set_ranking(monkeypatch, "vector")
        results = compressor.search_semantic_with_scores(_GATE_OPEN_QUERY, file_id="doc_b", top_k=5)
        assert all(-1.0 - 1e-6 <= score <= 1.0 + 1e-6 for _, score in results)

    def test_path_c_fuses_queries_without_identifiers(self, fake_embedder, monkeypatch) -> None:
        compressor_a = _make_compressor_with_chunks(_GATE_CLOSED_CHUNKS, fake_embedder)
        compressor_c = _make_compressor_with_chunks(_GATE_CLOSED_CHUNKS, fake_embedder)

        _set_ranking(monkeypatch, "vector")
        results_a = compressor_a.search_semantic_with_scores(
            _GATE_CLOSED_QUERY, file_id="doc_a", top_k=5
        )

        _set_ranking(monkeypatch, "hybrid")
        results_c = compressor_c.search_semantic_with_scores(
            _GATE_CLOSED_QUERY, file_id="doc_a", top_k=5
        )
        assert results_c != results_a, "hybrid must fuse every query"


class TestScoreTypeNamesTheRankerThatRan:
    """score_type is "rrf" if the results were fused and "cosine" otherwise.

    With ``auto`` this can differ from one query to the next.
    """

    def test_typed_ranker_labels_path_a_cosine(self, fake_embedder, monkeypatch) -> None:
        compressor = _make_compressor_with_chunks(_GATE_OPEN_CHUNKS, fake_embedder)
        _set_ranking(monkeypatch, "vector")
        _results, score_type = compressor.search_semantic_with_scores_typed(
            _GATE_OPEN_QUERY, file_id="doc_b", top_k=5
        )
        assert score_type == "cosine"

    def test_typed_ranker_labels_path_c_rrf(self, fake_embedder, monkeypatch) -> None:
        compressor = _make_compressor_with_chunks(_GATE_OPEN_CHUNKS, fake_embedder)
        _set_ranking(monkeypatch, "hybrid")
        _results, score_type = compressor.search_semantic_with_scores_typed(
            _GATE_OPEN_QUERY, file_id="doc_b", top_k=5
        )
        assert score_type == "rrf"

    def test_typed_ranker_labels_path_g_rrf_when_gate_fuses(
        self, fake_embedder, monkeypatch
    ) -> None:
        compressor = _make_compressor_with_chunks(_GATE_OPEN_CHUNKS, fake_embedder)
        _set_ranking(monkeypatch, "auto")
        # _GATE_OPEN_QUERY is an identifier, so the gate opens.
        results, score_type = compressor.search_semantic_with_scores_typed(
            _GATE_OPEN_QUERY, file_id="doc_b", top_k=5
        )
        assert score_type == "rrf", "gate fused, so label must be rrf"

        # The results equal those of hybrid, which always fuses.
        _set_ranking(monkeypatch, "hybrid")
        compressor_c = _make_compressor_with_chunks(_GATE_OPEN_CHUNKS, fake_embedder)
        results_c = compressor_c.search_semantic_with_scores(
            _GATE_OPEN_QUERY, file_id="doc_b", top_k=5
        )
        assert results == results_c

    def test_typed_ranker_labels_path_g_cosine_when_gate_closes(
        self, fake_embedder, monkeypatch
    ) -> None:
        compressor = _make_compressor_with_chunks(_GATE_CLOSED_CHUNKS, fake_embedder)
        _set_ranking(monkeypatch, "auto")
        # _GATE_CLOSED_QUERY is a paraphrase, so only the embeddings are used.
        results, score_type = compressor.search_semantic_with_scores_typed(
            _GATE_CLOSED_QUERY, file_id="doc_a", top_k=5
        )
        assert score_type == "cosine", "gate closed, so label must be cosine"

        _set_ranking(monkeypatch, "vector")
        compressor_a = _make_compressor_with_chunks(_GATE_CLOSED_CHUNKS, fake_embedder)
        results_a = compressor_a.search_semantic_with_scores(
            _GATE_CLOSED_QUERY, file_id="doc_a", top_k=5
        )
        assert results == results_a

    def test_plain_wrapper_return_shape_unchanged(self, fake_embedder, monkeypatch) -> None:
        """search_semantic_with_scores returns a plain list of (node_id, score) tuples."""
        compressor = _make_compressor_with_chunks(_GATE_OPEN_CHUNKS, fake_embedder)
        _set_ranking(monkeypatch, "auto")
        results = compressor.search_semantic_with_scores(_GATE_OPEN_QUERY, file_id="doc_b", top_k=5)
        assert isinstance(results, list)
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)

    @pytest.mark.asyncio
    async def test_handler_wire_score_type_rrf_when_path_g_gate_fuses(
        self, fake_embedder, monkeypatch
    ) -> None:
        """The response and each result have score_type "rrf" if auto fused the query."""
        import src.constants as _constants
        from src.handlers.compression_handlers import handle_search_semantic

        monkeypatch.setattr(_constants, "SEARCH_RANKING", "auto")

        compressor = _make_compressor_with_chunks(_GATE_OPEN_CHUNKS, fake_embedder)
        compressor._generate_summary = lambda text, max_length=100: text[:max_length]
        compressor._access_tracker = None
        context = {"compressor": compressor}
        args = {"query": _GATE_OPEN_QUERY, "file_id": "doc_b", "top_k": 3}

        raw = await handle_search_semantic(context, args)
        payload = json.loads(raw) if isinstance(raw, str) else raw
        assert payload["score_type"] == "rrf"
        for result in payload["results"]:
            assert result["score_type"] == "rrf"

    @pytest.mark.asyncio
    async def test_handler_wire_score_type_cosine_when_path_g_gate_closes(
        self, fake_embedder, monkeypatch
    ) -> None:
        """The response has score_type "cosine" if auto did not fuse the query."""
        import src.constants as _constants
        from src.handlers.compression_handlers import handle_search_semantic

        monkeypatch.setattr(_constants, "SEARCH_RANKING", "auto")

        compressor = _make_compressor_with_chunks(_GATE_CLOSED_CHUNKS, fake_embedder)
        compressor._generate_summary = lambda text, max_length=100: text[:max_length]
        compressor._access_tracker = None
        context = {"compressor": compressor}
        args = {"query": _GATE_CLOSED_QUERY, "file_id": "doc_a", "top_k": 3}

        raw = await handle_search_semantic(context, args)
        payload = json.loads(raw) if isinstance(raw, str) else raw
        assert payload["score_type"] == "cosine"
        for result in payload["results"]:
            assert result["score_type"] == "cosine"
