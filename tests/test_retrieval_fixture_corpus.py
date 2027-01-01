"""Tests for ``tests/fixtures/retrieval_fixtures.py`` and its comparison harness.

1. The queries are constructed as documented (no model needed): a ``pure_paraphrase`` query
   shares no word other than stopwords with its expected section, and the trap term of a
   ``lexical_trap`` query is more frequent in the wrong section than in the expected one.
2. Each document has more than three nodes, so that the choice of the ranker matters.
3. ``tests/retrieval_fixture_harness.py`` runs with both rankers and returns complete data for
   every query class. The measured quality is not checked.
"""

from __future__ import annotations

import pytest

from tests.retrieval_fixture_harness import (
    compare_paths,
    per_class_summary,
    probe_model_load,
    run_fixture,
)
from tests.fixtures.retrieval_fixtures import (
    ALL_RETRIEVAL_FIXTURES,
    ALL_QUERY_CLASSES,
    QUERY_CLASS_LEXICAL_TRAP,
    QUERY_CLASS_MULTI_HOP,
    QUERY_CLASS_PURE_PARAPHRASE,
    content_words,
    term_count,
)

_MODEL_AVAILABLE, _MODEL_SKIP_REASON = probe_model_load()


# ===========================================================================
# Model-free construction-validity locks
# ===========================================================================


class TestParaphraseQueriesHaveZeroContentOverlap:
    """A paraphrased query shares no word except stopwords with its expected section."""

    def test_every_pure_paraphrase_query_has_zero_overlap(self) -> None:
        checked = 0
        for fixture in ALL_RETRIEVAL_FIXTURES:
            for query in fixture.queries:
                if query.query_class != QUERY_CLASS_PURE_PARAPHRASE:
                    continue
                gold_text = fixture.section_text(query.gold_markers[0])
                overlap = content_words(query.query_text) & content_words(gold_text)
                assert not overlap, (
                    f"{fixture.fixture_id}/{query.query_id}: paraphrase query "
                    f"shares content words with its gold section: {overlap}"
                )
                checked += 1
        assert checked >= 3, "expected at least one pure_paraphrase query per fixture"


class TestLexicalTrapConstructionIsValid:
    """The trap term occurs more often in the wrong section than in the expected one."""

    def test_every_lexical_trap_decoy_outranks_gold_on_raw_term_frequency(self) -> None:
        checked = 0
        for fixture in ALL_RETRIEVAL_FIXTURES:
            for query in fixture.queries:
                if query.query_class != QUERY_CLASS_LEXICAL_TRAP:
                    continue
                gold_text = fixture.section_text(query.gold_markers[0])
                decoy_text = fixture.section_text(query.decoy_marker)
                gold_count = term_count(gold_text, query.trap_term)
                decoy_count = term_count(decoy_text, query.trap_term)
                assert decoy_count > gold_count, (
                    f"{fixture.fixture_id}/{query.query_id}: {query.trap_term!r} must be more frequent in "
                    f"{query.decoy_marker!r} ({decoy_count}) than in {query.gold_markers[0]!r} "
                    f"({gold_count})"
                )
                checked += 1
        assert checked >= 3, "expected at least one lexical_trap query per fixture"


class TestQueryClassCoverage:
    """Each of the 7 query classes has at least one query."""

    def test_all_seven_query_classes_represented(self) -> None:
        seen = {
            query.query_class for fixture in ALL_RETRIEVAL_FIXTURES for query in fixture.queries
        }
        missing = set(ALL_QUERY_CLASSES) - seen
        assert not missing, f"query classes with zero coverage: {missing}"

    def test_multi_hop_queries_name_exactly_two_gold_markers(self) -> None:
        for fixture in ALL_RETRIEVAL_FIXTURES:
            for query in fixture.queries:
                if query.query_class == QUERY_CLASS_MULTI_HOP:
                    assert len(query.gold_markers) == 2
                    assert len(query.answer_spans) == 2


# ---------------------------------------------------------------------------
# Number of nodes with the real engine
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _MODEL_AVAILABLE, reason=_MODEL_SKIP_REASON)
class TestChunkCountEngagesRanker:
    """Each document has more than 3 nodes, the minimum for the coarse filter of the ranker."""

    @pytest.mark.parametrize("fixture", ALL_RETRIEVAL_FIXTURES, ids=lambda f: f.fixture_id)
    def test_fixture_chunks_into_more_than_three_nodes(self, fixture) -> None:
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor(skeleton_ratio=0.34)
        file_id = f"corpus_test_{fixture.fixture_id}"
        compressor.ingest_file(fixture.source_text, file_id)
        node_ids = list(compressor.graphs[file_id].nodes())
        assert len(node_ids) > 3, (
            f"{fixture.fixture_id} chunked into only {len(node_ids)} nodes "
            "-- GOTCONTEXT_SEARCH_RANKING has no effect below 4 candidate nodes"
        )
        # Every section is exactly one node, so a section marker identifies a node.
        assert len(node_ids) == len(fixture.section_order), (
            f"{fixture.fixture_id}: expected 1 node per section "
            f"({len(fixture.section_order)}), got {len(node_ids)}"
        )

    @pytest.mark.parametrize("fixture", ALL_RETRIEVAL_FIXTURES, ids=lambda f: f.fixture_id)
    def test_every_gold_marker_resolves_to_a_real_node(self, fixture) -> None:
        """The markers of every query name sections that the chunker finds."""
        from src.semantic_compressor import SemanticCompressor

        from tests.retrieval_fixture_harness import node_section_marker

        compressor = SemanticCompressor(skeleton_ratio=0.34)
        file_id = f"corpus_marker_test_{fixture.fixture_id}"
        compressor.ingest_file(fixture.source_text, file_id)
        node_ids = list(compressor.graphs[file_id].nodes())
        real_markers = {node_section_marker(compressor, nid) for nid in node_ids}

        for query in fixture.queries:
            for marker in query.gold_markers:
                assert marker in real_markers, (
                    f"{fixture.fixture_id}/{query.query_id}: gold marker "
                    f"{marker!r} not found among real chunked nodes {real_markers}"
                )
            if query.decoy_marker:
                assert query.decoy_marker in real_markers, (
                    f"{fixture.fixture_id}/{query.query_id}: decoy marker "
                    f"{query.decoy_marker!r} not found among real chunked "
                    f"nodes {real_markers}"
                )


# ---------------------------------------------------------------------------
# The harness runs with both rankers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def by_path():
    """Results of all queries with both rankers, calculated once."""
    return compare_paths()


@pytest.mark.skipif(not _MODEL_AVAILABLE, reason=_MODEL_SKIP_REASON)
class TestHarnessRunsEndToEndOnBothPaths:
    def test_run_fixture_returns_one_result_per_query_per_path(self) -> None:
        for fixture in ALL_RETRIEVAL_FIXTURES:
            for path in ("vector", "hybrid"):
                results = run_fixture(fixture, path)
                assert len(results) == len(fixture.queries)
                for result in results:
                    assert result.path == path
                    assert result.query_class in ALL_QUERY_CLASSES
                    assert 0.0 <= result.answerability_score <= 1.0
                    if result.rank_of_best_gold is not None:
                        assert 1 <= result.rank_of_best_gold <= 5

    def test_compare_paths_covers_identical_query_ids_on_both_paths(self, by_path) -> None:
        a_ids = {r.query_id for r in by_path["vector"]}
        c_ids = {r.query_id for r in by_path["hybrid"]}
        assert a_ids == c_ids
        expected_total = sum(len(f.queries) for f in ALL_RETRIEVAL_FIXTURES)
        assert len(a_ids) == expected_total
        # The harness selects the ranker, so at least one query is ranked differently.
        assert [r.ranked_markers for r in by_path["vector"]] != [
            r.ranked_markers for r in by_path["hybrid"]
        ]

    def test_per_class_summary_covers_every_represented_class(self, by_path) -> None:
        summaries = per_class_summary(by_path)
        represented_classes = {
            query.query_class for fixture in ALL_RETRIEVAL_FIXTURES for query in fixture.queries
        }
        assert set(summaries.keys()) == represented_classes
        for summary in summaries.values():
            assert summary.n >= 1
            assert 0.0 <= summary.recall_at_5_rate_a <= 1.0
            assert 0.0 <= summary.recall_at_5_rate_c <= 1.0
            assert summary.wins_c + summary.losses_c + summary.ties == summary.n

    def test_per_class_report_prints_without_error(self, by_path, capsys) -> None:
        """Prints the table per query class. Use ``pytest -s`` to see it."""
        from tests.retrieval_fixture_harness import format_report

        summaries = per_class_summary(by_path)
        report = format_report(summaries)
        print("\n" + report)
        assert "class" in report and "TOTAL" in report
