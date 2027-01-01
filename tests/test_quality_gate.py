"""Tests for the graders in ``src/quality_gate.py``.

``benchmark_harness.py::_quality_overlap_metrics`` defines relevance with
``search_semantic_with_scores``, so it cannot grade a change to that ranker. The graders
here compare with fixed labels from ``tests/fixtures/quality_gate_fixtures.py`` instead and
use nothing that a ranker or embedder computes.

Each grader is tested with a correct skeleton, which must pass, and with a damaged one, which
must fail:

1. ``grade_answerability``: the answer spans survive verbatim in the skeleton.
2. ``grade_byte_identity``: numbers, identifiers and code tokens survive byte for byte.
3. ``grade_source_order``: anchored sections keep the order of the source.
4. ``grade_modulate_region_roundtrip``: a ``[HIDDEN]`` or node id marker resolves to the
   source content through ``modulate_region``.

Graders 1 to 3 are pure functions of the skeleton text. Grader 4 needs a
``SemanticCompressor`` but no model, because ``modulate_region`` reads only ``self.chunks``.

``TestRealCompressorIntegration`` grades the output of the real compressor with a real
embedding model. Its fixture is a single paragraph: the chunker merges short paragraphs into
one chunk, and the ``Summary`` line of an anchor node holds only the first sentence of the
chunk. ``TestRealCompressorSourceOrderEndToEnd`` checks that a document with several nodes is
rendered in document order, although nodes are selected by importance.
"""

from __future__ import annotations

from typing import Dict, List

import pytest

from src.quality_gate import (
    CorpusFixtureReport,
    CorpusReport,
    empty_compressor,
    evaluate_compressor,
    first_paragraph_compressor,
    grade_answerability,
    grade_byte_identity,
    grade_modulate_region_roundtrip,
    grade_source_order,
    identity_compressor,
)
from src.semantic_compressor import FidelityLevel, SemanticCompressor, SemanticNode
from src.semantic_compressor_types import CompressorState
from tests.fixtures.quality_gate_fixtures import (
    ALL_FIXTURES,
    CODE_FIXTURE,
    INTEGRATION_FIXTURE,
    MIXED_FIXTURE,
    PROSE_FIXTURE,
    QualityGateFixture,
)

# ---------------------------------------------------------------------------
# Builder for skeletons in the format of Skeleton-Version 2, without the compressor
# ---------------------------------------------------------------------------


def _sections(fixture: QualityGateFixture) -> List[str]:
    return [s.strip() for s in fixture.source_text.split("\n\n") if s.strip()]


def _build_correct_skeleton(fixture: QualityGateFixture) -> str:
    """A skeleton where every section is a full-fidelity ANCHOR node, in
    original source order -- must pass all 3 pure graders.
    """
    sections = _sections(fixture)
    lines = [
        f"=== SEMANTIC SKELETON: {fixture.fixture_id} ===",
        "Skeleton-Version: 2",
        f"Total nodes: {len(sections)} | Skeleton nodes: {len(sections)}",
        "Compression: 100% of content shown",
        "Hidden regions expand via modulate_region(node_id).\n",
    ]
    for idx, section in enumerate(sections):
        node_id = f"{fixture.fixture_id}_n{idx}"
        lines.append(
            f"[{node_id}] [rag:{node_id}] [ANCHOR] (importance: 0.500)\n" f"  Summary: {section}\n"
        )
    return "\n".join(lines)


# ===========================================================================
# Bidirectional tests -- grade_answerability
# ===========================================================================


class TestAnswerabilityGrader:
    @pytest.mark.parametrize("fixture", ALL_FIXTURES, ids=lambda f: f.fixture_id)
    def test_correct_skeleton_passes(self, fixture: QualityGateFixture) -> None:
        skeleton = _build_correct_skeleton(fixture)
        result = grade_answerability(skeleton, fixture.answer_spans)
        assert result.passed, f"a correct skeleton must pass: {result.missing}"
        assert result.score == 1.0

    def test_redacted_answer_span_fails(self) -> None:
        """A skeleton without the answer span must fail."""
        skeleton = _build_correct_skeleton(PROSE_FIXTURE)
        lobotomized = skeleton.replace("$49 per month", "[REDACTED]")
        result = grade_answerability(lobotomized, PROSE_FIXTURE.answer_spans)
        assert not result.passed, "a missing answer must fail"
        assert "Pro plan costs $49 per month" in result.missing
        assert result.score < 1.0


# ===========================================================================
# Bidirectional tests -- grade_byte_identity
# ===========================================================================


class TestByteIdentityGrader:
    @pytest.mark.parametrize("fixture", ALL_FIXTURES, ids=lambda f: f.fixture_id)
    def test_correct_skeleton_passes(self, fixture: QualityGateFixture) -> None:
        skeleton = _build_correct_skeleton(fixture)
        result = grade_byte_identity(skeleton, fixture.load_bearing_tokens)
        assert result.passed, f"a correct skeleton must pass: {result.missing}"
        assert result.score == 1.0

    def test_rounded_number_fails(self) -> None:
        """A changed number must fail the byte identity check."""
        skeleton = _build_correct_skeleton(PROSE_FIXTURE)
        # A text refiner could round a currency amount like this.
        lobotomized = skeleton.replace("$49", "$50")
        result = grade_byte_identity(lobotomized, PROSE_FIXTURE.load_bearing_tokens)
        assert not result.passed, "a changed number must fail"
        assert "$49" in result.missing

    def test_misspelled_identifier_fails(self) -> None:
        """A misspelled code identifier must fail the byte identity check."""
        skeleton = _build_correct_skeleton(CODE_FIXTURE)
        lobotomized = skeleton.replace("verify_api_key", "verify_apikey")
        result = grade_byte_identity(lobotomized, CODE_FIXTURE.load_bearing_tokens)
        assert not result.passed, "a changed identifier must fail"
        assert "verify_api_key" in result.missing


# ===========================================================================
# Bidirectional tests -- grade_source_order
# ===========================================================================


class TestSourceOrderGrader:
    @pytest.mark.parametrize("fixture", ALL_FIXTURES, ids=lambda f: f.fixture_id)
    def test_correct_skeleton_passes(self, fixture: QualityGateFixture) -> None:
        skeleton = _build_correct_skeleton(fixture)
        result = grade_source_order(skeleton, fixture.order_markers)
        assert result.passed, "sections in their original order must pass"
        assert result.score == 1.0

    def test_shuffled_sections_fails(self) -> None:
        """Reordered sections must fail the order check."""
        sections = list(reversed(_sections(MIXED_FIXTURE)))
        lines = [
            f"=== SEMANTIC SKELETON: {MIXED_FIXTURE.fixture_id} ===",
            "Skeleton-Version: 2",
            "Hidden regions expand via modulate_region(node_id).\n",
        ]
        for idx, section in enumerate(sections):
            node_id = f"{MIXED_FIXTURE.fixture_id}_n{idx}"
            lines.append(f"[{node_id}] [ANCHOR]\n  Summary: {section}\n")
        shuffled_skeleton = "\n".join(lines)

        result = grade_source_order(shuffled_skeleton, MIXED_FIXTURE.order_markers)
        assert not result.passed, "sections in another order must fail"
        assert result.score == 0.0

    def test_missing_marker_fails(self) -> None:
        """A missing marker fails, although the other markers are in order."""
        skeleton = _build_correct_skeleton(PROSE_FIXTURE)
        lobotomized = skeleton.replace("BETA_GATEWAY_SECTION: ", "")
        result = grade_source_order(lobotomized, PROSE_FIXTURE.order_markers)
        assert not result.passed
        assert "BETA_GATEWAY_SECTION" in result.missing


# ===========================================================================
# Bidirectional tests -- grade_modulate_region_roundtrip (model-free: only
# self.chunks is touched, per test_compression_correctness.py's
# object.__new__(SemanticCompressor) pattern)
# ===========================================================================


def _make_compressor_with_raw_chunks(chunks: Dict[str, str]) -> SemanticCompressor:
    """Minimal SemanticCompressor backed by hand-built nodes -- no model load.

    ``modulate_region`` only reads ``self.chunks[node_id].text`` /
    ``.metadata['tokens']`` / ``.importance`` -- it never touches
    ``self.model`` or ``.embedding``, so this helper is simpler than the
    ``_make_compressor_with_chunks`` fake-embedder variant in
    ``test_compression_correctness.py``.
    """
    compressor = object.__new__(SemanticCompressor)
    CompressorState.__init__(compressor)
    compressor.chunks = {}
    for node_id, text in chunks.items():
        node = object.__new__(SemanticNode)
        node.text = text
        node.importance = 0.5
        node.metadata = {"tokens": len(text.split()), "entities": []}
        compressor.chunks[node_id] = node
    return compressor


class TestModulateRegionRoundtripGrader:
    def test_real_node_roundtrips_to_raw_content(self) -> None:
        compressor = _make_compressor_with_raw_chunks(
            {
                "qg_rt_n0": "The refund policy allows 30 days for a full refund of $49.",
            }
        )
        result = grade_modulate_region_roundtrip(compressor, "qg_rt_n0", "30 days")
        assert result.passed, f"an existing node must pass: {result.missing}"
        # Byte-identity check on the recovered content too.
        raw = compressor.modulate_region(["qg_rt_n0"], fidelity_level=FidelityLevel.RAW)
        assert "$49" in raw

    def test_dangling_node_id_fails(self) -> None:
        """A node id that is in the skeleton but not in ``self.chunks`` must fail."""
        compressor = _make_compressor_with_raw_chunks(
            {
                "qg_rt_n0": "The refund policy allows 30 days for a full refund of $49.",
            }
        )
        result = grade_modulate_region_roundtrip(compressor, "qg_rt_missing", "30 days")
        assert not result.passed, "an unknown node_id must fail"
        assert "30 days" in result.missing


# ---------------------------------------------------------------------------
# An empty skeleton fails every grader
# ---------------------------------------------------------------------------


class TestGateItselfIsNotBroken:
    def test_empty_skeleton_fails_every_grader(self) -> None:
        empty = "=== SEMANTIC SKELETON: qg_empty ===\nTotal nodes: 0 | Skeleton nodes: 0\n"
        for fixture in ALL_FIXTURES:
            assert not grade_answerability(empty, fixture.answer_spans).passed
            assert not grade_byte_identity(empty, fixture.load_bearing_tokens).passed
            assert not grade_source_order(empty, fixture.order_markers).passed


# ---------------------------------------------------------------------------
# Integration test with the real compressor and the real embedding model
# ---------------------------------------------------------------------------


def _probe_model_load() -> tuple[bool, str]:
    """Load the model and repair the Hugging Face cache once if that fails.

    Empty JSON files in the cache cause a JSONDecodeError, which does not mean offline.
    """
    try:
        SemanticCompressor()
        return True, ""
    except Exception as first_exc:  # noqa: BLE001 -- broad probe, not app logic
        try:
            from huggingface_hub import snapshot_download

            snapshot_download("BAAI/bge-small-en-v1.5")
            snapshot_download("sentence-transformers/all-MiniLM-L6-v2")
            SemanticCompressor()
            return True, ""
        except Exception as second_exc:  # noqa: BLE001
            return False, (
                f"model load failed ({first_exc!r}); repair attempt also failed "
                f"({second_exc!r})"
            )


_MODEL_AVAILABLE, _MODEL_SKIP_REASON = _probe_model_load()


@pytest.mark.skipif(not _MODEL_AVAILABLE, reason=_MODEL_SKIP_REASON)
class TestRealCompressorIntegration:
    """Grade the output of the real compressor on INTEGRATION_FIXTURE.

    The fixture has one paragraph, so the source order is not checked here.
    """

    def test_real_skeleton_passes_answerability_and_byte_identity(self) -> None:
        compressor = SemanticCompressor(skeleton_ratio=1.0)
        file_id = "qg_integration_real"
        compressor.ingest_file(INTEGRATION_FIXTURE.source_text, file_id)
        response = compressor._generate_skeleton(file_id, query=None)

        answerability = grade_answerability(
            response.skeleton_text, INTEGRATION_FIXTURE.answer_spans
        )
        assert answerability.passed, (
            f"real compressor output failed answerability: missing={answerability.missing}\n"
            f"--- skeleton ---\n{response.skeleton_text}"
        )

        byte_identity = grade_byte_identity(
            response.skeleton_text, INTEGRATION_FIXTURE.load_bearing_tokens
        )
        assert byte_identity.passed, (
            f"real compressor output failed byte-identity: missing={byte_identity.missing}\n"
            f"--- skeleton ---\n{response.skeleton_text}"
        )

    def test_real_modulate_region_roundtrip(self) -> None:
        compressor = SemanticCompressor(skeleton_ratio=1.0)
        file_id = "qg_integration_real_rt"
        compressor.ingest_file(INTEGRATION_FIXTURE.source_text, file_id)
        response = compressor._generate_skeleton(file_id, query=None)

        # Concatenate the RAW round-trip of every node the real chunker
        # produced -- avoids depending on how many nodes it split the doc
        # into or which node_id maps to which content.
        all_raw = "".join(
            compressor.modulate_region([node_id], fidelity_level=FidelityLevel.RAW)
            for node_id in response.node_map
        )
        result = grade_byte_identity(all_raw, INTEGRATION_FIXTURE.load_bearing_tokens)
        assert result.passed, (
            f"real modulate_region round-trip failed byte-identity: missing={result.missing}\n"
            f"--- recovered raw ---\n{all_raw}"
        )


# The last section repeats words of three earlier sections, which makes it a hub of the
# similarity graph and gives it a higher PageRank importance than the sections before it. It
# must still be rendered last. With skeleton_ratio=1.0 every node is an anchor, so all order
# markers survive.

_SOURCE_ORDER_DOC = (
    "## ALPHA_AUTH_SECTION\n\n"
    "Authentication in gotcontext.ai resolves an inbound request to a "
    "(user_id, plan) tuple using one of three mechanisms: a Clerk-issued "
    "session JWT verified against the JWKS endpoint, a gc_ prefixed API key "
    "verified via HMAC signature, or a self-hosted Ed25519 license token. "
    "Each mechanism populates request.state with the resolved plan so "
    "downstream middleware can apply plan-gating without a second lookup.\n\n"
    "## BETA_BILLING_SECTION\n\n"
    "Billing is handled entirely by Polar as the merchant of record. Webhook "
    "events for subscription.created, subscription.updated, and "
    "subscription.canceled are verified with Svix signatures before the "
    "handler mutates the local subscriptions table. A daily reconciliation "
    "cron treats the Polar API as the source of truth and never downgrades "
    "a user's plan on an empty or unparseable provider response.\n\n"
    "## GAMMA_CACHE_SECTION\n\n"
    "The semantic cache stores compressed skeleton output keyed by a hash "
    "of the source document plus the requested fidelity level. Cache "
    "entries live in Upstash Redis with a five minute TTL for the plan "
    "cache and a longer TTL for the semantic cache proper, using pgvector "
    "HNSW indexing for approximate nearest-neighbor lookups.\n\n"
    "## DELTA_WEBHOOK_SECTION\n\n"
    "Outbound webhook delivery is best effort with a durable retry queue "
    "backed by a webhook_deliveries table. A drain cron runs hourly and "
    "attempts redelivery for any row still marked pending, applying "
    "exponential backoff between attempts and giving up after a bounded "
    "number of retries so a permanently dead endpoint cannot loop forever.\n\n"
    "## EPSILON_RECAP_SECTION\n\n"
    "To recap: authentication resolves a JWT or API key to a plan, billing "
    "runs through Polar webhooks reconciled daily against the provider, the "
    "semantic cache uses Redis and pgvector HNSW for fast lookups, and "
    "outbound webhook delivery retries through a durable queue with "
    "exponential backoff until a bounded retry ceiling is reached."
)
_SOURCE_ORDER_MARKERS = [
    "ALPHA_AUTH_SECTION",
    "BETA_BILLING_SECTION",
    "GAMMA_CACHE_SECTION",
    "DELTA_WEBHOOK_SECTION",
    "EPSILON_RECAP_SECTION",
]


@pytest.mark.skipif(not _MODEL_AVAILABLE, reason=_MODEL_SKIP_REASON)
class TestRealCompressorSourceOrderEndToEnd:
    """The real engine renders nodes in document order, whatever their importance."""

    def test_real_multi_node_skeleton_preserves_document_order(self) -> None:
        compressor = SemanticCompressor(skeleton_ratio=1.0)
        file_id = "qg_source_order_real"
        compressor.ingest_file(_SOURCE_ORDER_DOC, file_id)
        response = compressor._generate_skeleton(file_id, query=None)

        result = grade_source_order(response.skeleton_text, _SOURCE_ORDER_MARKERS)
        assert result.passed, (
            "real compressor output should render sections in original "
            f"document order: missing={result.missing}\n"
            f"--- skeleton ---\n{response.skeleton_text}"
        )
        assert result.score == 1.0

    def test_real_render_order_ignores_reversed_importance(self) -> None:
        """Nodes are rendered in document order if importance has the reverse order.

        PageRank gives unrelated sections equal importance, and a stable sort would then keep
        the document order by accident. The test therefore assigns importances that decrease
        along the document. PageRank runs at ingest, so they are not overwritten.
        """
        compressor = SemanticCompressor(skeleton_ratio=1.0)
        file_id = "qg_source_order_forced_divergence"
        compressor.ingest_file(_SOURCE_ORDER_DOC, file_id)
        nodes = sorted(
            (n for nid, n in compressor.chunks.items() if nid.startswith(file_id)),
            key=lambda n: n.metadata["position"],
        )
        assert len(nodes) >= 4, "fixture must yield multiple real nodes, not merge to one"

        # The later the section, the higher its importance: the reverse of the document order.
        for idx, node in enumerate(nodes):
            node.importance = float(idx + 1)

        # Precondition holds by construction: importance order != document order.
        importance_order = [
            n.metadata["position"] for n in sorted(nodes, key=lambda n: n.importance, reverse=True)
        ]
        document_order = [n.metadata["position"] for n in nodes]
        assert importance_order != document_order, "forced divergence did not take effect"

        response = compressor._generate_skeleton(file_id, query=None)
        result = grade_source_order(response.skeleton_text, _SOURCE_ORDER_MARKERS)
        assert result.passed, (
            "render loop must emit sections in document order even when node "
            f"importance is reversed: missing={result.missing}\n"
            f"--- skeleton ---\n{response.skeleton_text}"
        )
        assert result.score == 1.0


# evaluate_compressor must rank compressors: a correct one passes the whole corpus, an empty
# one fails it, and a partial one scores strictly in between.


class TestBidirectionalCompressorEvaluation:
    def test_identity_compressor_passes_entire_corpus(self) -> None:
        """A compressor that returns the source text passes for every fixture."""
        report = evaluate_compressor(identity_compressor, ALL_FIXTURES)
        assert isinstance(report, CorpusReport)
        assert report.all_passed, (
            f"identity compressor should pass every fixture; " f"failed={report.failed_fixture_ids}"
        )
        for fixture_report in report.fixture_reports:
            assert isinstance(fixture_report, CorpusFixtureReport)
            assert fixture_report.answerability.score == 1.0
            assert fixture_report.byte_identity.score == 1.0

    def test_empty_compressor_fails_entire_corpus(self) -> None:
        """A compressor that returns nothing fails for every fixture."""
        report = evaluate_compressor(empty_compressor, ALL_FIXTURES)
        assert not report.all_passed
        assert set(report.failed_fixture_ids) == {f.fixture_id for f in ALL_FIXTURES}
        for fixture_report in report.fixture_reports:
            assert fixture_report.answerability.score == 0.0
            assert fixture_report.byte_identity.score == 0.0

    def test_partial_compressor_scores_strictly_between_pass_and_fail(self) -> None:
        """A compressor that keeps one of three sections scores between 0 and 1."""
        report = evaluate_compressor(first_paragraph_compressor, [PROSE_FIXTURE])
        (fixture_report,) = report.fixture_reports
        assert 0.0 < fixture_report.answerability.score < 1.0, fixture_report.answerability
        assert 0.0 < fixture_report.byte_identity.score < 1.0, fixture_report.byte_identity
        assert not fixture_report.passed
        assert not report.all_passed
