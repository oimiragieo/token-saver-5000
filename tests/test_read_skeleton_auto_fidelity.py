"""read_skeleton uses the adaptive skeleton ratio unless the caller sets one.

With a fixed ratio of 0.2 a document with up to five nodes shows a single node. The server
therefore builds the compressor with ``"auto"``, which keeps 80% of the nodes of documents
below 8k tokens. ``SemanticCompressor()`` itself still defaults to 0.2, which the public
benchmark uses.
"""

from __future__ import annotations

from src.semantic_compressor import SemanticCompressor, compute_adaptive_ratio


def _build_multi_node_doc() -> str:
    """A document of about 1,400 tokens with six sections, one node each.

    The headings define the nodes, so the number does not depend on the embedding model.
    """
    sections = []
    for topic in (
        "Authentication",
        "Billing",
        "Resilience",
        "Caching",
        "Webhooks",
    ):
        body = " ".join(
            f"Sentence {k} about the {topic} subsystem behavior and design "
            f"rationale that is unique to {topic} number {k}."
            for k in range(20)
        )
        sections.append(f"## {topic}\n\n{body}")
    return "# System Overview\n\n" + "\n\n".join(sections)


# Resolved at import: a multi-node prose-like doc (~6 nodes, ~1.4k tokens).
_FIVE_NODE_PROSE = _build_multi_node_doc()


def _count_anchor_nodes(skeleton_text: str) -> int:
    return skeleton_text.count("[ANCHOR]")


def _count_hidden_nodes(skeleton_text: str) -> int:
    return skeleton_text.count("[HIDDEN]")


class TestProductionReadSkeletonIsFaithful:
    """read_skeleton shows most nodes of a small document."""

    def test_production_factory_default_is_auto(self):
        """code_adapter_config sets skeleton_ratio to "auto"."""
        from src.semantic_modulator.app.server_factory_service import (
            ServerFactoryService,
        )

        config = ServerFactoryService.code_adapter_config(preload_code_model=False)
        assert config["skeleton_ratio"] == "auto", (
            "Production MCP compressor must build with adaptive 'auto' ratio so "
            "small/medium docs are faithful, not floored to 1 node."
        )

    def test_small_prose_doc_surfaces_majority_of_nodes(self):
        """At least 80% of the nodes of a small document are shown."""
        compressor = SemanticCompressor(skeleton_ratio="auto")
        result = compressor.ingest_file(_FIVE_NODE_PROSE, "faithful_prose")
        assert result is not None
        skeleton = compressor._generate_skeleton("faithful_prose")

        total = skeleton.total_nodes
        anchors = _count_anchor_nodes(skeleton.skeleton_text)

        # The doc must produce several nodes for this test to be meaningful.
        assert total >= 5, f"expected >= 5 nodes for the fixture, got {total}"
        # 80% of the nodes, rounded down, and at least 4.
        expected_min = max(4, int(total * 0.8))
        assert anchors >= expected_min, (
            f"auto ratio should surface >= 80% of nodes (>= {expected_min}); "
            f"got {anchors}/{total} anchors. skeleton:\n{skeleton.skeleton_text}"
        )

    def test_fixed_ratio_shows_fewer_nodes(self):
        """A ratio of 0.2 shows fewer nodes of the same document than "auto"."""
        aggressive = SemanticCompressor(skeleton_ratio=0.2)
        aggressive.ingest_file(_FIVE_NODE_PROSE, "aggressive_prose")
        aggr_skeleton = aggressive._generate_skeleton("aggressive_prose")
        aggr_total = aggr_skeleton.total_nodes
        aggr_anchors = _count_anchor_nodes(aggr_skeleton.skeleton_text)

        auto = SemanticCompressor(skeleton_ratio="auto")
        auto.ingest_file(_FIVE_NODE_PROSE, "auto_prose")
        auto_skeleton = auto._generate_skeleton("auto_prose")
        auto_anchors = _count_anchor_nodes(auto_skeleton.skeleton_text)

        # 0.2 floors to int(N*0.2) which is 1 for a 5-6 node doc.
        assert aggr_anchors == max(
            1, int(aggr_total * 0.2)
        ), f"0.2 should floor to int(N*0.2) anchors; got {aggr_anchors}/{aggr_total}"
        assert (
            auto_anchors > aggr_anchors
        ), f"auto ({auto_anchors}) must surface more than 0.2 ({aggr_anchors})"


class TestExplicitAggressiveModePreserved:
    """0.2 stays reachable as an explicit aggressive ratio (mode not lost)."""

    def test_explicit_0_2_still_floors_small_doc(self):
        """Passing skeleton_ratio=0.2 explicitly yields the aggressive 1-node form."""
        compressor = SemanticCompressor(skeleton_ratio=0.2)
        assert compressor.skeleton_ratio == 0.2
        compressor.ingest_file(_FIVE_NODE_PROSE, "explicit_aggressive")
        skeleton = compressor._generate_skeleton("explicit_aggressive")
        total = skeleton.total_nodes
        anchors = _count_anchor_nodes(skeleton.skeleton_text)
        # Aggressive: the doc floors to int(N*0.2) anchors (1 for a 5-6 node doc).
        assert anchors == max(1, int(total * 0.2)), (
            f"explicit 0.2 must remain the aggressive floored form; " f"got {anchors}/{total}"
        )

    def test_adapter_accepts_explicit_aggressive_ratio(self):
        """CodeCompressionAdapter still accepts an explicit float ratio."""
        from src.code_compression_adapter import CodeCompressionAdapter

        adapter = CodeCompressionAdapter(skeleton_ratio=0.2)
        assert adapter.skeleton_ratio == 0.2
        assert adapter._text_compressor.skeleton_ratio == 0.2


class TestHiddenLineCarriesSummary:
    """Hidden nodes render the already-computed summary (feature d)."""

    def test_hidden_line_includes_node_summary(self):
        """A [HIDDEN] line surfaces a non-empty content summary, not just a pointer."""
        # Aggressive ratio guarantees multiple HIDDEN nodes on a multi-node doc.
        compressor = SemanticCompressor(skeleton_ratio=0.2)
        compressor.ingest_file(_FIVE_NODE_PROSE, "hidden_summary_doc")
        skeleton = compressor._generate_skeleton("hidden_summary_doc")

        lines = skeleton.skeleton_text.splitlines()
        hidden_lines = [ln for ln in lines if "[HIDDEN]" in ln]
        assert hidden_lines, f"expected at least one [HIDDEN] line:\n{skeleton.skeleton_text}"

        # A hidden node is rendered as "[node_id] [HIDDEN] - {summary}".
        def _carries_summary(line: str) -> bool:
            idx = line.find("[HIDDEN]")
            if idx < 0:
                return False
            tail = line[idx + len("[HIDDEN]") :].lstrip(" -").strip()
            return len(tail) > 0

        assert any(
            _carries_summary(ln) for ln in hidden_lines
        ), f"no hidden line contains a summary:\n{skeleton.skeleton_text}"

    def test_hidden_line_preserves_drilldown_pointer(self):
        """The hidden line still references modulate_region for drill-down."""
        compressor = SemanticCompressor(skeleton_ratio=0.2)
        compressor.ingest_file(_FIVE_NODE_PROSE, "hidden_pointer_doc")
        skeleton = compressor._generate_skeleton("hidden_pointer_doc")
        assert (
            "[HIDDEN]" in skeleton.skeleton_text
        ), f"expected hidden nodes at aggressive ratio:\n{skeleton.skeleton_text}"
        assert (
            "modulate_region" in skeleton.skeleton_text
        ), "hidden lines must keep the modulate_region drill-down pointer"


class TestAdaptiveCurveHasNoCliff:
    """The adaptive ratio decreases gradually with the size of the document."""

    def test_curve_is_monotonically_non_increasing(self):
        """A larger document never keeps a higher share of its nodes."""
        sizes = [0, 1000, 7999, 8000, 20000, 31999, 32000, 60000, 99999, 100000, 500000]
        ratios = [compute_adaptive_ratio(s) for s in sizes]
        for prev, cur in zip(ratios, ratios[1:]):
            assert cur <= prev, f"curve not monotone: {prev} -> {cur}"

    def test_no_single_step_exceeds_first_step(self):
        """No transition between tiers is larger than the first one, from 0.8 to 0.5."""
        boundaries = [7999, 8000, 31999, 32000, 99999, 100000]
        ratios = [compute_adaptive_ratio(b) for b in boundaries]
        deltas = [
            compute_adaptive_ratio(7999) - compute_adaptive_ratio(8000),  # 0.8 -> 0.5
            compute_adaptive_ratio(31999) - compute_adaptive_ratio(32000),  # 0.5 -> 0.2
            compute_adaptive_ratio(99999) - compute_adaptive_ratio(100000),  # 0.2 -> 0.1
        ]
        assert all(d >= 0 for d in deltas), f"non-monotone deltas: {deltas}"
        first_step = deltas[0]
        assert all(d <= first_step + 1e-9 for d in deltas), (
            f"a later tier step exceeds the first (0.8->0.5) step: {deltas} "
            f"(boundary ratios sampled: {ratios})"
        )
