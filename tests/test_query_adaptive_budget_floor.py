"""A query does not reduce the skeleton below the requested ratio.

For a query, the number of nodes depends on the relevance of the sections. If one section has
most of the relevance, only a few nodes reach the ratio. The result must still contain
``max(1, int(len(file_nodes) * effective_ratio))`` nodes.
"""

from __future__ import annotations

from unittest.mock import patch

import src.query_adaptive as query_adaptive_module
from src.semantic_compressor import SemanticCompressor

_TOPICS = (
    "Authentication",
    "Billing",
    "Resilience",
    "Caching",
    "Webhooks",
    "Migrations",
    "Telemetry",
    "RateLimiting",
    "Scheduling",
    "Search",
)


def _build_ten_topic_doc() -> str:
    """A document with ten sections under H2 headings.

    The sections use different words. Similar sections would be combined into one node.
    """
    sections = []
    for topic in _TOPICS:
        body = " ".join(
            f"Sentence {k} about the {topic} subsystem behavior and design "
            f"rationale that is unique to {topic} number {k}."
            for k in range(20)
        )
        sections.append(f"## {topic}\n\n{body}")
    return "# Overview\n\n" + "\n\n".join(sections)


def _anchor_count(skeleton_text: str) -> int:
    return skeleton_text.count("[ANCHOR]")


class TestQueryAdaptiveBudgetNeverCollapsesBelowFloor:
    def test_concentrated_relevance_does_not_collapse_budget_to_one(self):
        # Fixed skeleton_ratio (not "auto") so the proportional floor is a
        # known, stable number for this test.
        compressor = SemanticCompressor(skeleton_ratio=0.2)
        file_id = "budget_floor_doc"
        compressor.ingest_file(_build_ten_topic_doc(), file_id=file_id)

        file_nodes = [(nid, compressor.chunks[nid]) for nid in compressor.graphs[file_id].nodes()]
        n = len(file_nodes)
        floor = max(1, int(n * compressor.skeleton_ratio))
        assert n >= 8, f"expected ~10 nodes from the 10-topic doc, got {n}"
        assert floor >= 2, (
            "test requires a document large enough for the proportional floor "
            f"to exceed 1 node (got floor={floor} for n={n}) — otherwise the "
            "collapsed-to-1 bug is indistinguishable from correct behavior"
        )

        # Almost all relevance is in one section, so only one node reaches the ratio of 0.2.
        concentrated_ratios = [0.9] + [0.01] * (n - 1)

        # "pagerank" skips the relevance filter, which would remove nodes as well.
        with patch.object(
            query_adaptive_module,
            "compute_section_ratios",
            return_value=concentrated_ratios,
        ):
            skeleton = compressor._generate_skeleton(
                file_id, query="topic 0 subsystem behavior", selection_strategy="pagerank"
            )

        anchors = _anchor_count(skeleton.skeleton_text)
        assert anchors >= floor, (
            f"{anchors} of {n} nodes are anchors, expected at least {floor} for "
            f"skeleton_ratio={compressor.skeleton_ratio}"
        )

    def test_uniform_relevance_is_unaffected_by_the_clamp(self):
        """If all topics are about equally relevant, the minimum does not change the result."""
        compressor = SemanticCompressor(skeleton_ratio=0.2)
        file_id = "budget_floor_uniform_doc"
        compressor.ingest_file(_build_ten_topic_doc(), file_id=file_id)

        file_nodes = [(nid, compressor.chunks[nid]) for nid in compressor.graphs[file_id].nodes()]
        n = len(file_nodes)
        uniform_ratios = [0.2] * n  # every node exactly at effective_ratio

        with patch.object(
            query_adaptive_module, "compute_section_ratios", return_value=uniform_ratios
        ):
            skeleton = compressor._generate_skeleton(
                file_id, query="topic 0 subsystem behavior", selection_strategy="pagerank"
            )

        anchors = _anchor_count(skeleton.skeleton_text)
        # All ratios reach 0.2, so the number of nodes stays n.
        assert anchors == n
