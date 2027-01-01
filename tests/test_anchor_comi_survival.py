"""Anchored nodes stay in the skeleton for a query.

With a query, only the more relevant half of the nodes is considered for the skeleton. Anchored
nodes must be added to them, because nodes outside this set are not rendered.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.semantic_compressor import SemanticCompressor


# The headings define the nodes, so their number does not depend on the embedding model.
# Five sections and a title give about six nodes and 1,400 tokens.
def _build_sectioned_doc() -> str:
    sections = []
    for topic in ("Authentication", "Billing", "Resilience", "Caching", "Webhooks"):
        body = " ".join(
            f"Sentence {k} about the {topic} subsystem behavior and design "
            f"rationale that is unique to {topic} number {k}."
            for k in range(20)
        )
        sections.append(f"## {topic}\n\n{body}")
    return "# System Overview\n\n" + "\n\n".join(sections)


SECTIONED_DOC = _build_sectioned_doc()
QUERY = "Authentication login session token credentials and identity verification"


def _extract_anchor_ids(skeleton_text: str):
    anchors = []
    for line in skeleton_text.splitlines():
        if "[ANCHOR]" in line and line.startswith("["):
            anchors.append(line.split("]")[0][1:])
    return anchors


def test_comi_coarse_pass_never_drops_explicit_anchor():
    compressor = SemanticCompressor(skeleton_ratio=0.34)
    compressor.ingest_file(SECTIONED_DOC, "anchor_comi_doc")

    node_ids = list(compressor.graphs["anchor_comi_doc"].nodes())
    # The relevance filter only runs with more than three nodes.
    assert len(node_ids) > 3, f"expected >3 nodes for the COMI path, got {len(node_ids)}"

    # The node with the lowest relevance is not in the half that the filter keeps.
    ranked = compressor.search_semantic_with_scores(
        QUERY, file_id="anchor_comi_doc", top_k=len(node_ids)
    )
    assert ranked, "search returned no ranked nodes"
    lowest_node = ranked[-1][0]

    resp = compressor._generate_skeleton(
        "anchor_comi_doc",
        query=QUERY,
        anchor_node_ids={lowest_node},
    )
    anchors = _extract_anchor_ids(resp.skeleton_text)
    assert lowest_node in anchors, (
        f"anchored low-relevance node {lowest_node!r} was dropped by the COMI "
        f"coarse pass and never rendered; anchors present: {anchors}"
    )
