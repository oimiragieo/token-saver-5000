"""Three versions of a document in one result: headline, summary and full text."""

import math
from typing import Dict, List


def generate_multi_level_skeleton(
    nodes: List[dict],
    headline_ratio: float = 0.10,
    summary_ratio: float = 0.30,
) -> Dict[str, dict]:
    """Return the most important nodes, a larger selection of them, and all nodes.

    Args:
        nodes: Dictionaries with node_id, text and importance, in document order
        headline_ratio: Share of the nodes in the headline
        summary_ratio: Share of the nodes in the summary

    Returns:
        The levels ``headline``, ``summary`` and ``full``, each with ``nodes``, ``text`` and
        ``node_count``. All levels keep the document order.
    """
    if not nodes:
        empty = {"nodes": [], "text": "", "node_count": 0}
        return {"headline": dict(empty), "summary": dict(empty), "full": dict(empty)}

    ranked = sorted(nodes, key=lambda n: n.get("importance", 0), reverse=True)

    n = len(ranked)
    headline_k = max(1, math.ceil(n * headline_ratio))
    summary_k = max(headline_k, math.ceil(n * summary_ratio))

    headline_ids = {node["node_id"] for node in ranked[:headline_k]}
    summary_ids = {node["node_id"] for node in ranked[:summary_k]}

    headline_nodes = [node for node in nodes if node["node_id"] in headline_ids]
    summary_nodes = [node for node in nodes if node["node_id"] in summary_ids]
    full_nodes = list(nodes)

    def build_tier(tier_nodes):
        text = " ".join(n["text"] for n in tier_nodes)
        return {
            "nodes": [n["node_id"] for n in tier_nodes],
            "text": text,
            "node_count": len(tier_nodes),
        }

    return {
        "headline": build_tier(headline_nodes),
        "summary": build_tier(summary_nodes),
        "full": build_tier(full_nodes),
    }
