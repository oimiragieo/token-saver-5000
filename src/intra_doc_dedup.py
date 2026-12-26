"""
Intra-document redundancy detection and collapse.

Based on R-KV (arXiv:2505.24133, 2025) — extends cross-document duplicate
detection to find near-redundant passages WITHIN a single document.

Ingest uses only ``pick_diverse``, which keeps repetition out of the skeleton
without removing any text. ``collapse_redundant_nodes`` discards the text of the
nodes it folds together, so never run it on a document that must stay expandable.
"""

import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

# #212 (edge-case hardening, adversarial-repetition case): the naive
# all-pairs scan below is O(N^2) with NO ceiling, unlike the sibling
# similarity-edge builders in semantic_compressor.py / code_compressor.py
# (``_MAX_GRAPH_CHUNKS``, default 2500). This function is invoked
# UNCONDITIONALLY on every ingest with >2 chunks at the time, so a large
# adversarial or highly-repetitive document (thousands of near-identical chunks)
# could hang for minutes. Bound participation the same way: nodes beyond the cap
# are simply not compared (they remain un-collapsed, not lost -- consistent with
# the "beyond that index still exist but unconnected" contract used
# elsewhere). Overridable via MAX_DEDUP_NODES env var.
_MAX_DEDUP_NODES: int = int(os.environ.get("MAX_DEDUP_NODES", "1000"))

# Two passages at least this similar say nearly the same thing to a skeleton reader.
NEAR_DUPLICATE_THRESHOLD = 0.92


def pick_diverse(
    ranked: Sequence[Tuple[str, np.ndarray | None]],
    count: int,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
    max_nodes: int = _MAX_DEDUP_NODES,
) -> List[str]:
    """Pick ``count`` node ids in rank order, leaving near-duplicates until last.

    A node is passed over while it is at least ``threshold`` similar to one already
    picked, and used only when the distinct nodes run out. The number of picks is
    therefore always ``min(count, len(ranked))``.

    Args:
        ranked: ``(node_id, embedding)`` pairs, most important first.
        count: How many node ids to return.
        threshold: Cosine similarity from which two nodes count as near-duplicates.
        max_nodes: Only this many top-ranked nodes are compared (bounds the time
            on huge documents); the rest are taken in rank order.
    """
    picked: List[str] = []
    passed_over: List[str] = []
    compared: np.ndarray | None = None  # unit vectors of the picks, filled row by row
    rows = 0
    for position, (node_id, embedding) in enumerate(ranked):
        if len(picked) >= count:
            break
        norm = 0.0 if embedding is None else float(np.linalg.norm(embedding))
        if position < max_nodes and embedding is not None and norm > 0.0:
            unit = np.asarray(embedding, dtype=np.float64) / norm
            if compared is None:
                compared = np.empty((min(count, max_nodes, len(ranked)), unit.size))
            if rows and float(np.max(compared[:rows] @ unit)) >= threshold:
                passed_over.append(node_id)
                continue
            compared[rows] = unit
            rows += 1
        picked.append(node_id)
    return (picked + passed_over)[:count]


def find_intra_duplicates(
    nodes: Dict[str, dict],
    threshold: float = 0.9,
    max_nodes: int = _MAX_DEDUP_NODES,
) -> List[Dict]:
    """Find near-duplicate node pairs within the same document.

    Args:
        nodes: Map of node_id -> {"text": str, "embedding": np.ndarray}
        threshold: Cosine similarity threshold for duplicate detection
        max_nodes: Hard ceiling on how many nodes participate in the O(N^2)
            pairwise scan (bounds worst-case time/memory on a pathologically
            large or repetitive document). Nodes beyond this index are
            skipped, not dropped from the caller's node map.

    Returns:
        List of duplicate pairs with similarity scores
    """
    if len(nodes) < 2:
        return []

    node_list = list(nodes.items())[:max_nodes]

    # Precompute norms once (O(N)) instead of recomputing norm_b on every
    # (i, j) pair (the old code called np.linalg.norm(emb_b) inside the
    # inner loop -- O(N^2) redundant work for a value that only depends on j).
    norms = [float(np.linalg.norm(data["embedding"])) for _, data in node_list]

    duplicates = []

    for i in range(len(node_list)):
        nid_a, data_a = node_list[i]
        emb_a = data_a["embedding"]
        norm_a = norms[i]
        if norm_a == 0:
            continue

        for j in range(i + 1, len(node_list)):
            nid_b, data_b = node_list[j]
            norm_b = norms[j]
            if norm_b == 0:
                continue
            emb_b = data_b["embedding"]

            sim = float(np.dot(emb_a, emb_b) / (norm_a * norm_b))
            if sim >= threshold:
                duplicates.append(
                    {
                        "node_a": nid_a,
                        "node_b": nid_b,
                        "similarity": round(sim, 4),
                    }
                )

    return duplicates


def collapse_redundant_nodes(
    nodes: Dict[str, dict],
    threshold: float = 0.9,
) -> Dict[str, dict]:
    """Collapse near-duplicate nodes into representative nodes with counts.

    The representative node (first encountered) gets an occurrence_count
    field showing how many nodes it represents.

    Args:
        nodes: Map of node_id -> {"text": str, "embedding": np.ndarray}
        threshold: Cosine similarity threshold

    Returns:
        Collapsed node map with fewer entries
    """
    if len(nodes) < 2:
        return dict(nodes)

    duplicates = find_intra_duplicates(nodes, threshold)

    # Build union-find for grouping
    parent = {nid: nid for nid in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for dupe in duplicates:
        union(dupe["node_a"], dupe["node_b"])

    # Group by representative
    groups: Dict[str, List[str]] = {}
    for nid in nodes:
        root = find(nid)
        groups.setdefault(root, []).append(nid)

    # Build collapsed output
    collapsed = {}
    for representative, members in groups.items():
        node_data = dict(nodes[representative])
        node_data["occurrence_count"] = len(members)
        if len(members) > 1:
            node_data["collapsed_from"] = members
        collapsed[representative] = node_data

    return collapsed
