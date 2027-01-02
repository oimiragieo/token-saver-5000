"""Detection of passages in a document that say nearly the same.

Ingest uses only ``pick_diverse``, which keeps repetition out of the skeleton without removing
text. ``collapse_redundant_nodes`` discards text, so do not use it for a document whose original
content must stay available.
"""

from collections.abc import Sequence

import numpy as np

from .env_settings import env_int

# The time for comparing all pairs grows with the square of the number of nodes. Nodes beyond this
# limit are kept but not compared.
_MAX_DEDUP_NODES: int = env_int("MAX_DEDUP_NODES", 1000)

# Cosine similarity from which two passages count as repetition in a skeleton.
NEAR_DUPLICATE_THRESHOLD = 0.92


def pick_diverse(
    ranked: Sequence[tuple[str, np.ndarray | None]],
    count: int,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
    max_nodes: int = _MAX_DEDUP_NODES,
) -> list[str]:
    """Pick ``count`` node ids in rank order, leaving near-duplicates until last.

    A node is passed over while it is at least ``threshold`` similar to one already
    picked, and used only when the distinct nodes run out. The number of picks is
    therefore always ``min(count, len(ranked))``.

    Args:
        ranked: ``(node_id, embedding)`` pairs, most important first.
        count: How many node ids to return.
        threshold: Cosine similarity from which two nodes count as near-duplicates.
        max_nodes: Number of top-ranked nodes that are compared. The rest are taken in rank
            order.
    """
    picked: list[str] = []
    passed_over: list[str] = []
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
    nodes: dict[str, dict],
    threshold: float = 0.9,
    max_nodes: int = _MAX_DEDUP_NODES,
) -> list[dict]:
    """Return the pairs of nodes in a document that are nearly the same.

    Args:
        nodes: Node IDs with dictionaries that contain the key "embedding"
        threshold: Cosine similarity from which two nodes are a pair
        max_nodes: Number of nodes that are compared. The others are left out of the result.
    """
    if len(nodes) < 2:
        return []

    node_list = list(nodes.items())[:max_nodes]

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
    nodes: dict[str, dict],
    threshold: float = 0.9,
) -> dict[str, dict]:
    """Replace each group of near-duplicate nodes with its first node.

    Every node gets an ``occurrence_count``, and the node of a group also gets
    ``collapsed_from`` with the IDs of the group.

    Args:
        nodes: Node IDs with dictionaries that contain the key "embedding"
        threshold: Cosine similarity from which two nodes belong together
    """
    if len(nodes) < 2:
        return dict(nodes)

    duplicates = find_intra_duplicates(nodes, threshold)

    # Union-find structure: nodes of a group lead to the same root.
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

    groups: dict[str, list[str]] = {}
    for nid in nodes:
        root = find(nid)
        groups.setdefault(root, []).append(nid)

    collapsed = {}
    for representative, members in groups.items():
        node_data = dict(nodes[representative])
        node_data["occurrence_count"] = len(members)
        if len(members) > 1:
            node_data["collapsed_from"] = members
        collapsed[representative] = node_data

    return collapsed
