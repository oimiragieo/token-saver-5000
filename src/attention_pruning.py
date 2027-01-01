"""Select the nodes that are most similar to a query.

The idea comes from AttentionRAG (arXiv:2503.10720). This module uses the similarity of embeddings,
not the attention of a language model.
"""

import math
from typing import Dict, List

import numpy as np


def score_nodes_by_relevance(
    node_embeddings: Dict[str, np.ndarray],
    query_embedding: np.ndarray,
) -> Dict[str, float]:
    """Return the cosine similarity of each node to the query, by node ID.

    The scores are between 0 and 1. A negative similarity and a zero vector give 0.
    """
    if not node_embeddings:
        return {}

    query_norm = np.linalg.norm(query_embedding)
    if query_norm == 0:
        return {nid: 0.0 for nid in node_embeddings}

    scores = {}
    for node_id, emb in node_embeddings.items():
        emb_norm = np.linalg.norm(emb)
        if emb_norm == 0:
            scores[node_id] = 0.0
        else:
            sim = float(np.dot(emb, query_embedding) / (emb_norm * query_norm))
            scores[node_id] = max(0.0, sim)

    return scores


def prune_by_relevance(
    node_embeddings: Dict[str, np.ndarray],
    query_embedding: np.ndarray,
    keep_ratio: float = 0.5,
) -> List[str]:
    """Return the IDs of the nodes that are most similar to the query, best first.

    Args:
        node_embeddings: Embeddings by node ID
        query_embedding: Embedding of the query
        keep_ratio: Fraction of the nodes to keep, from 0.0 to 1.0. The number is rounded up, and
            at least one node is kept.
    """
    if not node_embeddings:
        return []

    scores = score_nodes_by_relevance(node_embeddings, query_embedding)
    sorted_nodes = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    k = max(1, math.ceil(len(sorted_nodes) * keep_ratio))
    return [node_id for node_id, _ in sorted_nodes[:k]]
