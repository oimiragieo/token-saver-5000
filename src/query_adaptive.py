"""Compression ratios of document sections that depend on a query.

A section that is relevant to the query keeps a larger share of its content than other sections.
"""

from typing import List, Optional

import numpy as np


def compute_section_ratios(
    sections: List[dict],
    query_embedding: Optional[np.ndarray],
    base_ratio: float = 0.3,
    min_ratio: float = 0.05,
    max_ratio: float = 1.0,
) -> List[float]:
    """Return the share of its content that each section keeps.

    The ratio of a section is proportional to its cosine similarity with the query, and the average
    is ``base_ratio``. ``min_ratio`` and ``max_ratio`` then limit each value, so the final average
    can differ. All sections get ``base_ratio`` when there is no query or when no section has a
    positive similarity.

    Args:
        sections: Dictionaries with the key "embedding". The value None counts as similarity 0.
        query_embedding: Embedding of the query, or None without a query
        base_ratio: Ratio of a section with average relevance
        min_ratio: Lowest ratio of a section
        max_ratio: Highest ratio of a section
    """
    if not sections:
        return []

    if len(sections) == 1:
        return [max(min_ratio, min(max_ratio, base_ratio))]

    if query_embedding is None:
        return [base_ratio] * len(sections)

    query_norm = np.linalg.norm(query_embedding)
    if query_norm == 0:
        return [base_ratio] * len(sections)

    relevance_scores = []
    for section in sections:
        emb = section["embedding"]
        emb_norm = 0.0 if emb is None else np.linalg.norm(emb)
        if emb_norm == 0:
            relevance_scores.append(0.0)
        else:
            sim = float(np.dot(emb, query_embedding) / (emb_norm * query_norm))
            relevance_scores.append(max(0.0, sim))

    total_relevance = sum(relevance_scores)
    if total_relevance == 0:
        return [base_ratio] * len(sections)

    n = len(sections)
    total_budget = base_ratio * n
    ratios = []
    for score in relevance_scores:
        ratio = (score / total_relevance) * total_budget
        ratio = max(min_ratio, min(max_ratio, ratio))
        ratios.append(ratio)

    return ratios
