"""Reranking of search results with a cross-encoder.

The first search step returns a pool of candidates. A cross-encoder then scores each pair of query
and candidate, and the candidates are sorted by this score. The step is optional and disabled by
default.

The scorer is passed as a function, so this module does not load a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeVar
from collections.abc import Callable, Sequence

T = TypeVar("T")


class RerankScorer(Protocol):
    """Scores documents for a query.

    Returns one number for each document, in the same order. A higher number means more relevant.
    """

    def __call__(self, query: str, documents: Sequence[str]) -> Sequence[float]: ...


@dataclass(frozen=True)
class RerankConfig:
    """Settings for reranking."""

    enabled: bool = False
    # Number of candidates to rerank. The model runs once for each of them.
    pool_size: int = 50
    # Skip reranking if the first candidate leads the second by more than this score. The first
    # search step is then unlikely to be improved. 0.0 always reranks.
    confidence_skip_margin: float = 0.0


def rerank_candidates(
    query: str,
    candidates: list[T],
    *,
    text_of: Callable[[T], str],
    score_of: Callable[[T], float],
    scorer: RerankScorer,
    config: RerankConfig,
) -> tuple[list[T], bool]:
    """Reorder candidates by the score of a cross-encoder.

    The first ``pool_size`` candidates are scored and sorted. Candidates with equal scores keep
    their order, and the remaining candidates follow unchanged. The input is returned unchanged when
    reranking is disabled, the query is empty, there are fewer than two candidates, the first
    candidate leads by more than ``confidence_skip_margin``, or the scorer returns the wrong number
    of scores.

    Args:
        query: Search query
        candidates: Candidates, best first
        text_of: Returns the text of a candidate
        score_of: Returns the score of a candidate from the first search step
        scorer: Cross-encoder
        config: Settings

    Returns:
        (ordered_candidates, did_rerank)
    """
    if not config.enabled or not query or len(candidates) < 2:
        return candidates, False

    if config.confidence_skip_margin > 0.0:
        top1 = score_of(candidates[0])
        top2 = score_of(candidates[1])
        if (top1 - top2) > config.confidence_skip_margin:
            return candidates, False

    pool_size = max(0, config.pool_size)
    pool = candidates[:pool_size]
    tail = candidates[pool_size:]
    if len(pool) < 2:
        return candidates, False

    scores = list(scorer(query, [text_of(c) for c in pool]))
    if len(scores) != len(pool):
        return candidates, False

    # Sort indices, because the candidates themselves may not be comparable.
    order = sorted(range(len(pool)), key=lambda i: scores[i], reverse=True)
    reordered = [pool[i] for i in order]
    return reordered + tail, True
