"""Cosine similarity between the rows of matrices.

Dense matrices are processed with NumPy, because the Docker image does not contain scikit-learn.
Sparse SciPy matrices are passed to scikit-learn, which is imported only when it is needed.
"""

from __future__ import annotations

from itertools import repeat
from typing import Any

import numpy as np


def _unit_normalize_rows(arr: Any) -> tuple[np.ndarray, bool]:
    """Return the rows scaled to length 1 and whether the input has the type float32.

    Each row is first divided by its largest absolute value, so that the squares of large values do
    not overflow. Rows of zeros stay unchanged.

    Raises:
        ValueError: If the input is not a matrix, is empty, or contains NaN or infinite values
    """
    raw = np.asarray(arr)
    is_f32 = raw.dtype == np.float32
    if raw.ndim != 2:
        raise ValueError(f"The input must have 2 dimensions, but it has {raw.ndim}.")
    if raw.size == 0 or raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(
            f"The input has {raw.shape[0]} rows and {raw.shape[1]} columns, "
            "but it must have at least one of each."
        )
    x_f64 = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(x_f64).all():
        raise ValueError("The input contains NaN or infinite values.")
    row_max = np.max(np.abs(x_f64), axis=1, keepdims=True)
    scaled = np.divide(x_f64, row_max, out=np.zeros_like(x_f64), where=row_max > 0.0)
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    unit = np.divide(scaled, norm, out=np.zeros_like(scaled), where=norm > 0.0)
    return unit, is_f32


def cosine_similarity(X: Any, Y: Any = None) -> np.ndarray:
    """Return the cosine similarity of each row of X with each row of Y, or of X without Y.

    The result has the type float32 when all inputs have this type, otherwise float64.
    """
    if hasattr(X, "tocsr") or (Y is not None and hasattr(Y, "tocsr")):
        from sklearn.metrics.pairwise import cosine_similarity as _sklearn_cosine_similarity

        return _sklearn_cosine_similarity(X, Y)

    x_unit, x_f32 = _unit_normalize_rows(X)
    if Y is None:
        res = x_unit @ x_unit.T
        return res.astype(np.float32, copy=False) if x_f32 else res
    y_unit, y_f32 = _unit_normalize_rows(Y)
    if x_unit.shape[1] != y_unit.shape[1]:
        raise ValueError(
            "X and Y must have the same number of columns, "
            f"but X has {x_unit.shape[1]} and Y has {y_unit.shape[1]}."
        )
    res = x_unit @ y_unit.T
    return res.astype(np.float32, copy=False) if (x_f32 and y_f32) else res


def build_similarity_edges(
    embeddings: np.ndarray,
    node_ids: list[str],
    threshold: float,
    block_size: int,
    max_chunks: int,
    *,
    normalize: bool,
) -> list[tuple[str, str, float]]:
    """Return (node, node, similarity) for the pairs whose similarity is above the threshold.

    Each pair is returned once, in the order of the nodes.

    Args:
        embeddings: One vector for each node
        node_ids: Node IDs in the order of the vectors
        threshold: Similarity that an edge must exceed
        block_size: Number of rows that are compared at once, which limits the memory use
        max_chunks: Number of nodes that are compared. Later nodes get no edges.
        normalize: Whether to scale the vectors to length 1. Otherwise they must have this length.
    """
    count = min(len(node_ids), max_chunks)
    if count < 2:
        return []

    vectors = np.asarray(embeddings[:count])
    if len(vectors) != count:
        raise ValueError("embeddings must contain a vector for each node in node_ids.")
    if normalize:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.where(norms == 0, 1.0, norms)

    ids = np.asarray(node_ids[:count], dtype=object)
    edges: list[tuple[str, str, float]] = []
    for start in range(0, count, block_size):
        scores = vectors[start : start + block_size] @ vectors.T
        for i, row in enumerate(scores, start):
            # Compare in float64, because float32 would round the threshold.
            tail = row[i + 1 :].astype(np.float64, copy=False)
            keep = tail > threshold
            if keep.any():
                edges.extend(zip(repeat(node_ids[i]), ids[i + 1 :][keep], tail[keep].tolist()))
    return edges
