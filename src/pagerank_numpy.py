"""PageRank with NumPy for installations without SciPy."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def pagerank_numpy(
    graph: Any,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1.0e-6,
) -> Dict[str, float]:
    """Return the PageRank of each node, calculated with a dense matrix.

    An undirected edge counts in both directions, as in NetworkX. An edge without a ``weight`` has
    the weight 1. If the calculation does not converge within ``max_iter`` steps, the last result is
    returned.
    """
    nodes = list(graph)
    n = len(nodes)
    if n == 0:
        return {}

    index = {node: i for i, node in enumerate(nodes)}
    # M[v, u] is the weight of the edge from u to v divided by the weight of all edges from u.
    M = np.zeros((n, n), dtype=np.float64)
    if graph.is_directed():
        edges = graph.edges(data=True)
        for u, v, data in edges:
            M[index[v], index[u]] += float(data.get("weight", 1.0))
    else:
        for u, v, data in graph.edges(data=True):
            w = float(data.get("weight", 1.0))
            M[index[v], index[u]] += w
            M[index[u], index[v]] += w

    col_sums = M.sum(axis=0)
    dangling = col_sums == 0
    safe_sums = col_sums.copy()
    safe_sums[dangling] = 1.0
    M /= safe_sums

    x = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = np.full(n, 1.0 / n, dtype=np.float64)
    dangling_mask = dangling.astype(np.float64)

    for _ in range(max_iter):
        x_last = x
        dangling_sum = float(dangling_mask @ x)
        x = alpha * (M @ x + dangling_sum * teleport) + (1.0 - alpha) * teleport
        if np.abs(x - x_last).sum() < n * tol:
            break

    return {nodes[i]: float(x[i]) for i in range(n)}


def compute_pagerank(graph: Any, **kwargs: Any) -> Dict[str, float]:
    """Return the PageRank from NetworkX, or from ``pagerank_numpy`` if SciPy is not installed."""
    try:
        import networkx as nx

        return nx.pagerank(graph, **kwargs)
    except ImportError:
        # NetworkX imports SciPy when pagerank is called.
        return pagerank_numpy(graph, **kwargs)
