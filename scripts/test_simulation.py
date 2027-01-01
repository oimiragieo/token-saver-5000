#!/usr/bin/env python3
"""
Print the ratio that the adaptive rate allocator selects as a context window fills up.

The input is a generated graph, not a document, and no text is compressed. With PyTorch the
allocator is an untrained network that samples its output, so the ratios carry no meaning beyond
this demonstration. The seeds make them repeatable.

Usage:
    python scripts/test_simulation.py
"""

import random
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adaptive_rate_allocator import AdaptiveRateAllocator

CONTEXT_WINDOW_TOKENS = 128_000
DOCUMENT_TOKENS = 45_000
NODES = 100
USED_SHARES = (0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)


def build_graph() -> nx.Graph:
    """Return a chain of nodes with random cross-references."""
    graph = nx.path_graph(NODES)
    for node in range(6, NODES):
        if random.random() > 0.7:
            graph.add_edge(random.randint(0, node - 2), node)
    return graph


def main() -> int:
    random.seed(0)
    try:
        import torch
    except ImportError:
        print("Allocator: deterministic (PyTorch is not installed)")
    else:
        torch.manual_seed(0)
        print("Allocator: untrained network (PyTorch)")

    graph = build_graph()
    allocator = AdaptiveRateAllocator()
    print(f"Document: {DOCUMENT_TOKENS} tokens in {NODES} nodes")
    print(f"Context window: {CONTEXT_WINDOW_TOKENS} tokens\n")
    print(f"{'Used':>5} {'Available':>10} {'Ratio':>7} {'Outline':>8}  Fits")
    for used in USED_SHARES:
        available = round(CONTEXT_WINDOW_TOKENS * (1 - used))
        ratio, _ = allocator(graph, available, CONTEXT_WINDOW_TOKENS, query_priority=0.5)
        outline = round(DOCUMENT_TOKENS * ratio)
        fits = "yes" if outline <= available else "no"
        print(f"{used:>5.0%} {available:>10} {ratio:>7.2f} {outline:>8}  {fits}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
