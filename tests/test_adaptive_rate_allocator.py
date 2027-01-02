from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import networkx as nx
import numpy as np
import torch

from src.adaptive_rate_allocator import (
    AdaptiveRateAllocator,
    ContextWindowAdapter,
    MultiLevelSemanticEncoder,
)
import pytest


@dataclass
class _Chunk:
    text: str
    importance: float


class _DummyCompressor:
    def __init__(self):
        self.skeleton_ratio = 0.2
        self.graphs = {"doc": nx.Graph()}
        self.graphs["doc"].add_nodes_from(["doc_n0", "doc_n1", "doc_n2", "doc_n3", "doc_n4"])
        self.chunks = {
            "doc_n0": _Chunk("main topic alpha", 0.9),
            "doc_n1": _Chunk("supporting beta", 0.8),
            "doc_n2": _Chunk("detail gamma", 0.5),
            "doc_n3": _Chunk("detail delta", 0.4),
            "doc_n4": _Chunk("detail epsilon", 0.3),
        }

    def read_skeleton(self, file_id: str, skeleton_ratio: float) -> str:
        return f"skeleton:{file_id}:{skeleton_ratio:.2f}"

    def _generate_summary(self, text: str, max_length: int = 100) -> str:
        return text[:max_length]


def test_adaptive_allocator_complexity_and_selection():
    torch.manual_seed(1234)
    np.random.seed(1234)
    allocator = AdaptiveRateAllocator(num_rate_levels=5, temperature=1.0)

    g = nx.Graph()
    g.add_nodes_from(["n1", "n2", "n3"])
    g.add_edges_from([("n1", "n2"), ("n2", "n3")])

    complexity = allocator.calculate_complexity_score(g)
    assert 0.0 <= complexity <= 1.0
    assert allocator.calculate_complexity_score(nx.Graph()) == 0.0

    logits = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    soft, idx = allocator.gumbel_softmax_rate_selection(logits, hard=False)
    assert soft.shape[0] == 5
    assert 0 <= idx < 5

    hard, idx2 = allocator.gumbel_softmax_rate_selection(logits, hard=True)
    assert hard.shape[0] == 5
    assert 0 <= idx2 < 5

    ratio, diag = allocator(g, available_context_tokens=20000, max_context_tokens=100000)
    assert 0.09 <= ratio <= 0.31
    assert "complexity" in diag
    assert "selection_probs" in diag


def test_context_window_adapter_and_multilevel_encoder():
    compressor = _DummyCompressor()
    adapter = ContextWindowAdapter(compressor)
    out = adapter.adapt_to_context_window("doc", available_tokens=5000, max_tokens=100000)
    assert "[CONTEXT WINDOW ADAPTATION]" in out
    assert "skeleton:doc" in out

    encoder = MultiLevelSemanticEncoder(compressor)
    levels = encoder.encode_multilevel("doc", available_tokens=10000)
    assert set(levels.keys()) == {"main", "auxiliary", "detail", "available_tokens"}
    assert levels["available_tokens"] == 10000

    summary = encoder.generate_adaptive_skeleton("doc", available_tokens=2000)
    assert "MULTI-LEVEL SEMANTIC SKELETON" in summary
    assert "Context budget:" in summary
    assert "Included:" in summary


def _encoder(node_count: int):
    graph = nx.path_graph([f"doc_n{i}" for i in range(node_count)])
    compressor = MagicMock(
        graphs={"doc": graph},
        chunks={
            node: SimpleNamespace(text=f"Text {node}", importance=1 / (i + 1))
            for i, node in enumerate(graph)
        },
    )
    compressor._generate_summary.side_effect = lambda text, max_length: text
    return MultiLevelSemanticEncoder(compressor)


def test_each_node_is_labelled_with_its_own_level():
    skeleton = _encoder(20).generate_adaptive_skeleton("doc", 100_000)

    assert "Included: 20 / 20 nodes" in skeleton
    assert [skeleton.count(label) for label in ("[MAIN]", "[AUX]", "[DETAIL]")] == [3, 5, 12]


@pytest.mark.parametrize("budget", [150, 400, 800])
def test_the_result_uses_the_budget_and_stays_within_it(budget):
    from src.token_estimation import TokenEstimator

    skeleton = _encoder(60).generate_adaptive_skeleton("doc", budget)
    size = TokenEstimator().count_tokens(skeleton)

    assert size <= max(budget, 300)  # The nine main nodes are always included.
    assert size > min(budget, 800) * 0.8


def test_a_short_document_shows_its_most_important_node():
    skeleton = _encoder(3).generate_adaptive_skeleton("doc", 100)

    assert "[doc_n0] [MAIN]" in skeleton


def _make_semantic_node(text="test", importance=0.5, embedding=None):
    node = MagicMock()
    node.text = text
    node.importance = importance
    node.embedding = embedding if embedding is not None else np.random.rand(384).astype(np.float32)
    node.metadata = {"tokens": 10, "position": 0, "entities": []}
    return node


class TestAdaptiveRateAllocator:
    def test_forward_pass(self):
        import networkx as nx
        from src.adaptive_rate_allocator import AdaptiveRateAllocator

        ara = AdaptiveRateAllocator(num_rate_levels=5, temperature=1.5)
        graph = nx.Graph()
        graph.add_edge("n0", "n1", weight=0.5)
        graph.add_edge("n1", "n2", weight=0.3)

        ratio, diagnostics = ara(graph, available_context_tokens=5000, max_context_tokens=10000)
        assert isinstance(ratio, float)
        assert "selected_level" in diagnostics


class TestAdaptiveRateAllocator_boost4b:
    def test_context_window_adapter_no_graph(self):
        from src.adaptive_rate_allocator import ContextWindowAdapter

        compressor = MagicMock()
        compressor.graphs = {}
        adapter = ContextWindowAdapter(compressor)
        with pytest.raises(ValueError, match="not found"):
            adapter.adapt_to_context_window("missing", 1000, 5000)

    def test_multilevel_encoder_include_auxiliary(self):
        from src.adaptive_rate_allocator import MultiLevelSemanticEncoder

        compressor = MagicMock()
        import networkx as nx

        graph = nx.Graph()
        nodes = {}
        for i in range(20):
            nid = f"doc_n{i}"
            graph.add_node(nid)
            nodes[nid] = _make_semantic_node(f"Node {i}", importance=0.1 + i * 0.04)
        compressor.graphs = {"doc": graph}
        compressor.chunks = nodes

        encoder = MultiLevelSemanticEncoder(compressor)
        levels = encoder.encode_multilevel("doc", available_tokens=50000)
        assert "main" in levels
        assert "auxiliary" in levels
        assert "detail" in levels

    def test_generate_adaptive_skeleton_all_levels(self):
        from src.adaptive_rate_allocator import MultiLevelSemanticEncoder

        compressor = MagicMock()
        import networkx as nx

        graph = nx.Graph()
        nodes = {}
        for i in range(20):
            nid = f"doc_n{i}"
            graph.add_node(nid)
            nodes[nid] = _make_semantic_node(f"Node {i} content here", importance=0.1 + i * 0.04)
        compressor.graphs = {"doc": graph}
        compressor.chunks = nodes
        compressor._generate_summary.return_value = "summary text"

        encoder = MultiLevelSemanticEncoder(compressor)
        result = encoder.generate_adaptive_skeleton("doc", available_tokens=100000)
        assert "MULTI-LEVEL" in result
        assert "[MAIN]" in result
