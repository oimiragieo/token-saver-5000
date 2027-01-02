from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pytest

from src.blind_spot_detector import BlindSpotDetector, HaloEffectDetector
from unittest.mock import MagicMock
from unittest.mock import patch


@dataclass
class _Node:
    text: str
    embedding: np.ndarray
    importance: float


class _Model:
    def encode(self, texts):
        out = []
        for text in texts:
            t = text.lower()
            if "alpha" in t:
                out.append(np.array([1.0, 0.0, 0.0]))
            elif "beta" in t:
                out.append(np.array([0.0, 1.0, 0.0]))
            else:
                out.append(np.array([0.0, 0.0, 1.0]))
        return np.array(out)


class _Compressor:
    def __init__(self):
        self.model = _Model()
        self.graphs = {"doc": nx.Graph()}
        self.graphs["doc"].add_nodes_from(["doc_n0", "doc_n1", "doc_n2"])
        self.chunks = {
            "doc_n0": _Node("alpha fact", np.array([1.0, 0.0, 0.0]), 0.95),
            "doc_n1": _Node("beta detail", np.array([0.0, 1.0, 0.0]), 0.6),
            "doc_n2": _Node("gamma note", np.array([0.0, 0.0, 1.0]), 0.3),
        }

    def _generate_summary(self, text: str, max_length: int = 60) -> str:
        return text[:max_length]


def test_analyze_response_and_wrappers():
    detector = BlindSpotDetector(_Compressor(), similarity_threshold=0.5, urgency_threshold=0.3)
    report = detector.analyze_response(
        ai_response="This answer talks about alpha",
        file_id="doc",
        retrieved_node_ids=["doc_n1"],
    )
    assert report.total_blind_spots >= 1
    assert isinstance(report.recommendations, list)

    wrapped = detector.check_blind_spots(
        ai_response="This answer talks about alpha",
        file_id="doc",
        retrieved_nodes=["doc_n1"],
    )
    assert "blind_spot_nodes" in wrapped

    ok, correction = detector.validate_response_fidelity(
        ai_response="This answer talks about alpha",
        file_id="doc",
        retrieved_node_ids=["doc_n1"],
    )
    assert ok is False
    assert "critical blind spots" in correction

    formatted = detector.format_report(report)
    assert "BLIND SPOT ANALYSIS REPORT" in formatted


def test_halo_effect_detector_modes_and_missing_file():
    compressor = _Compressor()
    halo = HaloEffectDetector(compressor)
    is_hallu, claims = halo.detect_hallucination("alpha statement", "doc", confidence_threshold=0.2)
    assert is_hallu is False
    assert claims == []

    is_hallu2, claims2 = halo.detect_hallucination(
        "completely unrelated", "doc", confidence_threshold=1.1
    )
    assert is_hallu2 is True
    assert claims2

    detector = BlindSpotDetector(compressor)
    wrapped = detector.detect_hallucination("unrelated", "doc", confidence_threshold=1.1)
    assert wrapped["is_grounded"] is False
    assert wrapped["hallucination_score"] == 1.0

    with pytest.raises(ValueError, match="File missing not found"):
        detector.analyze_response("alpha", "missing", [])


def _make_semantic_node(text="test", importance=0.5, embedding=None):
    node = MagicMock()
    node.text = text
    node.importance = importance
    node.embedding = embedding if embedding is not None else np.random.rand(384).astype(np.float32)
    node.metadata = {"tokens": 10, "position": 0, "entities": []}
    return node


class TestBlindSpotDetector:
    def _make_detector(self):
        from src.blind_spot_detector import BlindSpotDetector

        compressor = MagicMock()
        compressor.model.encode.return_value = [np.random.rand(384)]
        detector = BlindSpotDetector(compressor)
        return detector, compressor

    def test_urgency_levels(self):
        detector, _ = self._make_detector()
        # The score is the product of both arguments. Critical: at least 0.6.
        level, score = detector._calculate_urgency(0.8, 0.8)
        assert level == "critical"
        # High: at least 0.4.
        level, score = detector._calculate_urgency(0.65, 0.65)
        assert level == "high"
        # Medium: at least 0.25.
        level, score = detector._calculate_urgency(0.5, 0.55)
        assert level == "medium"
        # Low: below 0.25.
        level, score = detector._calculate_urgency(0.3, 0.3)
        assert level == "low"

    def test_analyze_response_with_retrieved_relevant(self):
        """Nodes that were retrieved are not blind spots."""
        import networkx as nx

        detector, compressor = self._make_detector()
        graph = nx.Graph()
        graph.add_node("doc_n0")
        graph.add_node("doc_n1")
        compressor.graphs = {"doc": graph}

        node0 = _make_semantic_node("relevant text", importance=0.3)
        node1 = _make_semantic_node("other text", importance=0.2)
        compressor.chunks = {"doc_n0": node0, "doc_n1": node1}

        # Both nodes are similar to the response.
        with patch("src.blind_spot_detector.cosine_similarity", return_value=[[0.85]]):
            report = detector.analyze_response("response text", "doc", ["doc_n0", "doc_n1"])
            assert report.total_blind_spots == 0

    def test_analyze_response_high_spots(self):
        """Important nodes that were not retrieved are blind spots."""
        import networkx as nx

        detector, compressor = self._make_detector()
        graph = nx.Graph()
        for i in range(5):
            graph.add_node(f"doc_n{i}")
        compressor.graphs = {"doc": graph}

        nodes = {}
        for i in range(5):
            nodes[f"doc_n{i}"] = _make_semantic_node(f"Node {i} content", importance=0.7)
        compressor.chunks = nodes
        compressor._generate_summary.return_value = "summary"

        sim_values = [[[0.75]]] * 5
        with patch("src.blind_spot_detector.cosine_similarity", side_effect=sim_values):
            report = detector.analyze_response("query", "doc", [])
            assert report.total_blind_spots > 0

    def test_validate_response_critical(self):
        detector, compressor = self._make_detector()
        mock_report = MagicMock()
        mock_report.critical_blind_spots = 2
        mock_report.auto_inject = ["n0"]
        with patch.object(detector, "analyze_response", return_value=mock_report):
            valid, msg = detector.validate_response_fidelity("response", "doc", [])
            assert not valid
            assert "incomplete" in msg

    def test_hallucination_detector_no_graph(self):
        from src.blind_spot_detector import HaloEffectDetector

        compressor = MagicMock()
        compressor.model.encode.return_value = [np.random.rand(384)]
        compressor.graphs = {}
        detector = HaloEffectDetector(compressor)
        is_hall, claims = detector.detect_hallucination("response", "doc")
        assert is_hall is False
        assert claims == []
