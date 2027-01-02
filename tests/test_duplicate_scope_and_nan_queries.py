"""Scope of the duplicate search, and query embeddings with NaN or infinite values.

- Functions of one file are not compared with each other, also if their names contain "_".
- A query embedding that is not finite does not change the relevance scores to NaN.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.semantic_compressor import SemanticCompressor, SemanticNode


def _node(node_id, vec, importance=0.0):
    return SemanticNode(
        node_id=node_id,
        text=node_id,
        embedding=np.array(vec, dtype=float),
        importance=importance,
    )


def test_find_duplicates_same_file_code_nodes_not_compared():
    """Similar functions of one file are not duplicates, similar functions of two files are."""
    c = SemanticCompressor()
    c.chunks = {
        "main.py::process_data": _node("main.py::process_data", [1.0, 0.0, 0.0]),
        "main.py::handle_request": _node("main.py::handle_request", [1.0, 0.0, 0.0]),
        "other.py::foo": _node("other.py::foo", [1.0, 0.0, 0.0]),
    }
    dups = c.find_duplicates(threshold=0.95)
    pairs = {frozenset((d["node_a"], d["node_b"])) for d in dups if "warning" not in d}

    # Functions of one file are not compared.
    assert frozenset(("main.py::process_data", "main.py::handle_request")) not in pairs
    # Equal embeddings in different files are duplicates.
    assert frozenset(("main.py::process_data", "other.py::foo")) in pairs


def test_max_dense_cosine_nan_query_returns_zero(monkeypatch):
    """A query embedding with NaN gives a relevance of 0.0 instead of NaN."""
    c = SemanticCompressor()
    c.chunks = {"d_n0": _node("d_n0", [1.0, 0.0, 0.0])}
    monkeypatch.setattr(c.model, "encode", lambda texts: [np.array([np.nan, np.nan, np.nan])])

    result = c._max_dense_cosine("any query text")

    assert result == 0.0
    assert not np.isnan(result)


def test_select_skeleton_ordered_nan_query_falls_back_to_importance(monkeypatch):
    """With a NaN query embedding the nodes are ordered by importance."""
    c = SemanticCompressor()
    file_nodes = [
        ("f_n0", _node("f_n0", [1.0, 0.0, 0.0], importance=0.1)),
        ("f_n1", _node("f_n1", [0.0, 1.0, 0.0], importance=0.9)),
        ("f_n2", _node("f_n2", [0.0, 0.0, 1.0], importance=0.5)),
    ]
    monkeypatch.setattr(c.model, "encode", lambda texts: [np.array([np.nan, np.nan, np.nan])])

    picked = c._select_skeleton_nodes_ordered(file_nodes, num_skeleton=2, query="x")

    # The nodes are ordered by importance: f_n1 (0.9), then f_n2 (0.5).
    assert picked == ["f_n1", "f_n2"]
