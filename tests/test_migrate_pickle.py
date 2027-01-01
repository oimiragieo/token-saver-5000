"""Pickle storage files are converted to the current format."""

import os
import pickle
import sys

import networkx as nx
import numpy as np
import pytest

from scripts import migrate_pickle
from src.afm import FidelityLevel, ImportanceLevel, Message
from src.persistence import PersistenceManager
from src.semantic_compressor import SemanticNode


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr("src.persistence.CHROMADB_AVAILABLE", False)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    # The pickle files contain the node class under this module name.
    monkeypatch.setattr(SemanticNode, "__module__", "src.semantic_compressor")
    (tmp_path / "documents").mkdir()
    (tmp_path / "afm_history").mkdir()
    return tmp_path


def _document(node_ids=("doc.v1_n0", "doc.v1_n1")):
    graph = nx.Graph()
    graph.add_edge(*node_ids, weight=0.9)
    return {
        "file_id": "doc.v1",
        "chunks": {
            node_id: SemanticNode(
                node_id, f"text {i}", np.arange(3, dtype="float32") + i, 0.5, {"position": i}
            )
            for i, node_id in enumerate(node_ids)
        },
        "graph_data": nx.node_link_data(graph, edges="links"),
        "metadata": {"title": "Example"},
    }


def _run(monkeypatch, storage, *arguments):
    monkeypatch.setattr(
        sys, "argv", ["migrate_pickle.py", "--storage-dir", str(storage), *arguments]
    )
    return migrate_pickle.main()


def test_converts_documents_graphs_and_dialogues(storage, monkeypatch):
    document = _document()
    (storage / "documents" / "doc.v1.pkl").write_bytes(pickle.dumps(document))
    (storage / "documents" / "other.v1_graph.pkl").write_bytes(pickle.dumps(document["graph_data"]))
    message = Message(
        "user",
        "I have an allergy",
        0,
        embedding=np.ones(3, dtype="float32"),
        importance=ImportanceLevel.CRITICAL,
        intended_fidelity=FidelityLevel.FULL,
    )
    history = {
        "session_id": "session.1",
        "messages": [message],
        "turn_counter": 1,
        "metadata": {"topic": "travel"},
    }
    (storage / "afm_history" / "session.1.pkl").write_bytes(pickle.dumps(history))

    assert _run(monkeypatch, storage) == 0

    manager = PersistenceManager(storage)
    loaded = manager.load_document("doc.v1")
    assert loaded["chunks"]["doc.v1_n1"].text == "text 1"
    np.testing.assert_array_equal(loaded["chunks"]["doc.v1_n1"].embedding, [1, 2, 3])
    assert loaded["graph_data"]["links"] == document["graph_data"]["links"]
    assert loaded["metadata"] == {"title": "Example"}
    assert manager.list_documents() == ["doc.v1"]

    graph = manager._load_graph_data_safe("other.v1")
    assert graph["links"] == document["graph_data"]["links"]

    session = manager.load_afm_history("session.1")
    assert session["messages"][0].importance is ImportanceLevel.CRITICAL
    assert session["messages"][0].content == "I have an allergy"
    np.testing.assert_allclose(session["messages"][0].embedding, [1, 1, 1])
    assert session["turn_counter"] == 1

    assert not list(storage.rglob("*.pkl"))
    assert len(list(storage.rglob("*.pkl.bak"))) == 3


def test_keeps_a_newer_document(storage, monkeypatch):
    path = storage / "documents" / "doc.v1.pkl"
    path.write_bytes(pickle.dumps(_document()))
    newer = _document()
    newer["chunks"]["doc.v1_n0"].text = "newer text"
    manager = PersistenceManager(storage)
    assert manager.save_document("doc.v1", newer["chunks"], newer["graph_data"], {})

    assert _run(monkeypatch, storage) == 0

    assert manager.load_document("doc.v1")["chunks"]["doc.v1_n0"].text == "newer text"
    assert path.exists()


class _Payload:
    def __reduce__(self):
        return os.system, ("true",)


def test_rejects_other_classes_and_keeps_the_file(storage, monkeypatch, capsys):
    path = storage / "documents" / "doc.pkl"
    path.write_bytes(pickle.dumps({"chunks": _Payload()}))

    assert _run(monkeypatch, storage, "--no-backup") == 1

    assert "is not allowed in a storage file" in capsys.readouterr().out
    assert path.exists()


def test_dry_run_changes_nothing(storage, monkeypatch):
    path = storage / "documents" / "doc.v1.pkl"
    path.write_bytes(pickle.dumps(_document()))

    assert _run(monkeypatch, storage, "--dry-run") == 0

    assert [p for p in storage.rglob("*") if p.is_file()] == [path]
