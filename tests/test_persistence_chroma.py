"""Documents in ChromaDB keep the same data as in JSON files, and both storages work side by side."""

import logging
import os
import sqlite3
from unittest.mock import patch

import networkx as nx
import numpy as np
import pytest

from src.persistence import CHROMADB_AVAILABLE, PersistenceManager
from src.semantic_compressor import SemanticNode

pytestmark = pytest.mark.skipif(not CHROMADB_AVAILABLE, reason="ChromaDB is not installed")


def _document(file_id, count=3, text="passage"):
    nodes = {}
    graph = nx.Graph(source_bytes=10)
    for i in range(count):
        node_id = f"{file_id}_n{i}"
        metadata = {
            "position": i,
            "tokens": 2,
            "entities": ["a"],
            "heading_level": 2,
            "heading_text": f"Part {i}",
        }
        nodes[node_id] = SemanticNode(
            node_id, f"{text} {i}", np.array([i, 1.5], dtype=np.float32), 0.5, metadata
        )
        graph.add_node(node_id, **metadata)
    return nodes, nx.node_link_data(graph)


def _json_manager(directory):
    with patch("src.persistence.CHROMADB_AVAILABLE", False):
        return PersistenceManager(directory)


def test_a_document_has_the_same_content_in_both_storages(tmp_path):
    metadata = {"author": "x", "tags": ["a", "b"], "nested": {"k": None}}
    nodes, graph = _document("guide.md")
    loaded = []
    for name, create in (("chroma", PersistenceManager), ("json", _json_manager)):
        assert create(tmp_path / name).save_document("guide.md", nodes, graph, metadata)
        loaded.append(create(tmp_path / name).load_document("guide.md"))

    for document in loaded:
        assert document["metadata"] == metadata
        assert list(document["chunks"]) == list(nodes)
        restored = nx.node_link_graph(document["graph_data"])
        assert dict(restored.nodes(data=True)) == dict(nx.node_link_graph(graph).nodes(data=True))
        for node_id, node in document["chunks"].items():
            assert (node.text, node.metadata) == (nodes[node_id].text, nodes[node_id].metadata)
            np.testing.assert_array_equal(node.embedding, nodes[node_id].embedding)


def test_a_document_can_have_more_nodes_than_one_batch_of_chromadb(tmp_path):
    nodes, graph = _document("large", count=6000)
    manager = PersistenceManager(tmp_path)
    assert manager.save_document("large", nodes, graph, {})
    loaded = manager.load_document("large")["chunks"]
    assert [node.text for node in loaded.values()] == [node.text for node in nodes.values()]


def test_json_documents_stay_available_after_chromadb_is_installed(tmp_path):
    before = _json_manager(tmp_path)
    for file_id in ("kept", "changed", "deleted"):
        assert before.save_document(file_id, *_document(file_id, text="json"), {"n": 1})

    manager = PersistenceManager(tmp_path)
    assert manager.use_chromadb
    assert manager.list_documents() == ["changed", "deleted", "kept"]
    assert manager.load_document("kept")["chunks"]["kept_n0"].text == "json 0"
    assert manager.has_persisted_document("kept")

    assert manager.save_document("changed", *_document("changed", text="chroma"), {"n": 2})
    assert manager.delete_document("deleted")
    assert not manager.delete_document("deleted")
    assert not manager.has_persisted_document("deleted")

    manager = PersistenceManager(tmp_path)
    assert manager.list_documents() == ["changed", "kept"]
    assert manager.load_document("changed")["chunks"]["changed_n0"].text == "chroma 0"
    assert manager.load_document("deleted") is None
    assert not (manager.documents_dir / "changed.json").exists()


def test_the_newer_version_is_used_after_chromadb_was_not_installed_for_a_time(tmp_path, caplog):
    manager = PersistenceManager(tmp_path)
    for file_id in ("a", "b"):
        assert manager.save_document(file_id, *_document(file_id, text="chroma"), {})

    with caplog.at_level(logging.WARNING):
        without = _json_manager(tmp_path)
    assert "2 documents are stored in ChromaDB and are not available" in caplog.text
    assert without.load_document("a") is None
    assert without.save_document("a", *_document("a", text="json"), {})
    manifest = manager._chroma_manifest("a").stat().st_mtime_ns
    os.utime(without.documents_dir / "a.json", ns=(manifest + 1, manifest + 1))

    manager = PersistenceManager(tmp_path)
    assert manager.list_documents() == ["a", "b"]
    assert manager.load_document("a")["chunks"]["a_n0"].text == "json 0"
    assert manager.delete_document("a")
    assert manager.load_document("a") is None
    assert not manager.has_persisted_document("a")


def test_documents_of_earlier_versions_can_be_loaded(tmp_path):
    manager = PersistenceManager(tmp_path)
    collection = manager.chroma_client.create_collection(
        name=manager._revision_name("old", "1"), metadata={"author": "x", "file_id": "old"}
    )
    collection.add(
        ids=["old_n0"],
        embeddings=[[1.0, 2.0]],
        documents=["text"],
        metadatas=[{"importance": 0.5, "position": 0, "tokens": 1, "entities": '["e"]'}],
    )
    manager._atomic_write_json(manager._chroma_manifest("old"), {"file_id": "old", "revision": "1"})
    assert manager._save_graph_data_safe(manager._revision_name("old", "1"), {"nodes": []})

    document = manager.load_document("old")
    assert document["metadata"]["author"] == "x"
    assert document["chunks"]["old_n0"].metadata == {"position": 0, "tokens": 1, "entities": ["e"]}


def test_deleted_text_is_removed_from_the_database_file(tmp_path, caplog):
    manager = PersistenceManager(tmp_path)
    for text in ("violet harbour", "violet harbour protocol"):
        assert manager.save_document("plan", *_document("plan", 200, text), {})
    database = tmp_path / "chromadb" / "chroma.sqlite3"
    assert b"violet harbour" in database.read_bytes()
    assert manager.delete_document("plan")
    assert b"violet harbour" not in database.read_bytes()

    # Another process uses the database: the document is deleted, and the log names the rest.
    assert manager.save_document("plan", *_document("plan"), {})
    with patch("src.persistence_chroma.sqlite3.connect", side_effect=sqlite3.OperationalError):
        assert manager.delete_document("plan")
    assert manager.load_document("plan") is None
    assert "Deleted text can still be in the ChromaDB file" in caplog.text


def _index_folders(directory):
    return {path.name for path in (directory / "chromadb").iterdir() if path.is_dir()}


def test_replaced_and_deleted_documents_leave_no_index_folder(tmp_path):
    """The index of ChromaDB contains embeddings. ChromaDB keeps it if a collection is deleted."""
    manager = PersistenceManager(tmp_path)
    for version in range(3):
        assert manager.save_document("kept", *_document("kept", text=f"version {version}"), {})
        assert manager.save_document("other", *_document("other"), {})
    assert len(_index_folders(tmp_path)) == 2

    assert manager.delete_document("other")
    assert len(_index_folders(tmp_path)) == 1
    assert manager.load_document("kept")["chunks"]["kept_n0"].text.startswith("version 2")

    assert manager.delete_document("kept")
    assert _index_folders(tmp_path) == set()

    assert manager.save_document("kept", *_document("kept"), {})
    assert manager.clear_all()
    assert _index_folders(tmp_path) == set()
    assert manager.list_documents() == []
    assert b"passage" not in (tmp_path / "chromadb" / "chroma.sqlite3").read_bytes()
    assert manager.save_document("kept", *_document("kept"), {})
    assert len(manager.load_document("kept")["chunks"]) == 3


def test_index_folders_of_earlier_versions_are_removed(tmp_path):
    left_over = tmp_path / "chromadb" / "0b8f5c1e-7a57-4d8e-9d53-3a1f0f7f6c11"
    manager = PersistenceManager(tmp_path)
    assert manager.save_document("first", *_document("first"), {})
    left_over.mkdir()
    (left_over / "data_level0.bin").write_bytes(b"embeddings")
    unrelated = tmp_path / "chromadb" / "backup"
    unrelated.mkdir()
    document = PersistenceManager(tmp_path).load_document("first")
    assert not left_over.exists()
    assert unrelated.exists()
    assert document["chunks"]["first_n0"].embedding.tolist() == [0, 1.5]


def test_index_folders_are_kept_if_their_names_have_an_unknown_meaning(tmp_path):
    """Another version of ChromaDB could name the folders differently."""
    manager = PersistenceManager(tmp_path)
    assert manager.save_document("first", *_document("first"), {})
    (folder,) = _index_folders(tmp_path)
    renamed = "0b8f5c1e-7a57-4d8e-9d53-3a1f0f7f6c11"
    (tmp_path / "chromadb" / folder).rename(tmp_path / "chromadb" / renamed)
    manager._remove_unused_indexes()
    assert _index_folders(tmp_path) == {renamed}
