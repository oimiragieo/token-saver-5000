"""Tests for the persistence of documents, AFM history and file synchronization metadata.

They also cover damaged files, a full disk, concurrent access, storage statistics and documents in
older formats.
"""

import json
import os
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest

from src.afm import Message
from src.persistence import PersistenceManager
from src.semantic_compressor import SemanticNode


@pytest.fixture
def temp_storage_dir():
    temp_dir = tempfile.mkdtemp(prefix="test_persistence_")
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def persistence_manager(temp_storage_dir):
    return PersistenceManager(storage_dir=temp_storage_dir)


@pytest.fixture
def sample_document_data():
    chunks = {
        "test_doc_n1": SemanticNode(
            node_id="test_doc_n1",
            text="This is a test document.",
            embedding=np.random.rand(384),
            importance=0.8,
            metadata={"position": 0, "tokens": 6, "entities": ["test"]},
        ),
        "test_doc_n2": SemanticNode(
            node_id="test_doc_n2",
            text="Second chunk of text.",
            embedding=np.random.rand(384),
            importance=0.6,
            metadata={"position": 1, "tokens": 5, "entities": []},
        ),
    }

    graph_data = {
        "nodes": ["test_doc_n1", "test_doc_n2"],
        "edges": [("test_doc_n1", "test_doc_n2", 0.7)],
    }

    metadata = {
        "file_id": "test_doc",
        "source": "test",
        "ingestion_time": "2024-01-01T00:00:00",
    }

    return {"chunks": chunks, "graph_data": graph_data, "metadata": metadata}


class TestDocumentPersistence:
    def test_failed_document_replacement_keeps_text_and_vectors_together(
        self, persistence_manager, sample_document_data, monkeypatch
    ):
        from src import atomic_io

        manager = persistence_manager
        manager.use_chromadb = False
        node = sample_document_data["chunks"]["test_doc_n1"]
        node.embedding = np.array([1.0, 2.0], dtype=np.float32)
        assert manager.save_document("doc", {node.node_id: node}, {}, {})
        previous = node.text
        node.text = "new text"
        node.embedding = np.ones(20_000, dtype=np.float32)
        replace = atomic_io.os.replace

        def full_disk(source, target):
            if os.path.getsize(source) > 4096:
                raise OSError("disk full")
            replace(source, target)

        monkeypatch.setattr(atomic_io.os, "replace", full_disk)
        assert not manager.save_document("doc", {node.node_id: node}, {}, {})
        restored = manager.load_document("doc")["chunks"][node.node_id]
        assert restored.text == previous
        np.testing.assert_array_equal(restored.embedding, [1.0, 2.0])
        assert restored.embedding.dtype == np.float32
        assert not list(manager.documents_dir.glob("*.tmp"))

    def test_json_documents_with_sidecar_names_are_independent(
        self, persistence_manager, sample_document_data
    ):
        manager = persistence_manager
        manager.use_chromadb = False
        names = {"a/doc_graph", "a/doc_chunks", "a/doc_chunks.ids", "a/doc_embeddings.ids"}
        for name in sorted(names):
            assert manager.save_document(name, **sample_document_data)
        assert manager.save_document("a/doc", **sample_document_data)
        assert set(manager.list_documents()) == names | {"a/doc"}
        assert manager.delete_document("a/doc")
        assert set(manager.list_documents()) == names
        for name in names:
            assert manager.load_document(name)["file_id"] == name

    def test_legacy_id_list_is_never_treated_as_a_document(
        self, persistence_manager, sample_document_data
    ):
        manager = persistence_manager
        manager.use_chromadb = False
        ids = manager.documents_dir / "doc_chunks.ids.json"
        ids.write_text('["doc_n0"]', encoding="utf-8")
        assert not manager.delete_document("doc_chunks.ids")
        assert not manager.save_document("doc_chunks.ids", **sample_document_data)
        assert json.loads(ids.read_text(encoding="utf-8")) == ["doc_n0"]

    def test_legacy_null_embedding_survives_load_and_upgrade(
        self, persistence_manager, sample_document_data
    ):
        manager = persistence_manager
        manager.use_chromadb = False
        assert manager.save_document("test_doc", **sample_document_data)
        path = manager.documents_dir / "test_doc.json"
        legacy = json.loads(path.read_text(encoding="utf-8"))
        legacy["_format_version"] = 2
        for chunk in legacy["chunks"].values():
            chunk.pop("embedding_npy", None)
            chunk["embedding"] = None
        path.write_text(json.dumps(legacy), encoding="utf-8")
        loaded = manager.load_document("test_doc")
        assert all(node.embedding is None for node in loaded["chunks"].values())
        assert manager.save_document(
            "test_doc", loaded["chunks"], loaded["graph_data"], loaded["metadata"]
        )
        reloaded = manager.load_document("test_doc")
        assert (
            reloaded["chunks"]["test_doc_n1"].text
            == sample_document_data["chunks"]["test_doc_n1"].text
        )
        assert reloaded["chunks"]["test_doc_n1"].embedding is None

    def test_resave_without_vectors_ignores_old_split_files(
        self, persistence_manager, sample_document_data
    ):
        manager = persistence_manager
        manager.use_chromadb = False
        node = sample_document_data["chunks"]["test_doc_n1"]
        node.embedding = None
        assert manager.save_document("doc", {node.node_id: node}, {}, {})
        manifest = manager.documents_dir / "doc.json"
        legacy = json.loads(manifest.read_text(encoding="utf-8"))
        legacy["_format_version"] = 2
        manifest.write_text(json.dumps(legacy), encoding="utf-8")
        np.savez(manager.documents_dir / "doc_chunks.npz", embeddings=np.array([[2.0, 3.0]]))
        (manager.documents_dir / "doc_chunks.ids.json").write_text(
            json.dumps([node.node_id]), encoding="utf-8"
        )
        previous = manager.load_document("doc")["chunks"][node.node_id]
        np.testing.assert_array_equal(previous.embedding, [2.0, 3.0])
        assert manager.save_document("doc", {node.node_id: node}, {}, {})
        assert manager.load_document("doc")["chunks"][node.node_id].embedding is None

    def test_save_document_json_fallback(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        success = persistence_manager.save_document(
            file_id="test_doc",
            chunks=sample_document_data["chunks"],
            graph_data=sample_document_data["graph_data"],
            metadata=sample_document_data["metadata"],
        )

        assert success is True

        doc_file = persistence_manager.documents_dir / "test_doc.json"
        assert doc_file.exists()

    def test_load_document_json_fallback(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        loaded_data = persistence_manager.load_document("test_doc")

        assert loaded_data is not None
        assert len(loaded_data["chunks"]) == 2
        assert "test_doc_n1" in loaded_data["chunks"]
        assert loaded_data["graph_data"]["nodes"] == ["test_doc_n1", "test_doc_n2"]

    def test_load_nonexistent_document(self, persistence_manager):
        loaded_data = persistence_manager.load_document("nonexistent")
        assert loaded_data is None

    def test_list_documents_json_fallback(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        for doc_id in ["doc1", "doc2", "doc3"]:
            persistence_manager.save_document(
                doc_id,
                sample_document_data["chunks"],
                sample_document_data["graph_data"],
                sample_document_data["metadata"],
            )

        doc_list = persistence_manager.list_documents()

        assert len(doc_list) == 3
        assert "doc1" in doc_list
        assert "doc2" in doc_list
        assert "doc3" in doc_list

    def test_list_documents_excludes_graph_files(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        # A file with this name belongs to another format and is not a document.
        graph_file = persistence_manager.documents_dir / "test_doc_graph.json"
        with open(graph_file, "w") as f:
            json.dump({"test": "data"}, f)

        doc_list = persistence_manager.list_documents()

        assert doc_list == ["test_doc"]

    def test_delete_document_json_fallback(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        success = persistence_manager.delete_document("test_doc")

        assert success is True

        doc_file = persistence_manager.documents_dir / "test_doc.json"
        assert not doc_file.exists()

    def test_delete_nonexistent_document(self, persistence_manager):
        persistence_manager.use_chromadb = False

        success = persistence_manager.delete_document("nonexistent")

        assert success is False

    def test_save_document_with_corrupt_data(self, persistence_manager):
        persistence_manager.use_chromadb = False

        chunks = {"test_n1": lambda x: x}  # a function is not a node

        success = persistence_manager.save_document(
            "test_doc",
            chunks,
            {},
            {},
        )

        assert success is False

    def test_load_document_with_corrupted_file(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        doc_file = persistence_manager.documents_dir / "test_doc.json"
        with open(doc_file, "w") as f:
            f.write("CORRUPTED DATA {{{invalid json")

        loaded_data = persistence_manager.load_document("test_doc")

        assert loaded_data is None

    def test_save_document_preserves_metadata(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        loaded_data = persistence_manager.load_document("test_doc")

        assert loaded_data["metadata"]["file_id"] == "test_doc"
        assert loaded_data["metadata"]["source"] == "test"
        assert loaded_data["metadata"]["ingestion_time"] == "2024-01-01T00:00:00"

    def test_save_document_preserves_embeddings(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        original_embedding = sample_document_data["chunks"]["test_doc_n1"].embedding.copy()

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        loaded_data = persistence_manager.load_document("test_doc")
        loaded_embedding = loaded_data["chunks"]["test_doc_n1"].embedding

        np.testing.assert_array_equal(loaded_embedding, original_embedding)

    def test_save_document_preserves_importance_scores(
        self, persistence_manager, sample_document_data
    ):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        loaded_data = persistence_manager.load_document("test_doc")

        assert loaded_data["chunks"]["test_doc_n1"].importance == 0.8
        assert loaded_data["chunks"]["test_doc_n2"].importance == 0.6

    def test_save_document_preserves_graph_structure(
        self, persistence_manager, sample_document_data
    ):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        loaded_data = persistence_manager.load_document("test_doc")

        assert loaded_data["graph_data"]["nodes"] == ["test_doc_n1", "test_doc_n2"]
        # JSON has no tuples, so each edge is loaded as a list.
        assert loaded_data["graph_data"]["edges"] == [["test_doc_n1", "test_doc_n2", 0.7]]

    def test_overwrite_existing_document(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        modified_chunks = {
            "test_doc_n1": SemanticNode(
                node_id="test_doc_n1",
                text="Modified text",
                embedding=np.random.rand(384),
                importance=0.9,
                metadata={"position": 0, "tokens": 2, "entities": []},
            )
        }

        persistence_manager.save_document(
            "test_doc",
            modified_chunks,
            {"nodes": ["test_doc_n1"], "edges": []},
            sample_document_data["metadata"],
        )

        loaded_data = persistence_manager.load_document("test_doc")

        assert len(loaded_data["chunks"]) == 1
        assert loaded_data["chunks"]["test_doc_n1"].text == "Modified text"


class TestAFMHistoryPersistence:
    def test_save_afm_history(self, persistence_manager):
        from src.afm import Message

        messages = [
            Message(role="user", content="Hello", turn_index=0),
            Message(role="assistant", content="Hi there!", turn_index=1),
        ]

        success = persistence_manager.save_afm_history(
            session_id="session1",
            messages=messages,
            turn_counter=2,
            metadata={"user_id": "test_user"},
        )

        assert success is True

        history_file = persistence_manager.afm_dir / "session1.json"
        assert history_file.exists()

    def test_load_afm_history(self, persistence_manager):
        from src.afm import Message

        messages = [
            Message(role="user", content="Hello", turn_index=0),
            Message(role="assistant", content="Hi there!", turn_index=1),
        ]

        persistence_manager.save_afm_history(
            session_id="session1",
            messages=messages,
            turn_counter=2,
        )

        loaded_data = persistence_manager.load_afm_history("session1")

        assert loaded_data is not None
        assert len(loaded_data["messages"]) == 2
        assert loaded_data["turn_counter"] == 2
        assert loaded_data["messages"][0].content == "Hello"

    def test_load_nonexistent_afm_history(self, persistence_manager):
        loaded_data = persistence_manager.load_afm_history("nonexistent")
        assert loaded_data is None

    def test_list_afm_sessions(self, persistence_manager):
        from src.afm import Message

        messages = [Message(role="user", content="Test", turn_index=0)]

        for session_id in ["session1", "session2", "session3"]:
            persistence_manager.save_afm_history(session_id, messages, 1)

        session_list = persistence_manager.list_afm_sessions()

        assert len(session_list) == 3
        assert "session1" in session_list
        assert "session2" in session_list
        assert "session3" in session_list

    def test_delete_afm_history(self, persistence_manager):
        from src.afm import Message

        messages = [Message(role="user", content="Test", turn_index=0)]

        persistence_manager.save_afm_history("session1", messages, 1)

        success = persistence_manager.delete_afm_history("session1")

        assert success is True

        history_file = persistence_manager.afm_dir / "session1.json"
        assert not history_file.exists()

    def test_delete_nonexistent_afm_history(self, persistence_manager):
        success = persistence_manager.delete_afm_history("nonexistent")
        assert success is False

    def test_save_afm_history_preserves_metadata(self, persistence_manager):
        from src.afm import Message

        messages = [Message(role="user", content="Test", turn_index=0)]
        metadata = {"user_id": "user123", "session_type": "test"}

        persistence_manager.save_afm_history(
            session_id="session1",
            messages=messages,
            turn_counter=1,
            metadata=metadata,
        )

        loaded_data = persistence_manager.load_afm_history("session1")

        assert loaded_data["metadata"]["user_id"] == "user123"
        assert loaded_data["metadata"]["session_type"] == "test"

    def test_save_afm_history_with_empty_messages(self, persistence_manager):
        success = persistence_manager.save_afm_history(
            session_id="empty_session",
            messages=[],
            turn_counter=0,
        )

        assert success is True

        loaded_data = persistence_manager.load_afm_history("empty_session")
        assert len(loaded_data["messages"]) == 0


class TestFileSyncMetadataPersistence:
    def test_save_file_sync_metadata(self, persistence_manager):
        metadata_dict = {
            "doc1": {
                "file_path": "/path/to/doc1.txt",
                "mtime": 1234567890,
                "checksum": "abc123",
            },
            "doc2": {
                "file_path": "/path/to/doc2.txt",
                "mtime": 1234567891,
                "checksum": "def456",
            },
        }

        success = persistence_manager.save_file_sync_metadata(metadata_dict)

        assert success is True

        sync_file = persistence_manager.storage_dir / "file_sync_metadata.json"
        assert sync_file.exists()

    def test_load_file_sync_metadata(self, persistence_manager):
        metadata_dict = {
            "doc1": {
                "file_path": "/path/to/doc1.txt",
                "mtime": 1234567890,
                "checksum": "abc123",
            }
        }

        persistence_manager.save_file_sync_metadata(metadata_dict)

        loaded_metadata = persistence_manager.load_file_sync_metadata()

        assert loaded_metadata is not None
        assert "doc1" in loaded_metadata
        assert loaded_metadata["doc1"]["checksum"] == "abc123"

    def test_load_nonexistent_file_sync_metadata(self, persistence_manager):
        loaded_metadata = persistence_manager.load_file_sync_metadata()
        assert loaded_metadata is None

    def test_save_file_sync_metadata_overwrites_existing(self, persistence_manager):
        original_metadata = {"doc1": {"mtime": 123}}
        persistence_manager.save_file_sync_metadata(original_metadata)

        updated_metadata = {"doc1": {"mtime": 456}, "doc2": {"mtime": 789}}
        persistence_manager.save_file_sync_metadata(updated_metadata)

        loaded_metadata = persistence_manager.load_file_sync_metadata()

        assert loaded_metadata["doc1"]["mtime"] == 456
        assert "doc2" in loaded_metadata

    def test_save_file_sync_metadata_with_empty_dict(self, persistence_manager):
        success = persistence_manager.save_file_sync_metadata({})

        assert success is True

        loaded_metadata = persistence_manager.load_file_sync_metadata()
        assert loaded_metadata == {}

    def test_load_corrupted_file_sync_metadata(self, persistence_manager):
        sync_file = persistence_manager.storage_dir / "file_sync_metadata.json"
        with open(sync_file, "w") as f:
            f.write("INVALID JSON{{{")

        loaded_metadata = persistence_manager.load_file_sync_metadata()

        assert loaded_metadata is None


class TestErrorHandlingAndRecovery:
    def test_chromadb_initialization_failure_fallback(self, temp_storage_dir):
        import src.persistence

        if not src.persistence.CHROMADB_AVAILABLE:
            pytest.skip("ChromaDB not available")

        with patch("chromadb.PersistentClient") as mock_client:
            mock_client.side_effect = Exception("ChromaDB init failed")

            manager = PersistenceManager(storage_dir=temp_storage_dir)

            assert manager.use_chromadb is False
            assert manager.chroma_client is None

    def test_save_document_with_permission_error(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        # The data is written to a temporary file first, which mkstemp creates.
        with patch("tempfile.mkstemp", side_effect=PermissionError("Permission denied")):
            success = persistence_manager.save_document(
                "test_doc",
                sample_document_data["chunks"],
                sample_document_data["graph_data"],
                sample_document_data["metadata"],
            )

            assert success is False

    def test_list_documents_with_unreadable_directory(self, persistence_manager):
        persistence_manager.use_chromadb = False

        os.chmod(persistence_manager.documents_dir, 0o000)

        try:
            doc_list = persistence_manager.list_documents()

            assert doc_list == []
        finally:
            os.chmod(persistence_manager.documents_dir, 0o755)

    def test_delete_document_with_permission_error(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        doc_file = persistence_manager.documents_dir / "test_doc.json"
        if not doc_file.exists():
            pytest.skip("save_document did not create file on this platform")
        os.chmod(doc_file, 0o444)

        try:
            success = persistence_manager.delete_document("test_doc")

            if doc_file.exists():
                # The system refused the deletion, as Windows does for read-only files.
                assert success is False
            # Otherwise the system allows the deletion, as POSIX systems do for read-only files.
        finally:
            if doc_file.exists():
                os.chmod(doc_file, 0o644)

    def test_save_afm_history_with_permission_error(self, persistence_manager):
        from src.afm import Message

        messages = [Message(role="user", content="Test", turn_index=0)]

        denied = PermissionError("Permission denied")
        with patch("src.atomic_io.tempfile.mkstemp", side_effect=denied):
            success = persistence_manager.save_afm_history("session1", messages, 1)

            assert success is False

    def test_save_file_sync_metadata_with_permission_error(self, persistence_manager):
        metadata = {"doc1": {"mtime": 123}}

        denied = PermissionError("Permission denied")
        with patch("src.atomic_io.tempfile.mkstemp", side_effect=denied):
            success = persistence_manager.save_file_sync_metadata(metadata)

            assert success is False

    def test_load_document_exception_handling(self, persistence_manager):
        with patch.object(
            persistence_manager,
            "_load_document_json",
            side_effect=Exception("Unexpected error"),
        ):
            persistence_manager.use_chromadb = False

            loaded_data = persistence_manager.load_document("test_doc")

            assert loaded_data is None

    def test_save_document_exception_handling(self, persistence_manager, sample_document_data):
        with patch.object(
            persistence_manager,
            "_save_document_json",
            side_effect=Exception("Unexpected error"),
        ):
            persistence_manager.use_chromadb = False

            success = persistence_manager.save_document(
                "test_doc",
                sample_document_data["chunks"],
                sample_document_data["graph_data"],
                sample_document_data["metadata"],
            )

            assert success is False

    def test_list_afm_sessions_with_permission_error(self, persistence_manager):
        os.chmod(persistence_manager.afm_dir, 0o000)

        try:
            session_list = persistence_manager.list_afm_sessions()

            assert session_list == []
        finally:
            os.chmod(persistence_manager.afm_dir, 0o755)

    def test_delete_afm_history_exception_handling(self, persistence_manager):
        with patch("pathlib.Path.unlink", side_effect=Exception("Unexpected error")):
            from src.afm import Message

            messages = [Message(role="user", content="Test", turn_index=0)]
            persistence_manager.save_afm_history("session1", messages, 1)

            success = persistence_manager.delete_afm_history("session1")

            assert success is False

    def test_load_afm_history_corrupted_file(self, persistence_manager):
        history_file = persistence_manager.afm_dir / "corrupted.json"
        with open(history_file, "w") as f:
            f.write("CORRUPTED DATA {{{invalid json")

        loaded_data = persistence_manager.load_afm_history("corrupted")

        assert loaded_data is None


class TestConcurrentAccess:
    def test_replace_retries_only_transient_windows_sharing_errors(self, tmp_path):
        from src.atomic_io import write_json

        target = tmp_path / "state.json"
        target.write_text("{}", encoding="utf-8")
        blocked = PermissionError("file held by a reader")
        blocked.winerror = 32
        replace = os.replace
        attempts = 0

        def busy_once(source, dest):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise blocked
            replace(source, dest)

        with patch("src.atomic_io.os.replace", side_effect=busy_once):
            write_json(target, {"revision": 1})
        assert attempts == 2
        with patch("src.atomic_io.os.replace", side_effect=blocked) as busy:
            with pytest.raises(PermissionError):
                write_json(target, {"revision": 2})
            assert 1 < busy.call_count <= 10
        with patch("src.atomic_io.os.replace", side_effect=OSError("disk full")) as failed:
            with pytest.raises(OSError, match="disk full"):
                write_json(target, {"revision": 3})
            failed.assert_called_once()
        assert json.loads(target.read_text(encoding="utf-8")) == {"revision": 1}
        assert not list(tmp_path.glob("*.tmp"))

    def test_concurrent_document_saves(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        results = []

        def save_document(doc_id):
            success = persistence_manager.save_document(
                doc_id,
                sample_document_data["chunks"],
                sample_document_data["graph_data"],
                sample_document_data["metadata"],
            )
            results.append(success)

        threads = []
        for i in range(5):
            t = threading.Thread(target=save_document, args=(f"doc{i}",))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert all(results)
        assert len(persistence_manager.list_documents()) == 5

    def test_concurrent_document_loads(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "test_doc",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        results = []

        def load_document():
            data = persistence_manager.load_document("test_doc")
            results.append(data is not None)

        threads = []
        for _ in range(10):
            t = threading.Thread(target=load_document)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert all(results)

    def test_concurrent_afm_history_saves(self, persistence_manager):
        from src.afm import Message

        messages = [Message(role="user", content="Test", turn_index=0)]

        results = []

        def save_session(session_id):
            success = persistence_manager.save_afm_history(session_id, messages, 1)
            results.append(success)

        threads = []
        for i in range(5):
            t = threading.Thread(target=save_session, args=(f"session{i}",))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert all(results)
        assert len(persistence_manager.list_afm_sessions()) == 5

    def test_concurrent_list_operations(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        for i in range(5):
            persistence_manager.save_document(
                f"doc{i}",
                sample_document_data["chunks"],
                sample_document_data["graph_data"],
                sample_document_data["metadata"],
            )

        results = []

        def list_documents():
            docs = persistence_manager.list_documents()
            results.append(len(docs))

        threads = []
        for _ in range(10):
            t = threading.Thread(target=list_documents)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert all(count == 5 for count in results)

    def test_concurrent_save_and_load(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        assert persistence_manager.save_document("test_doc", **sample_document_data)
        results = {"saves": [], "loads": []}

        def save_document():
            success = persistence_manager.save_document(
                "test_doc",
                sample_document_data["chunks"],
                sample_document_data["graph_data"],
                sample_document_data["metadata"],
            )
            results["saves"].append(success)

        def load_document():
            data = persistence_manager.load_document("test_doc")
            results["loads"].append(data is not None)

        threads = []
        for i in range(10):
            if i % 2 == 0:
                t = threading.Thread(target=save_document)
            else:
                t = threading.Thread(target=load_document)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert results["saves"] == [True] * 5
        assert results["loads"] == [True] * 5

    def test_concurrent_delete_operations(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        for i in range(5):
            persistence_manager.save_document(
                f"doc{i}",
                sample_document_data["chunks"],
                sample_document_data["graph_data"],
                sample_document_data["metadata"],
            )

        results = []

        def delete_document(doc_id):
            success = persistence_manager.delete_document(doc_id)
            results.append((doc_id, success))

        threads = []
        for i in range(5):
            t = threading.Thread(target=delete_document, args=(f"doc{i}",))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert all(success for _, success in results)
        assert len(persistence_manager.list_documents()) == 0

    def test_concurrent_file_sync_metadata_saves(self, persistence_manager):
        results = []

        def save_metadata(doc_id):
            metadata = {doc_id: {"mtime": 123, "checksum": "abc"}}
            success = persistence_manager.save_file_sync_metadata(metadata)
            results.append(success)

        threads = []
        for i in range(5):
            t = threading.Thread(target=save_metadata, args=(f"doc{i}",))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # The last write replaces the others.
        assert all(results)

    def test_concurrent_mixed_operations(self, persistence_manager, sample_document_data):
        """Reads, saves and deletions in several threads do not affect each other's documents."""
        persistence_manager.use_chromadb = False
        parts = [sample_document_data[key] for key in ("chunks", "graph_data", "metadata")]
        for i in range(3):
            assert persistence_manager.save_document(f"doc{i}", *parts)

        operations = [
            lambda: persistence_manager.save_document("new_doc", *parts),
            lambda: persistence_manager.load_document("doc0") is not None,
            lambda: {"doc0", "doc1"} <= set(persistence_manager.list_documents()),
            lambda: persistence_manager.delete_document("doc2"),
        ]
        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(lambda i: operations[i % 4](), range(12)))

        saves, loads, lists, deletes = (results[i::4] for i in range(4))
        assert all(saves) and all(loads) and all(lists)
        assert any(deletes)
        assert persistence_manager.load_document("doc2") is None


class TestStorageStatsAndUtilities:
    def test_get_storage_stats_empty(self, persistence_manager):
        stats = persistence_manager.get_storage_stats()

        assert stats["storage_dir"] == str(persistence_manager.storage_dir)
        assert stats["backend"] in ["ChromaDB", "JSON"]
        assert stats["documents_count"] == 0
        assert stats["afm_sessions_count"] == 0
        assert "disk_usage_mb" in stats

    def test_get_storage_stats_with_data(self, persistence_manager, sample_document_data):
        from src.afm import Message

        persistence_manager.use_chromadb = False

        for i in range(3):
            persistence_manager.save_document(
                f"doc{i}",
                sample_document_data["chunks"],
                sample_document_data["graph_data"],
                sample_document_data["metadata"],
            )

        messages = [Message(role="user", content="Test", turn_index=0)]
        for i in range(2):
            persistence_manager.save_afm_history(f"session{i}", messages, 1)

        stats = persistence_manager.get_storage_stats()

        assert stats["documents_count"] == 3
        assert stats["afm_sessions_count"] == 2
        assert stats["disk_usage_mb"] > 0

    def test_get_storage_stats_disk_usage_calculation(
        self, persistence_manager, sample_document_data
    ):
        persistence_manager.use_chromadb = False

        large_chunks = {}
        for i in range(100):
            large_chunks[f"node{i}"] = SemanticNode(
                node_id=f"node{i}",
                text="Large text content " * 100,
                embedding=np.random.rand(384),
                importance=0.5,
                metadata={"position": i, "tokens": 200, "entities": []},
            )

        persistence_manager.save_document(
            "large_doc",
            large_chunks,
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        stats = persistence_manager.get_storage_stats()

        assert stats["disk_usage_mb"] > 0.1  # at least 0.1 MB

    def test_clear_all_json_fallback(self, persistence_manager, sample_document_data):
        from src.afm import Message

        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "doc1",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        messages = [Message(role="user", content="Test", turn_index=0)]
        persistence_manager.save_afm_history("session1", messages, 1)

        nested = persistence_manager.afm_dir / "account" / "session2.json"
        nested.parent.mkdir()
        nested.write_text("{}")
        persistence_manager.save_file_sync_metadata({"doc1": {"file_path": "/private/a.md"}})
        success = persistence_manager.clear_all()

        assert success is True
        assert not nested.exists()
        assert not persistence_manager.load_file_sync_metadata()

        assert len(persistence_manager.list_documents()) == 0
        assert len(persistence_manager.list_afm_sessions()) == 0

    def test_clear_all_with_permission_error(self, persistence_manager, sample_document_data):
        persistence_manager.use_chromadb = False

        persistence_manager.save_document(
            "doc1",
            sample_document_data["chunks"],
            sample_document_data["graph_data"],
            sample_document_data["metadata"],
        )

        doc_file = persistence_manager.documents_dir / "doc1.json"
        if not doc_file.exists():
            pytest.skip("save_document did not create file on this platform")
        os.chmod(doc_file, 0o444)

        try:
            success = persistence_manager.clear_all()

            if doc_file.exists():
                # The system refused the deletion, as Windows does for read-only files.
                assert success is False
            # Otherwise the system allows the deletion, as POSIX systems do for read-only files.
        finally:
            if doc_file.exists():
                os.chmod(doc_file, 0o644)

    def test_backend_selection_json_fallback(self, temp_storage_dir):
        with patch("src.persistence.CHROMADB_AVAILABLE", False):
            manager = PersistenceManager(storage_dir=temp_storage_dir)

            stats = manager.get_storage_stats()

            assert stats["backend"] == "JSON"
            assert stats["chromadb_available"] is False


class TestAtomicWriteCreatesParentDirectories:
    """Atomic writes create missing parent directories.

    A file_id may contain slashes (``docs/guides/setup.md``), and then maps to a nested path
    that does not exist before the first write.
    """

    def test_atomic_write_json_creates_parent_dirs(self, temp_storage_dir):
        from pathlib import Path

        nested_path = (
            Path(temp_storage_dir)
            / "documents"
            / "docs"
            / "audits"
            / "2026-05-23-full-site-audit"
            / "38-benchmarks-submit.md.json"
        )
        assert (
            not nested_path.parent.exists()
        ), "the parent directories must not exist before the test"

        PersistenceManager._atomic_write_json(nested_path, {"verified": True, "depth": "nested"})

        assert nested_path.exists()
        assert nested_path.parent.exists()
        with nested_path.open(encoding="utf-8") as f:
            assert json.load(f) == {"verified": True, "depth": "nested"}

    def test_atomic_write_npz_creates_parent_dirs(self, temp_storage_dir):
        from pathlib import Path

        nested_path = (
            Path(temp_storage_dir)
            / "embeddings"
            / "docs"
            / "audits"
            / "2026-05-23-full-site-audit"
            / "38-benchmarks-submit.md.npz"
        )
        assert not nested_path.parent.exists()

        embeddings = np.random.rand(3, 8).astype(np.float32)
        PersistenceManager._atomic_write_npz(nested_path, embeddings=embeddings)

        # The arrays are written to an open file, so numpy adds no suffix to the name.
        assert nested_path.exists() or Path(str(nested_path) + ".npz").exists()
        assert nested_path.parent.exists()

    def test_atomic_write_json_idempotent_on_existing_parent(self, temp_storage_dir):
        """Existing parent directories are not an error."""
        from pathlib import Path

        nested_path = Path(temp_storage_dir) / "documents" / "a" / "b" / "c.json"
        nested_path.parent.mkdir(parents=True, exist_ok=True)
        assert nested_path.parent.exists()

        # The directory exists before the write.
        PersistenceManager._atomic_write_json(nested_path, {"second": "write"})
        assert nested_path.exists()

    def test_atomic_write_json_overwrites_existing_file(self, temp_storage_dir):
        """An existing file is replaced."""
        from pathlib import Path

        nested_path = Path(temp_storage_dir) / "documents" / "x" / "y.json"
        PersistenceManager._atomic_write_json(nested_path, {"v": 1})
        PersistenceManager._atomic_write_json(nested_path, {"v": 2})

        with nested_path.open(encoding="utf-8") as f:
            assert json.load(f) == {"v": 2}


def test_saving_a_session_without_vectors_removes_the_earlier_ones(tmp_path):
    """The vectors are found by position, so old ones would belong to the wrong messages."""
    manager = PersistenceManager(storage_dir=str(tmp_path))
    vector = np.array([1.0, 0.0])
    first = Message(role="user", content="first", turn_index=0, embedding=vector)
    assert manager.save_afm_history("s", [first], 1)
    assert np.array_equal(manager.load_afm_history("s")["messages"][0].embedding, vector)
    second = Message(role="user", content="second", turn_index=0)
    assert manager.save_afm_history("s", [second], 1)
    restored = manager.load_afm_history("s")["messages"][0]
    assert restored.content == "second"
    assert restored.embedding is None
