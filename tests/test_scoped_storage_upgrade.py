"""Scoped documents survive a restart for every identity format, and an upgrade from 0.11.0."""

import json

import numpy as np
import pytest

from src.identity_scope import compose_scoped_file_id, parse_scoped_file_id_strict
from src.persistence import PersistenceManager
from src.semantic_compressor_types import SemanticNode
from src.version_manager import VersionManager

IDENTITIES = [
    {"user_id": "alice@example.com"},
    {"user_id": "auth0|5f7c8ec7c33c6c004bbafe82"},
    {"user_id": "arn:aws:iam::123456789012:user/alice"},
    {"workspace_id": "Acme Inc", "user_id": "Zoë"},
    {"workspace_id": "acme", "session_id": "2026..01"},
]


def _chunks(canonical_id: str, text: str = "original text") -> dict:
    node_id = f"{canonical_id}_n0"
    return {
        node_id: SemanticNode(
            node_id=node_id,
            text=text,
            embedding=np.array([0.6, 0.8], dtype=np.float32),
            importance=0.5,
            metadata={"position": 0},
        )
    }


def _json_manager(path) -> PersistenceManager:
    manager = PersistenceManager(storage_dir=str(path))
    manager.use_chromadb = False
    return manager


def _write_0_11_0_document(manager: PersistenceManager, canonical_id: str) -> list:
    """Write the three files of version 0.11.0, which are named after the unhashed identifier."""
    node_id = f"{canonical_id}_n0"
    base = manager.documents_dir
    base.mkdir(parents=True, exist_ok=True)
    document = base / f"{canonical_id}.json"
    document.write_text(
        json.dumps(
            {
                "_format_version": 2,
                "file_id": canonical_id,
                "chunks": {
                    node_id: {
                        "node_id": node_id,
                        "text": "original text",
                        "importance": 0.5,
                        "metadata": {"position": 0},
                    }
                },
                "graph_data": {"nodes": [{"id": node_id}], "links": []},
                "metadata": {"owner": "legal"},
            }
        ),
        encoding="utf-8",
    )
    vectors = base / f"{canonical_id}_chunks.npz"
    np.savez(vectors, embeddings=np.array([[0.6, 0.8]]))
    ids = base / f"{canonical_id}_chunks.ids.json"
    ids.write_text(json.dumps([node_id]), encoding="utf-8")
    return [document, vectors, ids]


@pytest.mark.parametrize("scope", IDENTITIES)
@pytest.mark.parametrize("use_chromadb", [False, True])
def test_every_accepted_identity_is_saved_and_restored(tmp_path, scope, use_chromadb):
    manager = PersistenceManager(storage_dir=str(tmp_path))
    if use_chromadb and not manager.use_chromadb:
        pytest.skip("ChromaDB is not installed")
    manager.use_chromadb = use_chromadb
    canonical_id = compose_scoped_file_id("notes", **scope)

    assert manager.save_document(canonical_id, _chunks(canonical_id), {"nodes": []}, {}) is True
    assert manager.load_document("notes", **scope)["chunks"]
    assert manager.list_documents(**scope) == ["notes"]
    assert manager.delete_document("notes", **scope) is True
    assert manager.load_document("notes", **scope) is None


@pytest.mark.parametrize("value", ["", "a\x00b", "a\nb", "x" * 513])
def test_unusable_identities_are_still_rejected(tmp_path, value):
    with pytest.raises(ValueError):
        parse_scoped_file_id_strict(f"scope__u={value}__f=doc")
    manager = _json_manager(tmp_path)
    assert manager.save_document("doc", {}, {}, {}, user_id=value) is False


@pytest.mark.parametrize("scope", [{"workspace_id": "acme"}, {"user_id": "alice@example.com"}])
def test_0_11_0_document_is_listed_loaded_and_deleted(tmp_path, scope):
    manager = _json_manager(tmp_path)
    canonical_id = compose_scoped_file_id("team/notes", **scope)
    files = _write_0_11_0_document(manager, canonical_id)

    assert manager.list_documents(**scope) == ["team/notes"]
    loaded = manager.load_document("team/notes", **scope)
    node = loaded["chunks"][f"{canonical_id}_n0"]
    assert node.text == "original text"
    assert node.embedding.tolist() == pytest.approx([0.6, 0.8])
    assert manager.has_persisted_document(canonical_id) is True

    assert manager.delete_document("team/notes", **scope) is True
    assert not any(path.exists() for path in files)
    assert manager.list_documents(**scope) == []


def test_saving_replaces_the_0_11_0_files(tmp_path):
    manager = _json_manager(tmp_path)
    canonical_id = compose_scoped_file_id("notes", workspace_id="acme")
    files = _write_0_11_0_document(manager, canonical_id)

    assert manager.save_document(canonical_id, _chunks(canonical_id, "new text"), {}, {}) is True

    assert not any(path.exists() for path in files)
    loaded = manager.load_document("notes", workspace_id="acme")
    assert [node.text for node in loaded["chunks"].values()] == ["new text"]
    assert manager.list_documents(workspace_id="acme") == ["notes"]


def test_a_failed_save_keeps_the_0_11_0_files(tmp_path, monkeypatch):
    manager = _json_manager(tmp_path)
    canonical_id = compose_scoped_file_id("notes", workspace_id="acme")
    files = _write_0_11_0_document(manager, canonical_id)

    def fail(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(manager, "_atomic_write_json", fail)
    assert manager.save_document(canonical_id, _chunks(canonical_id, "new"), {}, {}) is False
    assert all(path.exists() for path in files)
    assert manager.load_document("notes", workspace_id="acme") is not None


def test_0_11_0_file_with_another_owner_is_not_served(tmp_path):
    manager = _json_manager(tmp_path)
    mine = compose_scoped_file_id("notes", workspace_id="mine")
    document = _write_0_11_0_document(manager, mine)[0]
    payload = json.loads(document.read_text(encoding="utf-8"))
    payload["file_id"] = compose_scoped_file_id("notes", workspace_id="theirs")
    document.write_text(json.dumps(payload), encoding="utf-8")

    assert manager.load_document("notes", workspace_id="mine") is None


def test_0_11_0_version_history_is_loaded_and_moved(tmp_path):
    canonical_id = compose_scoped_file_id("notes", workspace_id="acme")
    manager = VersionManager(storage_dir=str(tmp_path / "versions"))
    manager.add_version(canonical_id, "first", checksum="a1")
    current = manager._version_file_path(canonical_id)
    old = current.with_name(f"{canonical_id}.json")
    current.rename(old)

    upgraded = VersionManager(storage_dir=str(tmp_path / "versions"))
    assert [v.content for v in upgraded.versions[canonical_id]] == ["first"]
    upgraded.add_version(canonical_id, "second", checksum="b2")
    assert current.exists() and not old.exists()
    again = VersionManager(storage_dir=str(tmp_path / "versions"))
    assert {v.content for v in again.versions[canonical_id]} == {"first", "second"}
