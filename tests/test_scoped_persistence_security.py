"""Security and functional tests for scoped document persistence and CWE-22 confinement."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from src.identity_scope import (
    compose_scoped_file_id,
    parse_scoped_file_id_strict,
    storage_key_for_canonical_id,
)
from src.persistence import CHROMADB_AVAILABLE, PersistenceManager
from src.safe_identifier import validate_safe_storage_id
from src.semantic_compressor import SemanticNode
from src.validation_hooks import validate_tool_input


def _make_chunks(doc_id: str, text: str) -> dict[str, SemanticNode]:
    return {
        f"{doc_id}_0": SemanticNode(
            node_id=f"{doc_id}_0",
            text=text,
            embedding=np.array([0.1, 0.2, 0.3], dtype=np.float32),
            importance=0.8,
            metadata={"position": 0, "tokens": 4, "entities": []},
        )
    }


def _create_dir_link(link_path: Path, target_dir: Path) -> None:
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target_dir), str(link_path))
    else:
        os.symlink(target_dir, link_path, target_is_directory=True)


@pytest.mark.parametrize("use_chromadb", [False, True])
def test_valid_scoped_roundtrip_precomposed_and_kwargs(tmp_path: Path, use_chromadb: bool):
    if use_chromadb and not CHROMADB_AVAILABLE:
        pytest.skip("ChromaDB not available")
    pm = PersistenceManager(storage_dir=str(tmp_path))
    if not use_chromadb:
        pm.use_chromadb = False
    assert pm.use_chromadb is use_chromadb

    long_ws = "ws-" + ("a" * 120)
    long_file = "docs/guides/" + ("nested-" * 20) + "report.md"
    scope = {
        "workspace_id": long_ws,
        "user_id": "alice_1",
        "agent_id": "agent-1",
        "session_id": "sess-9",
    }
    canonical = compose_scoped_file_id(long_file, **scope)
    assert len(canonical.encode("utf-8")) > 255
    storage_key = storage_key_for_canonical_id(canonical)
    assert storage_key.startswith("sc_") and len(storage_key) == 67

    # (a) Save via raw file_id + scope kwargs
    assert pm.save_document(
        long_file,
        _make_chunks(canonical, "alpha content"),
        {"nodes": [{"id": f"{canonical}_0"}], "edges": []},
        {"tenant": "alice"},
        **scope,
    )
    # (b) Also save an unscoped nested document to verify isolation + recursive listing
    assert pm.save_document(
        "docs/guides/public.md",
        _make_chunks("docs/guides/public.md", "public content"),
        {"nodes": [], "edges": []},
        {"tenant": "public"},
    )

    if not pm.use_chromadb:
        saved_json = pm.documents_dir / f"{storage_key}.json"
        assert saved_json.exists()
        assert json.loads(saved_json.read_text(encoding="utf-8"))["file_id"] == canonical

    # Load via both raw+kwargs and pre-composed canonical ID
    loaded_kwargs = pm.load_document(long_file, **scope)
    loaded_pre = pm.load_document(canonical)
    assert loaded_kwargs is not None and loaded_pre is not None
    assert loaded_kwargs["metadata"]["tenant"] == "alice"
    assert loaded_pre["metadata"]["tenant"] == "alice"

    # Without a scope, only documents without a scope are listed.
    assert pm.list_documents() == ["docs/guides/public.md"]
    with pytest.raises(TypeError):
        pm.list_documents(include_all_scoped=True)  # type: ignore[call-arg]
    assert set(pm._list_all_internal_document_ids()) == {canonical, "docs/guides/public.md"}
    assert pm.list_documents(workspace_id=long_ws, user_id="alice_1") == [long_file]

    # Delete via pre-composed canonical ID
    assert pm.delete_document(canonical) is True
    assert pm.load_document(canonical) is None
    assert pm.load_document("docs/guides/public.md") is not None


@pytest.mark.parametrize(
    "bad_scoped",
    [
        "scope__u=alice__f=%2e%2e%2fsecret",
        "scope__u=alice__f=%252e%252e",
        "scope__u=alice__f=docs%2freport",
        "scope__u=alice__f=a%5Cb",
        "scope__u=alice__f=a%00b",
        "scope__u=alice__f=a%ZZb",
        "scope__u=alice__u=bob__f=doc",
        "scope__u=alice",
        "scope__f=doc",
        "scope__u=alice__w=acme__f=doc",
        "scope__x=foo__f=doc",
        "scope__u=__f=doc",
        "scope__u=alice__f=",
        "scope__u=alice__f=doc\n",
        "scope__u=alice__f=C%3A%5Cevil",
        "scope__u=alice__f=%5C%5Cserver%5Cshare",
        "scope__u=alice__f=scope__u%3Dbob__f%3Ddoc",
    ],
)
def test_hostile_scoped_tokens_rejected(tmp_path: Path, bad_scoped: str):
    with pytest.raises(ValueError):
        parse_scoped_file_id_strict(bad_scoped)

    pm = PersistenceManager(storage_dir=str(tmp_path))
    pm.use_chromadb = False
    assert pm.save_document(bad_scoped, {}, {}, {}) is False
    assert pm.load_document(bad_scoped) is None
    assert pm.delete_document(bad_scoped) is False


def test_hostile_raw_ids_spoofing_and_double_scoping_rejected(tmp_path: Path):
    for bad_raw in (
        "",
        "doc\n",
        "doc\x00",
        r"C:\evil",
        r"\\server\share\doc",
        "scope__u=victim__f=doc",
        "scope__fake",
    ):
        assert validate_safe_storage_id(bad_raw, "file_id", allow_subdirs=True, allow_empty=False)

    pm = PersistenceManager(storage_dir=str(tmp_path))
    pm.use_chromadb = False

    # Seed victim doc and verify spoofed raw / double-scoped / sc_-key collision are blocked
    assert pm.save_document(
        "doc", _make_chunks("doc", "secret"), {}, {"owner": "victim"}, user_id="victim"
    )
    valid_scoped = compose_scoped_file_id("doc", user_id="victim")
    victim_key = storage_key_for_canonical_id(valid_scoped)

    victim_hex = victim_key.removeprefix("sc_")

    for bad_call in (
        ("scope__u=victim__f=doc", {"user_id": "attacker"}),
        (valid_scoped, {"user_id": "attacker"}),
        ("doc\n", {}),
        ("doc\x00", {}),
        (r"C:\evil", {}),
        (r"\\server\share", {}),
        (victim_key, {}),
        (f"SC_{victim_hex}", {}),
        (f"./{victim_key}", {}),
        (f"{victim_key}_chunks.ids", {}),
        ("sub/SC_foo", {}),
    ):
        fid, kwargs = bad_call
        assert pm.save_document(fid, {}, {}, {}, **kwargs) is False
        assert pm.load_document(fid, **kwargs) is None
        assert pm.delete_document(fid, **kwargs) is False

    assert pm.load_document(valid_scoped)["metadata"]["owner"] == "victim"


def test_chromadb_no_hyphen_underscore_collision_or_metadata_file_id_overwrite(tmp_path: Path):
    if not CHROMADB_AVAILABLE:
        pytest.skip("ChromaDB not available")
    pm = PersistenceManager(storage_dir=str(tmp_path))
    assert pm.use_chromadb is True

    assert pm.save_document("a-b", _make_chunks("a-b", "dash"), {}, {"kind": "dash"})
    assert pm.save_document("a_b", _make_chunks("a_b", "under"), {}, {"kind": "under"})
    assert pm.load_document("a-b")["metadata"]["kind"] == "dash"
    assert pm.load_document("a_b")["metadata"]["kind"] == "under"
    assert pm.delete_document("a-b") is True
    assert pm.load_document("a-b") is None
    assert pm.load_document("a_b")["metadata"]["kind"] == "under"

    canonical = compose_scoped_file_id("doc", user_id="alice")
    assert pm.save_document(canonical, _make_chunks(canonical, "ok"), {}, {"file_id": "forged_doc"})
    assert pm.list_documents(user_id="alice") == ["doc"]
    assert canonical in pm._list_all_internal_document_ids()
    assert "forged_doc" not in pm._list_all_internal_document_ids()


def test_json_listing_skips_malformed_and_tampered_sc_records(tmp_path: Path):
    pm = PersistenceManager(storage_dir=str(tmp_path))
    pm.use_chromadb = False

    assert pm.save_document("doc", _make_chunks("doc", "ok"), {}, {"ok": True}, user_id="victim")
    assert pm.save_document("valid_public", _make_chunks("valid_public", "pub"), {}, {"ok": True})
    (pm.documents_dir / "sc_corrupt.json").write_text("{bad json", encoding="utf-8")
    (pm.documents_dir / "sc_notdict.json").write_text('["not", "dict"]', encoding="utf-8")
    (pm.documents_dir / "sc_tampered.json").write_text(
        json.dumps({"file_id": compose_scoped_file_id("other", user_id="victim")}),
        encoding="utf-8",
    )
    (pm.documents_dir / "sc_rawid.json").write_text(
        json.dumps({"file_id": "raw_unscoped"}), encoding="utf-8"
    )
    (pm.documents_dir / "bad_ordinary.json").write_text("{bad json", encoding="utf-8")
    (pm.documents_dir / "list_ordinary.json").write_text('["not", "dict"]', encoding="utf-8")

    assert pm.list_documents() == ["valid_public"]
    assert pm.list_documents(user_id="victim") == ["doc"]


def test_chromadb_sidecar_preflight_confinement_and_legacy_fallback(tmp_path: Path):
    if not CHROMADB_AVAILABLE:
        pytest.skip("ChromaDB not available")
    storage_dir = tmp_path / "storage"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    sentinel = outside_dir / "sentinel.json"
    sentinel.write_text('{"secret": "untouched"}', encoding="utf-8")

    pm = PersistenceManager(storage_dir=str(storage_dir))
    assert pm.use_chromadb is True

    _create_dir_link(pm.documents_dir / "escape_dir", outside_dir)
    assert pm.save_document("escape_dir/doc", _make_chunks("escape_dir/doc", "x"), {}, {}) is False
    assert pm.chroma_client.list_collections() == []

    try:
        os.symlink(sentinel, pm.documents_dir / "sym_ids_embeddings.ids.json")
    except OSError as exc:
        pytest.skip(f"File symlink creation requires privileges: {exc}")

    assert pm.save_document("sym_ids", _make_chunks("sym_ids", "x"), {}, {}) is False
    assert pm.chroma_client.list_collections() == []
    assert pm.delete_document("sym_ids") is False
    assert sentinel.read_text(encoding="utf-8") == '{"secret": "untouched"}'

    # A collection without a scope, as written by earlier versions, and a mismatch
    legacy_coll = pm.chroma_client.create_collection(
        name="doc_legacy_doc", metadata={"file_id": "legacy_doc"}
    )
    legacy_coll.add(
        ids=["n1"],
        embeddings=[[0.1, 0.2, 0.3]],
        documents=["hi"],
        metadatas=[{"importance": 0.5, "position": 0, "tokens": 1, "entities": "[]"}],
    )
    ab_coll = pm.chroma_client.create_collection(name="doc_a_b", metadata={"file_id": "a_b"})
    ab_coll.add(
        ids=["n1"],
        embeddings=[[0.1, 0.2, 0.3]],
        documents=["hi"],
        metadatas=[{"importance": 0.5, "position": 0, "tokens": 1, "entities": "[]"}],
    )

    assert pm.load_document("legacy_doc")["metadata"]["file_id"] == "legacy_doc"
    assert pm.load_document("a-b") is None
    assert pm.delete_document("a-b") is False
    assert pm.load_document("a_b") is not None
    assert pm.delete_document("legacy_doc") is True
    assert pm.load_document("legacy_doc") is None


def test_external_validation_hooks_reject_reserved_scope_prefix(tmp_path: Path):
    for spoofed in ("scope__u=victim__f=doc", "scope__fake"):
        assert validate_tool_input("ingest_context", {"text": "hi", "file_id": spoofed})
        assert validate_tool_input("delete_document", {"file_id": spoofed})
        assert validate_tool_input(
            "batch_ingest_documents", {"documents": [{"file_id": spoofed, "text": "hi"}]}
        )

    pm = PersistenceManager(storage_dir=str(tmp_path))
    pm.use_chromadb = False
    canonical = compose_scoped_file_id("doc", user_id="victim")
    assert pm.save_document(canonical, _make_chunks(canonical, "ok"), {}, {"ok": True})


def test_symlink_or_junction_confinement_protects_external_sentinel(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    sentinel = outside_dir / "escape.json"
    sentinel.write_text('{"secret": "untouched"}', encoding="utf-8")

    pm = PersistenceManager(storage_dir=str(storage_dir))
    pm.use_chromadb = False
    _create_dir_link(pm.documents_dir / "escape_dir", outside_dir)

    assert pm.save_document("escape_dir/escape", {}, {}, {"tampered": True}) is False
    assert pm.load_document("escape_dir/escape") is None
    assert pm.delete_document("escape_dir/escape") is False
    assert pm.list_documents() == []
    assert sentinel.read_text(encoding="utf-8") == '{"secret": "untouched"}'


def test_symlinked_target_file_confinement_protects_external_sentinel(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    sentinel = outside_dir / "secret.json"
    sentinel.write_text('{"secret": "untouched"}', encoding="utf-8")

    pm = PersistenceManager(storage_dir=str(storage_dir))
    pm.use_chromadb = False
    link_file = pm.documents_dir / "link_doc.json"
    try:
        os.symlink(sentinel, link_file)
    except OSError as exc:
        pytest.skip(f"File symlink creation requires privileges: {exc}")

    assert pm.save_document("link_doc", {}, {}, {"tampered": True}) is False
    assert pm.load_document("link_doc") is None
    assert pm.delete_document("link_doc") is False
    assert pm.list_documents() == []
    assert sentinel.read_text(encoding="utf-8") == '{"secret": "untouched"}'


@pytest.mark.skipif(not CHROMADB_AVAILABLE, reason="ChromaDB not available")
@pytest.mark.parametrize("failure", ["collection", "graph", "publish"])
def test_chroma_interrupted_replacement_keeps_entire_previous_revision(
    tmp_path, monkeypatch, failure
):
    pm = PersistenceManager(tmp_path)
    assert pm.use_chromadb

    def save(text):
        return pm.save_document(
            "doc",
            _make_chunks("doc", text),
            {"nodes": [{"id": "doc_0", "text": text}]},
            {"revision": text},
        )

    def assert_current(text):
        loaded = pm.load_document("doc")
        assert loaded["chunks"]["doc_0"].text == text
        assert loaded["graph_data"]["nodes"][0]["text"] == text
        assert loaded["metadata"]["revision"] == text
        assert pm.list_documents() == ["doc"]

    def fail(*args, **kwargs):
        raise OSError("disk full")

    assert save("old")
    files = {p.name for p in pm.documents_dir.iterdir()}
    names = {c.name for c in pm.chroma_client.list_collections()}
    with monkeypatch.context() as patch:
        if failure == "collection":
            patch.setattr(pm.chroma_client, "create_collection", fail)
        elif failure == "graph":
            patch.setattr(pm, "_save_graph_data_safe", lambda *a: False)
        else:
            write = pm._atomic_write_json

            def interrupt_manifest(path, *args, **kwargs):
                if path.suffix == ".chroma":
                    fail()
                return write(path, *args, **kwargs)

            patch.setattr(pm, "_atomic_write_json", interrupt_manifest)
        assert not save("new")

    assert_current("old")
    assert {p.name for p in pm.documents_dir.iterdir()} == files
    assert {c.name for c in pm.chroma_client.list_collections()} == names
    assert save("new")
    pm = PersistenceManager(tmp_path)
    assert_current("new")
    assert len(pm.chroma_client.list_collections()) == 1
    assert pm.delete_document("doc")
    assert not pm.list_documents()
    assert not pm.chroma_client.list_collections()
    assert not list(pm.documents_dir.iterdir())


@pytest.mark.skipif(not CHROMADB_AVAILABLE, reason="ChromaDB not available")
@pytest.mark.parametrize("hashed", [False, True])
def test_chroma_old_collection_upgrade_and_delete(tmp_path, hashed):
    pm = PersistenceManager(tmp_path)
    name = pm._collection_name_for_key("draft") if hashed else "doc_draft"
    legacy = pm.chroma_client.create_collection(name=name, metadata={"file_id": "draft"})
    legacy.add(
        ids=["n1"],
        documents=["before"],
        embeddings=[[1.0, 2.0, 3.0]],
        metadatas=[{"importance": 0.5, "position": 0, "tokens": 1, "entities": "[]"}],
    )
    assert pm._save_graph_data_safe("draft", {"nodes": [{"id": "n1", "text": "before"}]})
    assert pm.load_document("draft")["chunks"]["n1"].text == "before"
    assert pm.save_document(
        "draft", _make_chunks("draft", "after"), {"nodes": [{"id": "draft_0", "text": "after"}]}, {}
    )
    reopened = PersistenceManager(tmp_path)
    assert reopened.load_document("draft")["chunks"]["draft_0"].text == "after"
    assert reopened.list_documents() == ["draft"]
    assert reopened.delete_document("draft")
    assert not reopened.chroma_client.list_collections()
    assert not list(reopened.documents_dir.iterdir())
    assert PersistenceManager(tmp_path).load_document("draft") is None


@pytest.mark.skipif(not CHROMADB_AVAILABLE, reason="ChromaDB not available")
def test_chroma_retirement_retry_preserves_json_names_and_prevents_resurrection(
    tmp_path, monkeypatch
):
    pm = PersistenceManager(tmp_path)
    pm.use_chromadb = False
    assert pm.save_document("draft_graph", _make_chunks("draft_graph", "separate"), {}, {})
    pm.use_chromadb = True
    name = pm._collection_name_for_key("draft")
    pm.chroma_client.create_collection(name=name, metadata={"file_id": "draft"})
    with monkeypatch.context() as patch:

        def unavailable(*args, **kwargs):
            raise OSError("temporary I/O error")

        patch.setattr(pm.chroma_client, "delete_collection", unavailable)
        assert pm.save_document("draft", _make_chunks("draft", "current"), {}, {})
    assert pm.list_documents() == ["draft"]
    assert pm.delete_document("draft")
    assert pm.load_document("draft") is None
    assert not pm.list_documents()
    pm.use_chromadb = False
    assert pm.load_document("draft_graph")["chunks"]["draft_graph_0"].text == "separate"
