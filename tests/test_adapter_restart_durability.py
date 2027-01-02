"""Documents and versions survive a restart, and the handlers report a failed save.

Further tests cover the separation of accounts in VersionManager.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import networkx as nx
import numpy as np
import pytest

from src.code_compression_adapter import CodeCompressionAdapter
from src.connector_registry import ConnectorRegistry
from src.file_sync_manager import FileSyncManager
from src.handlers.compression_handlers import (
    handle_batch_ingest,
    handle_delete_document,
    handle_diff_reingest,
    handle_get_stats,
    handle_ingest,
    handle_ingest_directory,
    handle_list_documents,
    handle_read_skeleton,
)
from src.handlers.connector_handlers import (
    handle_create_connector_feed,
    handle_sync_connector_feed,
)
from src.handlers.file_sync_handlers import handle_refresh_document
from src.identity_scope import compose_scoped_file_id, storage_key_for_canonical_id
from src.path_validator import PathValidator
from src.persistence import PersistenceManager
from src.resource_manager import ResourceManager
from src.semantic_compressor import SemanticNode
from src.semantic_modulator.app.persistence_orchestration_service import (
    PersistenceOrchestrationService,
)
from src.version_manager import VersionManager


def _make_adapter_context(storage_root: Path) -> dict:
    storage_root.mkdir(parents=True, exist_ok=True)
    persistence = PersistenceManager(str(storage_root / "persistence"))
    persistence.use_chromadb = False
    return {
        "compressor": CodeCompressionAdapter(),
        "resource_manager": ResourceManager(),
        "sync_manager": FileSyncManager(),
        "version_manager": VersionManager(storage_dir=str(storage_root / "versions")),
        "persistence": persistence,
        "retrieval_history": {},
        "path_validator": PathValidator(
            allowed_base_dirs=[str(storage_root), tempfile.gettempdir()]
        ),
    }


@pytest.mark.asyncio
async def test_two_tenant_adapter_restart_durability_and_delete_isolation(tmp_path: Path):
    storage_root = tmp_path / "durable_state"
    ctx1 = _make_adapter_context(storage_root)

    alpha_text = (
        "Alpha tenant private architecture notes for service A. "
        "Zero-trust token rotation schedule and isolated billing ledger."
    )
    beta_text = (
        "Beta tenant private retrieval handbook for service B. "
        "Semantic chunking thresholds and graph pagerank parameters."
    )

    res_a = json.loads(
        await handle_ingest(ctx1, {"text": alpha_text, "file_id": "notes.md", "user_id": "user_a"})
    )
    res_b = json.loads(
        await handle_ingest(ctx1, {"text": beta_text, "file_id": "notes.md", "user_id": "user_b"})
    )
    assert res_a["status"] == "success" and res_a["persisted"] is True
    assert res_b["status"] == "success" and res_b["persisted"] is True

    canon_a = compose_scoped_file_id("notes.md", user_id="user_a")
    canon_b = compose_scoped_file_id("notes.md", user_id="user_b")
    assert (
        ctx1["persistence"].documents_dir / f"{storage_key_for_canonical_id(canon_a)}.json"
    ).exists()
    assert (
        ctx1["persistence"].documents_dir / f"{storage_key_for_canonical_id(canon_b)}.json"
    ).exists()

    # First restart: new managers read the stored state.
    ctx2 = _make_adapter_context(storage_root)
    PersistenceOrchestrationService.load_persisted_documents(
        compressor=ctx2["compressor"],
        persistence=ctx2["persistence"],
        resource_manager=ctx2["resource_manager"],
        logger=Mock(),
    )

    assert canon_a in ctx2["compressor"]._text_compressor.graphs
    assert canon_b in ctx2["compressor"]._text_compressor.graphs
    assert isinstance(ctx2["compressor"].graphs[canon_a], nx.Graph)

    skel_a = json.loads(
        await handle_read_skeleton(ctx2, {"file_id": "notes.md", "user_id": "user_a"})
    )
    skel_b = json.loads(
        await handle_read_skeleton(ctx2, {"file_id": "notes.md", "user_id": "user_b"})
    )
    assert "alpha tenant private architecture" in skel_a["skeleton_text"].lower()
    assert "beta tenant private retrieval" not in skel_a["skeleton_text"].lower()
    assert "beta tenant private retrieval" in skel_b["skeleton_text"].lower()
    assert "alpha tenant private architecture" not in skel_b["skeleton_text"].lower()

    assert "[notes.md]" in await handle_list_documents(ctx2, {"user_id": "user_a"})
    assert "[notes.md]" in await handle_list_documents(ctx2, {"user_id": "user_b"})
    assert "notes.md" in await handle_get_stats(ctx2, {"file_id": "notes.md", "user_id": "user_a"})
    assert len(ctx2["version_manager"].get_version_history(canon_a)) == 1
    assert len(ctx2["version_manager"].get_version_history(canon_b)) == 1

    del_msg = await handle_delete_document(
        ctx2, {"file_id": "notes.md", "user_id": "user_a", "confirm": True}
    )
    assert "-Persistent storage (ChromaDB/JSON)" in del_msg

    # Second restart: the document of user_a stays deleted and that of user_b is intact.
    ctx3 = _make_adapter_context(storage_root)
    PersistenceOrchestrationService.load_persisted_documents(
        compressor=ctx3["compressor"],
        persistence=ctx3["persistence"],
        resource_manager=ctx3["resource_manager"],
        logger=Mock(),
    )
    with pytest.raises(ValueError):
        await handle_read_skeleton(ctx3, {"file_id": "notes.md", "user_id": "user_a"})
    skel_b_after = json.loads(
        await handle_read_skeleton(ctx3, {"file_id": "notes.md", "user_id": "user_b"})
    )
    assert "beta tenant private retrieval" in skel_b_after["skeleton_text"].lower()
    assert ctx3["version_manager"].get_version_history(canon_a) == []
    assert len(ctx3["version_manager"].get_version_history(canon_b)) == 1


def test_graph_links_roundtrip_and_version_manager_confinement(tmp_path: Path):
    pm = PersistenceManager(storage_dir=str(tmp_path / "pers"))
    pm.use_chromadb = False

    # Directions and edge attributes are kept with the key "links" and with the older "edges".
    for edges_mode in ("links", "edges"):
        doc_id = f"doc_{edges_mode}"
        dg = nx.DiGraph()
        dg.add_node(f"{doc_id}_n0")
        dg.add_node(f"{doc_id}_n1")
        dg.add_edge(f"{doc_id}_n0", f"{doc_id}_n1", weight=0.9, kind="causal")
        graph_data = nx.node_link_data(dg, edges=edges_mode)
        assert pm._save_graph_data_safe(doc_id, graph_data) is True
        loaded_graph = pm._load_graph_data_safe(doc_id)
        assert loaded_graph is not None and loaded_graph.get("directed") is True

        adapter = CodeCompressionAdapter()
        chunks = {
            f"{doc_id}_n0": SemanticNode(
                f"{doc_id}_n0", "one", np.array([0.1, 0.2]), 0.9, {"tokens": 1}
            ),
            f"{doc_id}_n1": SemanticNode(
                f"{doc_id}_n1", "two", np.array([0.2, 0.3]), 0.8, {"tokens": 1}
            ),
        }
        adapter.restore_persisted_document(doc_id, chunks, loaded_graph, {"title": "dg"})
        restored = adapter.graphs[doc_id]
        assert restored.is_directed() is True
        assert restored.edges[(f"{doc_id}_n0", f"{doc_id}_n1")]["kind"] == "causal"
        assert restored.edges[(f"{doc_id}_n0", f"{doc_id}_n1")]["weight"] == 0.9

    # A chunk key of another document or a chunk without node_id is rejected, and the stored chunks
    # do not change.
    tenant_a = compose_scoped_file_id("doc", user_id="tenant_a")
    tenant_b = compose_scoped_file_id("doc", user_id="tenant_b")
    b_node = SemanticNode(
        f"{tenant_b}_n0", "tenant b safe", np.array([0.5, 0.5]), 0.9, {"tokens": 2}
    )
    adapter = CodeCompressionAdapter()
    adapter.restore_persisted_document(
        tenant_b, {f"{tenant_b}_n0": b_node}, {"nodes": [{"id": f"{tenant_b}_n0"}], "edges": []}, {}
    )
    poisoned_node = SemanticNode(
        f"{tenant_b}_n0", "OVERWRITTEN", np.array([0.0, 0.0]), 0.1, {"tokens": 1}
    )
    with pytest.raises(ValueError, match="does not belong"):
        adapter.restore_persisted_document(tenant_a, {f"{tenant_b}_n0": poisoned_node}, {}, {})
    with pytest.raises(ValueError, match="node_id"):
        adapter.restore_persisted_document(
            "report",
            {"report_n0": SimpleNamespace(text="missing node_id")},
            {},
            {},
        )
    report_valid = SemanticNode("report_n0", "ok", np.array([0.1, 0.2]), 0.5, {"tokens": 1})
    report_ambig = SemanticNode(
        "report_private_0", "leak", np.array([0.1, 0.2]), 0.5, {"tokens": 1}
    )
    with pytest.raises(ValueError, match="does not belong"):
        adapter.restore_persisted_document(
            "report",
            {"report_n0": report_valid, "report_private_0": report_ambig},
            {"nodes": [{"id": "report_n0"}], "edges": []},
            {"k": "v"},
        )
    assert "report" not in adapter.graphs
    assert "report" not in adapter.file_metadata
    assert "report_n0" not in adapter.chunks
    assert adapter.chunks[f"{tenant_b}_n0"].text == "tenant b safe"

    # A document ID longer than 255 bytes gets a shorter file name.
    vm = VersionManager(storage_dir=str(tmp_path / "versions"))
    long_scoped = compose_scoped_file_id("docs/" + ("long-" * 55) + "file.md", user_id="u1")
    assert len(long_scoped.encode("utf-8")) > 255
    vm.add_version(long_scoped, "v1 content", "chk1")
    vkey = storage_key_for_canonical_id(long_scoped)
    assert (vm.storage_dir / f"{vkey}.json").exists()

    # Files of versions that are malformed, belong to another tenant or claim another scope.
    (vm.storage_dir / "mixed_bad.json").write_text(
        json.dumps(
            [
                {
                    "version_id": 1,
                    "doc_id": "mixed_bad",
                    "content": "ok",
                    "timestamp": 1.0,
                    "checksum": "c",
                    "file_path": None,
                    "metadata": {},
                    "compression_stats": {},
                },
                {
                    "version_id": 2,
                    "doc_id": long_scoped,
                    "content": "poison",
                    "timestamp": 2.0,
                    "checksum": "c2",
                    "file_path": None,
                    "metadata": {},
                    "compression_stats": {},
                },
            ]
        ),
        encoding="utf-8",
    )
    (vm.storage_dir / "legacy_spoof.json").write_text(
        json.dumps(
            [
                {
                    "version_id": 9,
                    "doc_id": compose_scoped_file_id("other", user_id="victim"),
                    "content": "spoof",
                    "timestamp": 1.0,
                    "checksum": "c",
                    "file_path": None,
                    "metadata": {},
                    "compression_stats": {},
                }
            ]
        ),
        encoding="utf-8",
    )

    (vm.storage_dir / "dup_ver.json").write_text(
        json.dumps(
            [
                {
                    "version_id": 1,
                    "doc_id": "dup_ver",
                    "content": "a",
                    "timestamp": 1.0,
                    "checksum": "c1",
                    "file_path": None,
                    "metadata": {},
                    "compression_stats": {},
                },
                {
                    "version_id": 1,
                    "doc_id": "dup_ver",
                    "content": "b",
                    "timestamp": 2.0,
                    "checksum": "c2",
                    "file_path": None,
                    "metadata": {},
                    "compression_stats": {},
                },
            ]
        ),
        encoding="utf-8",
    )
    (vm.storage_dir / "bad_types.json").write_text(
        json.dumps(
            [
                {
                    "version_id": 0,
                    "doc_id": "bad_types",
                    "content": 123,
                    "timestamp": 1.0,
                    "checksum": None,
                    "file_path": None,
                    "metadata": [],
                    "compression_stats": {},
                }
            ]
        ),
        encoding="utf-8",
    )

    vm_reloaded = VersionManager(storage_dir=str(tmp_path / "versions"))
    assert vm_reloaded.get_latest_content(long_scoped) == "v1 content"
    assert "mixed_bad" not in vm_reloaded.versions
    assert "dup_ver" not in vm_reloaded.versions
    assert "bad_types" not in vm_reloaded.versions
    assert compose_scoped_file_id("other", user_id="victim") not in vm_reloaded.versions

    # The file is deleted even though its versions were not loaded.
    vm_reloaded.delete_versions("dup_ver")
    assert not (vm.storage_dir / "dup_ver.json").exists()

    for bad_doc_id in (
        "../escape",
        "SC_deadbeef",
        r"C:\evil",
        "sub/sc_fake",
        "scope__u=alice__f=../evil",
        "scope__bad=1",
    ):
        with pytest.raises(ValueError):
            vm_reloaded.add_version(bad_doc_id, "x", "chk")

    # A symbolic link in a parent directory is rejected before a directory is created.
    outside_parent = tmp_path / "outside_parent"
    outside_parent.mkdir()
    link_parent = tmp_path / "link_parent"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(outside_parent), str(link_parent))
    else:
        os.symlink(outside_parent, link_parent, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink or reparse point"):
        VersionManager(storage_dir=str(link_parent / "versions"))
    assert not (outside_parent / "versions").exists()

    outside = tmp_path / "outside_ver.json"
    outside.write_text("[]", encoding="utf-8")
    try:
        os.symlink(outside, vm_reloaded.storage_dir / "sym_ver.json")
    except OSError:
        pass
    else:
        with pytest.raises(ValueError):
            vm_reloaded.add_version("sym_ver", "x", "chk")


@pytest.mark.asyncio
async def test_truthful_handler_persistence_reporting_on_failure(tmp_path: Path):
    storage_root = tmp_path / "truthful"
    ctx = _make_adapter_context(storage_root)
    ctx["persistence"].save_document = Mock(return_value=False)
    ctx["persistence"].delete_document = Mock(return_value=False)
    ctx["persistence"].save_file_sync_metadata = Mock(return_value=True)

    ing = json.loads(
        await handle_ingest(
            ctx, {"text": "Truthful persistence reporting test text.", "file_id": "d1"}
        )
    )
    assert ing["status"] == "success"
    assert ing["persisted"] is False
    assert "persistence_warning" in ing

    diff_res = json.loads(
        await handle_diff_reingest(
            ctx, {"text": "Truthful persistence reporting updated text.", "file_id": "d1"}
        )
    )
    assert diff_res["status"] == "success"
    assert diff_res["persisted"] is False
    assert "persistence_warning" in diff_res

    src_file = storage_root / "source.txt"
    src_file.write_text("Updated file sync source content for refresh.", encoding="utf-8")
    ctx["sync_manager"].register_file("d1", str(src_file), "old")
    refresh_msg = await handle_refresh_document(ctx, {"file_id": "d1"})
    assert "because saving it failed" in refresh_msg

    del_msg = await handle_delete_document(ctx, {"file_id": "d1", "confirm": True})
    assert "Deleted Successfully" in del_msg
    assert "-Persistent storage (ChromaDB/JSON)" not in del_msg
    assert "-Version history" in del_msg
    assert "-File sync metadata" in del_msg
    assert "Persistent storage deletion was not confirmed" in del_msg

    # An error while deleting the versions does not prevent saving the sync state.
    ctx_ver_fail = _make_adapter_context(tmp_path / "ver_fail")
    await handle_ingest(
        ctx_ver_fail, {"text": "Independent delete isolation check text.", "file_id": "d_ver"}
    )
    ctx_ver_fail["version_manager"].delete_versions_async = AsyncMock(
        side_effect=RuntimeError("ver err")
    )
    ctx_ver_fail["persistence"].save_file_sync_metadata = Mock(return_value=True)
    del_ver_msg = await handle_delete_document(ctx_ver_fail, {"file_id": "d_ver", "confirm": True})
    assert "-File sync metadata" in del_ver_msg
    assert "-Version history" not in del_ver_msg
    assert "Version history deletion was not confirmed" in del_ver_msg
    ctx_ver_fail["persistence"].save_file_sync_metadata.assert_called()

    # The document is saved and its sync metadata is not. Both results are reported.
    ctx_sync_fail = _make_adapter_context(tmp_path / "sync_fail")
    ctx_sync_fail["persistence"].save_file_sync_metadata = Mock(return_value=False)
    ing_sync_fail = json.loads(
        await handle_ingest(
            ctx_sync_fail,
            {"text": "Doc persistence succeeds even when sync metadata fails.", "file_id": "d_ok"},
        )
    )
    assert ing_sync_fail["persisted"] is True
    assert ing_sync_fail["sync_persisted"] is False
    assert "sync_warning" in ing_sync_fail

    # The result of a connector sync does not contain the internal scoped ID, and it reports that
    # the graph is missing.
    ConnectorRegistry.reset_singleton()
    conn_compressor = SimpleNamespace(graphs={}, chunks={}, file_metadata={})

    async def _fake_ingest(text, file_id, metadata=None, **kwargs):
        return SimpleNamespace(total_tokens=20, skeleton_tokens=5, compression_ratio=4.0)

    conn_compressor.ingest_file_async = _fake_ingest
    conn_ctx = {
        "connector_registry": ConnectorRegistry.get_registry(),
        "compressor": conn_compressor,
        "resource_manager": Mock(
            check_connector_batch_async=AsyncMock(return_value=(True, None)),
            reserve_document_async=AsyncMock(return_value=(Mock(token_id="t"), None)),
            commit_document_async=AsyncMock(return_value=True),
        ),
        "sync_manager": Mock(register_file=Mock(), export_metadata=Mock(return_value={})),
        "version_manager": Mock(add_version_async=AsyncMock()),
        "persistence": Mock(
            save_document=Mock(return_value=False), save_file_sync_metadata=Mock(return_value=True)
        ),
        "retrieval_history": {},
    }
    await handle_create_connector_feed(
        conn_ctx,
        {
            "name": "feed1",
            "connector_type": "web",
            "config": {"pages": [{"url": "https://example.com/p", "content": "Body"}]},
        },
    )
    raw_synced = await handle_sync_connector_feed(
        conn_ctx, {"name": "feed1", "workspace_id": "acme", "user_id": "alice"}
    )
    assert "scope__" not in raw_synced
    synced = json.loads(raw_synced)
    assert synced["results"][0]["persisted"] is False
    assert "persistence_warning" in synced["results"][0]
    assert "semantic graph was missing" in synced["results"][0]["persistence_warning"]


def test_empty_persistence_restore_with_real_structured_logger_emits_zero_errors(tmp_path):
    """An empty storage directory loads without an error entry in the log."""
    import logging

    from src.semantic_modulator.app.persistence_orchestration_service import (
        PersistenceOrchestrationService,
    )
    from src.structured_logging import get_logger

    storage_dir = tmp_path / "empty_store"
    persistence = PersistenceManager(storage_dir=str(storage_dir))
    adapter = SimpleNamespace(chunks={}, graphs={}, file_metadata={})
    resource_manager = Mock()
    sync_manager = Mock(export_metadata=Mock(return_value={}), import_metadata=Mock())
    structured_logger = get_logger("semantic-modulator-test")

    records: list[logging.LogRecord] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _CaptureHandler()
    structured_logger.logger.addHandler(handler)
    try:
        PersistenceOrchestrationService.load_persisted_documents(
            compressor=adapter,
            persistence=persistence,
            resource_manager=resource_manager,
            logger=structured_logger,
        )
        PersistenceOrchestrationService.load_file_sync_metadata(
            persistence=persistence,
            sync_manager=sync_manager,
            logger=structured_logger,
        )
        PersistenceOrchestrationService.save_file_sync_metadata(
            sync_manager=sync_manager,
            persistence=Mock(save_file_sync_metadata=Mock(return_value=False)),
            logger=structured_logger,
        )
        # The first parameter is positional-only, so ``message`` is also valid as a context key.
        structured_logger.info("evt_info", message="kw_detail")
        structured_logger.warning("evt_warn", message="kw_detail")
        structured_logger.debug("evt_debug", message="kw_detail")
        structured_logger.error("evt_err", message="kw_detail")
    finally:
        structured_logger.logger.removeHandler(handler)

    messages = [r.getMessage() for r in records]
    error_messages = [r.getMessage() for r in records if r.levelno >= logging.ERROR]
    assert "persistence_load" in messages
    assert "file_sync_load" in messages
    assert "file_sync_save_warning" in messages
    assert "evt_err" in error_messages
    assert "persistence_load_error" not in error_messages
    assert "file_sync_load_error" not in error_messages
    assert "file_sync_save_error" not in error_messages


@pytest.mark.parametrize("failure", ["json", "legacy_ids", "chroma"])
@pytest.mark.asyncio
async def test_delete_storage_error_allows_immediate_retry(tmp_path, monkeypatch, failure):
    from src.persistence import CHROMADB_AVAILABLE
    from src.semantic_modulator.app.router_binding import _format_result

    chroma = failure == "chroma"
    if chroma and not CHROMADB_AVAILABLE:
        pytest.skip("ChromaDB not available")
    ctx = _make_adapter_context(tmp_path)
    store = ctx["persistence"]
    store.use_chromadb = chroma
    doc = {"file_id": "retry_doc", "user_id": "reader"}
    key = compose_scoped_file_id(**doc)
    response = await handle_ingest(ctx, {**doc, "text": "First save, then retry deletion."})
    assert json.loads(response)["persisted"] is True
    ctx["retrieval_history"][key] = ["read"]
    path = (
        store._chroma_manifest(key)
        if chroma
        else store.documents_dir / f"{storage_key_for_canonical_id(key)}.json"
    )
    if failure == "legacy_ids":
        path = store.documents_dir / f"{storage_key_for_canonical_id(key)}_chunks.ids.json"
        path.write_text('["old_node"]', encoding="utf-8")
    assert path.is_file()
    unlink = Path.unlink

    def fail_once(target, *args, **kwargs):
        if target == path:
            raise OSError("temporary storage error")
        return unlink(target, *args, **kwargs)

    request = {**doc, "confirm": True}
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_once)
        error = await handle_delete_document(ctx, request)
    assert _format_result(error, "delete_document")[1] is True
    assert "Deleted Successfully" not in error and "retry" in error.lower()
    assert path.exists() and key in ctx["compressor"].graphs
    assert ctx["retrieval_history"][key] == ["read"]
    assert len(ctx["version_manager"].get_version_history(key)) == 1

    result = await handle_delete_document(ctx, request)
    assert "-Persistent storage (ChromaDB/JSON)" in result
    assert not path.exists() and key not in ctx["compressor"].graphs
    assert key not in ctx["retrieval_history"]
    assert ctx["version_manager"].get_version_history(key) == []
    reopened = _make_adapter_context(tmp_path)["persistence"]
    reopened.use_chromadb = chroma
    assert reopened.load_document(key) is None
    assert key not in reopened.list_documents()


MARKDOWN = "# Payment guide\n\n" + "\n\n".join(
    f"## Step {i}\n\n- Send the payment {i} to the bank.\n- Wait for the payment receipt {i}.\n\n"
    f"The bank confirms the payment {i}. The payment service stores the receipt {i}. " * 3
    for i in range(10)
)


def _restart(storage_root: Path) -> dict:
    context = _make_adapter_context(storage_root)
    PersistenceOrchestrationService.load_persisted_documents(
        compressor=context["compressor"],
        persistence=context["persistence"],
        resource_manager=context["resource_manager"],
        logger=Mock(),
    )
    PersistenceOrchestrationService.load_file_sync_metadata(
        persistence=context["persistence"], sync_manager=context["sync_manager"], logger=Mock()
    )
    return context


async def _skeleton(context: dict) -> dict:
    return json.loads(await handle_read_skeleton(context, {"file_id": "guide.md"}))


async def _update(context: dict, name: str, source: Path) -> None:
    text = source.read_text(encoding="utf-8")
    if name == "diff_reingest":
        result = json.loads(
            await handle_diff_reingest(context, {"file_id": "guide.md", "text": text})
        )
        assert result["chunks_unchanged"] == len(context["compressor"].chunks)
        assert result["chunks_updated"] == result["chunks_added"] == result["chunks_removed"] == 0
    elif name == "refresh_document":
        assert "[OK]" in await handle_refresh_document(context, {"file_id": "guide.md"})
    elif name == "ingest_directory":
        arguments = {"directory": str(source.parent), "patterns": ["*.md"]}
        assert json.loads(await handle_ingest_directory(context, arguments))["successful"] == 1
    else:
        documents = [{"file_id": "guide.md", "text": text}]
        result = json.loads(await handle_batch_ingest(context, {"documents": documents}))
        assert result["successful"] == 1


@pytest.mark.parametrize(
    "update", ["diff_reingest", "refresh_document", "ingest_directory", "batch_ingest_documents"]
)
@pytest.mark.parametrize("options", [{}, {"skeleton_ratio": 0.9}], ids=["default", "ratio"])
@pytest.mark.asyncio
async def test_strategy_and_ratio_survive_restarts_and_updates(tmp_path, update, options):
    source = tmp_path / "source" / "guide.md"
    source.parent.mkdir()
    source.write_text(MARKDOWN, encoding="utf-8")
    context = _make_adapter_context(tmp_path)
    arguments = {"text": MARKDOWN, "file_id": "guide.md", "file_path": str(source), **options}
    result = json.loads(await handle_ingest(context, arguments))
    assert result["chunking_strategy_used"] == "auto-detected: fixed"
    before = await _skeleton(context)
    assert before["total_nodes"] == 11

    for _ in range(2):
        context = _restart(tmp_path)
        assert await _skeleton(context) == before
        await _update(context, update, source)
        assert await _skeleton(context) == before
    assert await _skeleton(_restart(tmp_path)) == before

    metadata = context["compressor"].file_metadata["guide.md"]
    assert not {"chunking_strategy", "skeleton_ratio"} & set(metadata)


@pytest.mark.asyncio
async def test_a_failed_ingestion_does_not_change_the_document(tmp_path, monkeypatch):
    context = _make_adapter_context(tmp_path)
    document = {"text": MARKDOWN, "file_id": "guide.md"}
    await handle_ingest(context, {**document, "skeleton_ratio": 0.9})
    before = await _skeleton(context)

    with monkeypatch.context() as patch:
        encode = AsyncMock(side_effect=RuntimeError("the model is not available"))
        patch.setattr(context["compressor"]._text_compressor, "_encode_async", encode)
        with pytest.raises(RuntimeError, match="not available"):
            await handle_ingest(context, {**document, "skeleton_ratio": 0.1})
        text = MARKDOWN + "More text."
        patch.setattr("src.handlers.compression_handlers_extended._profile_ratio", lambda *_: 0.1)
        batch = {"documents": [{"file_id": "guide.md", "text": text}]}
        assert json.loads(await handle_batch_ingest(context, batch))["failed"] == 1

    assert await _skeleton(context) == before
    assert await _skeleton(_restart(tmp_path)) == before

    # A new ingestion without a ratio uses the default again.
    await handle_ingest(context, document)
    default = await _skeleton(context)
    assert default["skeleton_tokens"] < before["skeleton_tokens"]
    assert await _skeleton(_restart(tmp_path)) == default


@pytest.mark.asyncio
async def test_statistics_are_the_same_after_a_restart(tmp_path):
    context = _make_adapter_context(tmp_path)
    await handle_ingest(context, {"text": MARKDOWN, "file_id": "guide.md"})
    before = await handle_get_stats(context, {"file_id": "guide.md"})
    documents = await handle_list_documents(context, {})

    context = _restart(tmp_path)
    assert await handle_get_stats(context, {"file_id": "guide.md"}) == before
    assert await handle_list_documents(context, {}) == documents
    skeleton = await _skeleton(context)
    stats = context["compressor"].get_stats("guide.md")
    for key in ("total_nodes", "total_tokens", "skeleton_tokens", "compression_ratio"):
        assert stats[key] == skeleton[key]
