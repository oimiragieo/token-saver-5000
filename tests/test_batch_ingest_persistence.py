"""Batch and directory ingest must leave the same durable state as a single ingest.

The persistence, version, sync and resource managers write to disk. Only the embedding model is a
stub. A restart is a second set of managers.
"""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.code_compression_adapter import CodeCompressionAdapter
from src.embeddings import EmbeddingManager
from src.file_sync_manager import FileSyncManager
from src.handlers.compression_handlers_extended import (
    handle_batch_ingest,
    handle_ingest_directory,
)
from src.handlers.compression_handlers_ingest import handle_ingest
from src.handlers.file_sync_handlers import handle_refresh_document
from src.identity_scope import compose_scoped_file_id
from src.path_validator import PathValidator
from src.persistence import PersistenceManager
from src.resource_manager import ResourceLimits, ResourceManager
from src.semantic_modulator.app.persistence_orchestration_service import (
    PersistenceOrchestrationService,
)
from src.version_manager import VersionManager

TEXT = "The cooling loop holds nine percent glycol. Replace the filter every spring."


class _StubEncoder:
    def encode(self, texts, **_kwargs):
        return np.array([[1.0, float(len(text) % 7)] for text in texts])


class _Log:
    def info(self, *_a, **_k): ...

    warning = error = debug = info


@pytest.fixture
def start_server(tmp_path, monkeypatch):
    """Return a function that builds a handler context from the files on disk."""
    monkeypatch.setattr(EmbeddingManager, "get_text_embedder", lambda *_a, **_k: _StubEncoder())
    data = tmp_path / "data"

    def start(**limits):
        context = {
            "compressor": CodeCompressionAdapter(),
            "persistence": PersistenceManager(str(data)),
            "version_manager": VersionManager(str(data / "versions")),
            "sync_manager": FileSyncManager(),
            "resource_manager": ResourceManager(ResourceLimits(**limits)),
            "path_validator": PathValidator([str(tmp_path)]),
            "retrieval_history": {},
        }
        PersistenceOrchestrationService.load_persisted_documents(
            compressor=context["compressor"],
            persistence=context["persistence"],
            resource_manager=context["resource_manager"],
            logger=_Log(),
        )
        PersistenceOrchestrationService.load_file_sync_metadata(
            persistence=context["persistence"],
            sync_manager=context["sync_manager"],
            logger=_Log(),
        )
        return context

    return start


def _docs(*names):
    return [{"file_id": name, "text": f"{TEXT} Document {name}."} for name in names]


def _by_id(response):
    return {entry["file_id"]: entry for entry in response["results"]}


@pytest.mark.asyncio
async def test_real_adapter_tracks_ingest_filters_invalid_facts_and_forgets_on_delete(start_server):
    from src.handlers.compression_handlers_ingest import handle_delete_document
    from src.handlers.compression_handlers_read import handle_read_skeleton, handle_search_semantic

    context = start_server()
    adapter = context["compressor"]
    await handle_ingest(context, {"file_id": "notes", "text": TEXT})
    graph = adapter._temporal_graph
    assert [fact["fact_id"] for fact in graph.get_active_facts("notes")] == ["notes_n0"]
    assert adapter._access_tracker.get_access_info("notes") is not None
    assert len(adapter._compression_replay.get_history("notes")) == 1
    graph.invalidate_fact("notes_n0", reason="outdated")
    skeleton = json.loads(
        await handle_read_skeleton(context, {"file_id": "notes", "node_map": True})
    )
    assert "notes_n0" not in skeleton["node_map"]
    args = {"file_id": "notes", "query": "cooling"}
    assert json.loads(await handle_search_semantic(context, args))["results"] == []
    args["include_invalidated"] = True
    assert (
        json.loads(await handle_search_semantic(context, args))["results"][0]["node_id"]
        == "notes_n0"
    )

    await handle_delete_document(context, {"file_id": "notes", "confirm": True})
    assert not graph.list_fact_history(doc_id="notes")
    assert not graph.search_timeline(doc_id="notes")
    assert adapter._access_tracker.get_access_info("notes") is None
    assert adapter._compression_replay.get_history("notes") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["diff", "refresh"])
async def test_update_handlers_reserve_space_before_changing_the_document(
    start_server, tmp_path, mode
):
    from src.handlers.compression_handlers_extended import handle_diff_reingest

    context = start_server(max_total_storage_mb=256 / (1024 * 1024))
    path = tmp_path / "notes.txt"
    path.write_text(TEXT, encoding="utf-8")
    await handle_ingest(context, {"file_id": "notes", "text": TEXT, "file_path": str(path)})
    manager = context["resource_manager"]

    async def update(text):
        if mode == "diff":
            return await handle_diff_reingest(context, {"file_id": "notes", "text": text})
        path.write_text(text, encoding="utf-8")
        return await handle_refresh_document(context, {"file_id": "notes"})

    assert "Total storage limit exceeded" in await update(TEXT * 10)
    assert context["compressor"].chunks["notes_n0"].text == TEXT
    assert manager.document_sizes["notes"] == len(TEXT.encode()) / (1024 * 1024)
    assert not manager.pending_reservations

    admitted = TEXT + " Another note."
    response = await update(admitted)
    assert ("success" if mode == "diff" else "[OK]") in response
    assert manager.document_sizes["notes"] == len(admitted.encode()) / (1024 * 1024)
    assert not manager.pending_reservations


@pytest.mark.asyncio
async def test_restart_preserves_the_utf8_storage_charge(start_server):
    server = start_server()
    text = "Café avec 東京. " * 30 + "\n\n☕  "
    await handle_ingest(server, {"file_id": "notes", "text": text})
    size = len(text.encode("utf-8")) / (1024 * 1024)
    assert server["resource_manager"].document_sizes["notes"] == size
    assert start_server()["resource_manager"].document_sizes["notes"] == size


@pytest.mark.asyncio
async def test_batch_documents_survive_a_restart(start_server):
    response = json.loads(
        await handle_batch_ingest(
            start_server(), {"documents": _docs("one", "two"), "workspace_id": "acme"}
        )
    )

    assert {name: entry["persisted"] for name, entry in _by_id(response).items()} == {
        "one": True,
        "two": True,
    }
    assert response["sync_persisted"] is True
    assert "persistence_warning" not in response

    restarted = start_server()
    for name in ("one", "two"):
        doc_id = compose_scoped_file_id(name, workspace_id="acme")
        nodes = restarted["compressor"].graphs[doc_id].nodes()
        stored = " ".join(restarted["compressor"].chunks[node_id].text for node_id in nodes)
        assert f"Document {name}." in stored
        assert doc_id in restarted["sync_manager"].file_metadata
        assert restarted["version_manager"].get_latest_content(doc_id) == (
            f"{TEXT} Document {name}."
        )
        assert doc_id in restarted["resource_manager"].document_sizes


@pytest.mark.asyncio
async def test_directory_documents_survive_a_restart_and_track_their_source(start_server, tmp_path):
    source = tmp_path / "project"
    source.mkdir()
    (source / "notes.py").write_text(f'"""{TEXT}"""\n', encoding="utf-8")

    response = json.loads(await handle_ingest_directory(start_server(), {"directory": str(source)}))

    assert _by_id(response)["notes.py"]["persisted"] is True
    restarted = start_server()
    assert "notes.py" in restarted["compressor"].graphs
    tracked = restarted["sync_manager"].file_metadata["notes.py"]
    assert tracked.file_path == str((source / "notes.py").resolve())


@pytest.mark.asyncio
async def test_directory_document_can_be_refreshed_after_a_restart(start_server, tmp_path):
    source = tmp_path / "project"
    source.mkdir()
    (source / "notes.py").write_text(f'"""{TEXT}"""\n', encoding="utf-8")
    await handle_ingest_directory(start_server(), {"directory": str(source)})
    (source / "notes.py").write_text('"""The loop now runs on plain water."""\n', "utf-8")

    context = start_server()
    await handle_refresh_document(context, {"file_id": "notes.py"})

    stored = " ".join(node.text for node in context["compressor"].chunks.values())
    assert "plain water" in stored
    assert "glycol" not in stored


@pytest.mark.asyncio
async def test_batch_metadata_cannot_choose_the_tracked_source_file(start_server):
    """``refresh_document`` reads the tracked path, so a caller must not be able to set it here."""
    context = start_server()
    document = {**_docs("one")[0], "metadata": {"file_path": "/etc/hostname"}}

    await handle_batch_ingest(context, {"documents": [document]})

    assert context["sync_manager"].file_metadata["one"].file_path is None


@pytest.mark.asyncio
async def test_batch_says_when_a_document_was_not_saved(start_server, monkeypatch):
    context = start_server()
    save = context["persistence"].save_document
    monkeypatch.setattr(
        context["persistence"],
        "save_document",
        lambda file_id, **kwargs: file_id != "two" and save(file_id=file_id, **kwargs),
    )

    response = json.loads(await handle_batch_ingest(context, {"documents": _docs("one", "two")}))

    assert response["successful"] == 2
    assert _by_id(response)["one"]["persisted"] is True
    assert _by_id(response)["two"]["persisted"] is False
    assert "two" in response["persistence_warning"]


@pytest.mark.asyncio
async def test_batch_respects_the_document_limit(start_server):
    context = start_server(max_documents=2)

    response = json.loads(
        await handle_batch_ingest(context, {"documents": _docs("one", "two", "three")})
    )

    assert [entry["success"] for entry in response["results"]] == [True, True, False]
    assert "Too many documents" in _by_id(response)["three"]["error"]
    assert "three" not in context["compressor"].graphs
    assert context["resource_manager"].reservations_by_token == {}


@pytest.mark.asyncio
async def test_failed_batch_document_gives_its_capacity_back(start_server):
    context = start_server(max_documents=1)
    context["compressor"]._text_compressor.model.encode = None  # Every ingest fails from here.

    response = json.loads(await handle_batch_ingest(context, {"documents": _docs("one")}))

    assert response["failed"] == 1
    assert context["resource_manager"].reservations_by_token == {}
    assert context["resource_manager"].document_sizes == {}


@pytest.mark.asyncio
async def test_concurrent_single_ingests_cannot_exceed_the_document_limit(start_server):
    context = start_server(max_documents=2)

    results = await asyncio.gather(
        *(handle_ingest(context, document) for document in _docs("a", "b", "c", "d")),
        return_exceptions=True,
    )

    refused = [result for result in results if isinstance(result, Exception)]
    assert len(refused) == 2
    assert all("Too many documents" in str(error) for error in refused)
    assert len(context["compressor"].graphs) == 2
    assert context["resource_manager"].reservations_by_token == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["reserve", "commit"])
async def test_batch_cancelled_during_admission_or_commit_releases_all_tokens(
    start_server, monkeypatch, phase
):
    context = start_server()
    manager = context["resource_manager"]
    reserve = manager.reserve_document_async

    async def cancel_second(file_id, size):
        if file_id == "two":
            raise asyncio.CancelledError()
        return await reserve(file_id, size)

    async def cancel_commit(token):
        raise asyncio.CancelledError()

    if phase == "reserve":
        monkeypatch.setattr(manager, "reserve_document_async", cancel_second)
    else:
        monkeypatch.setattr(manager, "commit_document_async", cancel_commit)
    with pytest.raises(asyncio.CancelledError):
        await handle_batch_ingest(context, {"documents": _docs("one", "two")})
    assert manager.pending_reservations == {}
    assert manager.reservations_by_token == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("ingest", ["single", "batch"])
async def test_cancelled_ingest_gives_its_capacity_back(start_server, monkeypatch, ingest):
    context = start_server()
    started = asyncio.Event()

    async def never_finishes(*_args, **_kwargs):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(context["compressor"], "ingest_file_async", never_finishes)
    document = _docs("one")[0]
    request = asyncio.create_task(
        handle_ingest(context, document)
        if ingest == "single"
        else handle_batch_ingest(context, {"documents": [document]})
    )
    await started.wait()
    assert len(context["resource_manager"].reservations_by_token) == 1

    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request

    assert context["resource_manager"].reservations_by_token == {}


@pytest.mark.asyncio
async def test_batch_works_with_a_minimal_context(start_server):
    """The methods for reserving capacity are optional for a resource manager."""
    context = start_server()
    context["resource_manager"] = SimpleNamespace()

    response = json.loads(await handle_batch_ingest(context, {"documents": _docs("one")}))

    assert _by_id(response)["one"]["persisted"] is True


@pytest.mark.asyncio
async def test_directory_cap_is_stable_and_skips_unneeded_validation(
    start_server, tmp_path, monkeypatch
):
    import threading

    source = tmp_path / "project"
    source.mkdir()
    for name in ("zeta", "gamma", "beta", "alpha", "skip"):
        (source / f"{name}.py").write_text(TEXT, encoding="utf-8")
    ctx = start_server()
    validator = ctx["path_validator"]
    validate = validator.validate
    checked = []
    loop_thread = threading.get_ident()

    def record(path):
        if str(path).endswith(".py"):
            checked.append((str(path), threading.get_ident()))
        return validate(path)

    monkeypatch.setattr(validator, "validate", record)
    args = dict(
        directory=str(source),
        patterns=["*.py", "**/*.py"],
        exclude_patterns=["skip.py"],
        max_files=2,
    )
    response = json.loads(await handle_ingest_directory(ctx, args))
    assert response["total_files_found"] == 5
    assert response["files_after_exclusion"] == 4
    assert [entry["file_id"] for entry in response["results"]] == ["alpha.py", "beta.py"]
    assert len(checked) == 2
    assert all(thread != loop_thread for _, thread in checked)


@pytest.mark.asyncio
async def test_incremental_update_keeps_the_link_to_the_source_file(tmp_path):
    from unittest.mock import AsyncMock, Mock

    import networkx as nx

    from src.handlers.compression_handlers_extended import handle_diff_reingest
    from src.handlers.file_sync_handlers import handle_diff_cached_file

    source = tmp_path / "notes.txt"
    source.write_text("First.")
    compressor = Mock(
        chunks={},
        graphs={"notes": nx.Graph()},
        file_metadata={},
        diff_reingest_async=AsyncMock(
            return_value=SimpleNamespace(
                chunks_unchanged=0,
                chunks_updated=1,
                chunks_added=0,
                chunks_removed=0,
                skeleton=SimpleNamespace(total_tokens=4, skeleton_tokens=4, compression_ratio=1.0),
            )
        ),
    )
    context = {
        "compressor": compressor,
        "sync_manager": FileSyncManager(),
        "version_manager": VersionManager(storage_dir=str(tmp_path / "versions")),
        "persistence": Mock(),
        "resource_manager": ResourceManager(),
    }
    context["sync_manager"].register_file("notes", str(source), "First.")

    source.write_text("First. Second.")
    await handle_diff_reingest(context, {"file_id": "notes", "text": "First. Second."})
    assert context["sync_manager"].check_file_sync("notes")["in_sync"]
    context["persistence"].save_file_sync_metadata.assert_called()

    source.write_text("First. Second. Third.")
    diff = await handle_diff_cached_file(context, {"file_id": "notes"})
    assert "+First. Second. Third." in diff
