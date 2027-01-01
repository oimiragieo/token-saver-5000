"""Deleted documents leave no copies, and stores for original output stay within their limits."""

import asyncio
import json
import os
import stat

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from src.context_visibility import ContextVisibilityManager
from src.evidence_bundle import EvidenceBundle
from src.handlers import token_optimization_handlers as handlers
from src.server import SemanticModulatorServer
from src.structured_bundles import HandoffBundleRegistry
from src.tee_recovery import TEE_MODE_ALWAYS, TeeStore

MARKER = "violet harbour protocol"
LOG = "\n".join(f"tests/test_{n}.py::test_case PASSED" for n in range(200))
LOG += "\n==== 200 passed in 1.00s ===="


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    HandoffBundleRegistry.reset_singleton()
    return SemanticModulatorServer()


def _call(server, *calls):
    async def run():
        async with create_connected_server_and_client_session(server.server) as client:
            results = [await client.call_tool(name, arguments) for name, arguments in calls]
        return [result.content[0].text for result in results]

    return asyncio.run(run())


def _evidence():
    return EvidenceBundle.create("handoff_bundle", "input", "output", 10, 5, {})


def _create(registry, document, **options):
    return registry.create_bundle(
        scoped_doc_id=document,
        artifact={"summary": "text"},
        replay_text="text",
        evidence_bundle=_evidence(),
        **options,
    )


def test_deleted_document_leaves_no_copy(server, tmp_path):
    text = f"The {MARKER} starts at nine. It needs two operators and a written record. " * 20
    scope = {"session_id": "s1"}
    *_, bundles, deleted, remaining = _call(
        server,
        ("ingest_context", {"file_id": "plan", "text": text, **scope}),
        ("read_skeleton", {"file_id": "plan", **scope}),
        ("search_semantic", {"query": "operators", **scope}),
        ("create_handoff_bundle", {"file_id": "plan", **scope}),
        ("create_handoff_bundle", {"file_id": "plan", "query": "operators", **scope}),
        ("list_handoff_bundles", scope),
        ("delete_document", {"file_id": "plan", "confirm": True, **scope}),
        ("list_handoff_bundles", scope),
    )
    assert json.loads(bundles)["total_bundles"] == 2
    assert "Handoff bundles: 2" in deleted
    assert json.loads(remaining)["total_bundles"] == 0
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert MARKER.encode() not in path.read_bytes(), path


def test_bundles_of_other_documents_are_kept():
    registry = HandoffBundleRegistry()
    _create(registry, "scope__s=a__f=plan", bundle_id="one")
    _create(registry, "scope__s=b__f=plan", bundle_id="two")
    assert registry.forget_document("scope__s=a__f=plan") == 1
    assert registry.get_bundle("two", session_id="b")["bundle_id"] == "two"


def test_bundle_id_of_another_scope_is_not_replaced():
    registry = HandoffBundleRegistry()
    _create(registry, "scope__s=a__f=plan", bundle_id="shared")
    with pytest.raises(ValueError, match="already in use"):
        _create(registry, "scope__s=b__f=plan", bundle_id="shared")
    assert registry.get_bundle("shared", session_id="a")["bundle_id"] == "shared"


def test_number_of_bundles_is_limited():
    registry = HandoffBundleRegistry(max_bundles=3)
    for index in range(5):
        _create(registry, f"document{index}", bundle_id=f"bundle{index}")
    assert {item["bundle_id"] for item in registry.list_bundles()} == {
        "bundle2",
        "bundle3",
        "bundle4",
    }


def test_filtered_output_can_be_recovered(server):
    (filtered,) = _call(server, ("filter_cli_output", {"text": LOG, "session_id": "s1"}))
    entry_id = json.loads(filtered)["entry_id"]
    listed, original, other = _call(
        server,
        ("list_tee_entries", {"session_id": "s1"}),
        ("get_original_output", {"entry_id": entry_id, "session_id": "s1"}),
        ("get_original_output", {"entry_id": entry_id, "session_id": "s2"}),
    )
    assert [entry["entry_id"] for entry in json.loads(listed)["entries"]] == [entry_id]
    assert json.loads(original)["original_text"] == LOG
    assert json.loads(other)["status"] == "error"


def test_sessions_share_the_limit_for_saved_output(server, monkeypatch, tmp_path):
    monkeypatch.setenv("TEE_MAX_ENTRIES", "4")
    handlers._tee_stores.clear()
    calls = [
        ("filter_cli_output", {"text": f"{LOG}\nrun {n}", "session_id": f"s{n}"}) for n in range(9)
    ]
    _call(server, *calls)
    assert len(list((tmp_path / "tee").rglob("*.json"))) == 4


def _store(path, **options):
    return TeeStore(mode=TEE_MODE_ALWAYS, persist_dir=str(path), **options)


def _save(store, text, session="s1"):
    return store.store(text, "short", 90.0, "test", session_id=session)


def _list(store, session="s1"):
    return [
        item["entry_id"] for item in store.list_entries(workspace_id="default", session_id=session)
    ]


def test_saved_output_can_be_listed_and_deleted_after_a_restart(tmp_path):
    first = _store(tmp_path)
    one, two, three = (_save(first, f"output {n}") for n in range(3))
    restarted = _store(tmp_path)
    assert _list(restarted) == [three, two, one]
    scope = {"workspace_id": "default", "session_id": "s1"}
    assert restarted.delete(one, **scope)
    assert not (tmp_path / f"{one}.json").exists()
    assert restarted.clear(**scope) == 2
    assert not list(tmp_path.iterdir())
    assert _list(first) == []
    assert first.get(one, **scope) is None


def test_limits_apply_to_files_of_earlier_processes(tmp_path):
    for index in range(4):
        _save(_store(tmp_path, max_entries=2), f"output {index}")
    assert len(list(tmp_path.iterdir())) == 2


def test_failed_write_keeps_the_previous_file(tmp_path, monkeypatch):
    store = _store(tmp_path)
    entry_id = _save(store, "output")
    path = tmp_path / f"{entry_id}.json"
    before = path.read_bytes()

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr("src.atomic_io.os.replace", fail)
    with pytest.raises(OSError):
        _save(store, "output")
    assert path.read_bytes() == before
    assert [item.name for item in tmp_path.iterdir()] == [path.name]


def test_damaged_file_is_ignored(tmp_path):
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    (tmp_path / "list.json").write_text("[]", encoding="utf-8")
    assert _list(_store(tmp_path)) == []


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file mode for other users")
def test_saved_output_is_readable_only_by_its_owner(tmp_path):
    entry_id = _save(_store(tmp_path), "output")
    assert stat.S_IMODE((tmp_path / f"{entry_id}.json").stat().st_mode) == 0o600


def test_registered_outputs_are_limited():
    store = TeeStore(mode=TEE_MODE_ALWAYS, max_entries=3)
    manager = ContextVisibilityManager(tee_store=store)
    for index in range(10):
        manager.register(f"key{index}", f"output {index}")
    assert manager.disable(["key7", "key8", "key9"])["disabled"] == ["key7", "key8", "key9"]
    with pytest.raises(KeyError, match="key6"):
        manager.render("key6")
    for records in (manager._handles, manager._originals, manager._tee_ids):
        assert len(records) == 3


def test_registered_outputs_are_limited_by_size():
    store = TeeStore(mode=TEE_MODE_ALWAYS, max_size_mb=1)
    manager = ContextVisibilityManager(tee_store=store)
    for index in range(20):
        manager.register(f"key{index}", str(index) * 100_000)
    assert sum(len(text) for text in manager._originals.values()) <= 2**20
