"""Each account has its own data in the stores that the whole process shares."""

import json

import pytest

from src.account_registry import AccountObjects, account_directory, registry_account
from src.evidence_bundle import EvidenceStore
from src.handlers.mcp_core.dispatch import route_tool_call
from src.server import SemanticModulatorServer

DOCUMENT = "\n\n".join(
    f"## Part {number}\n\nThe deployment key {number} rotates weekly in region {number}."
    for number in range(8)
)


@pytest.fixture
def call(tmp_path, monkeypatch):
    """Call a tool as an account. Each account has a server context and a directory of its own."""
    contexts = {}
    for account in ("first", "second"):
        monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path / account))
        contexts[account] = {
            **SemanticModulatorServer()._build_context(),
            "_registry_account": account,
        }

    async def call_tool(account, name, **arguments):
        return json.loads(await route_tool_call(name, arguments, contexts[account]))

    return call_tool


@pytest.mark.asyncio
async def test_memories_belong_to_one_account(call):
    memory = (await call("first", "add_memory", text="The user prefers tabs"))["memory"]

    assert (await call("first", "list_memories"))["total_memories"] == 1
    assert (await call("second", "list_memories"))["total_memories"] == 0
    assert (await call("second", "search_memory", query="tabs"))["total_results"] == 0
    assert (await call("second", "compile_knowledge"))["total_memories"] == 0
    with pytest.raises(ValueError, match="Unknown memory"):
        await call("second", "delete_memory", memory_id=memory["memory_id"])
    assert (await call("first", "list_memories"))["total_memories"] == 1


@pytest.mark.asyncio
async def test_handoff_bundles_and_evidence_belong_to_one_account(call):
    for account in ("first", "second"):
        await call(account, "ingest_context", file_id="doc", text=DOCUMENT)
    await call("first", "create_handoff_bundle", file_id="doc", bundle_id="bundle")

    assert (await call("second", "list_handoff_bundles"))["total_bundles"] == 0
    with pytest.raises(ValueError, match="not found"):
        await call("second", "get_handoff_bundle", bundle_id="bundle")
    assert (await call("second", "get_evidence_stats"))["total_bundles"] == 0

    # The identifiers and the documents of the accounts are independent of each other.
    await call("second", "create_handoff_bundle", file_id="doc", bundle_id="bundle", query="region")
    assert (await call("first", "get_evidence_stats"))["total_bundles"] == 1
    assert (await call("first", "get_handoff_bundle", bundle_id="bundle"))["status"] == "success"


@pytest.mark.asyncio
async def test_an_empty_evidence_store_of_the_context_is_used(tmp_path, monkeypatch):
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path))
    store = EvidenceStore()
    context = {**SemanticModulatorServer()._build_context(), "evidence_store": store}
    await route_tool_call("ingest_context", {"file_id": "doc", "text": DOCUMENT}, context)

    await route_tool_call("create_handoff_bundle", {"file_id": "doc"}, context)

    assert len(store) == 1
    stats = json.loads(await route_tool_call("get_evidence_stats", {}, context))
    assert stats["total_bundles"] == 1


@pytest.mark.asyncio
async def test_multimodal_documents_belong_to_one_account(call):
    await call("first", "ingest_multimodal", doc_id="report", text_content="The first secret")

    with pytest.raises(ValueError, match="not found"):
        await call("second", "search_multimodal", doc_id="report", query="secret")

    await call("second", "ingest_multimodal", doc_id="report", text_content="Another text")
    found = await call("first", "search_multimodal", doc_id="report", query="secret")
    assert "The first secret" in json.dumps(found)


@pytest.mark.asyncio
async def test_hidden_tool_outputs_belong_to_one_account(call):
    saved = await call("first", "filter_cli_output", text="private line\n" * 40)
    key = saved["tool_key"]

    assert (await call("second", "manage_context", disable=[key]))["status"] == "error"
    assert (await call("first", "manage_context", disable=[key]))["status"] == "success"


@pytest.mark.asyncio
async def test_an_output_of_two_accounts_has_two_visibility_settings(call):
    keys = {
        account: (await call(account, "filter_cli_output", text="same line\n" * 40))["tool_key"]
        for account in ("first", "second")
    }
    await call("first", "manage_context", disable=[keys["first"]])

    restored = await call("second", "manage_context", enable=[keys["second"]])
    assert restored["status"] == "success"
    assert restored["tokens_debited"] == 0


@pytest.fixture
def as_account():
    tokens = []

    def select(account):
        tokens.append(registry_account.set(account))

    yield select
    for token in reversed(tokens):
        registry_account.reset(token)


def test_account_objects_creates_one_object_for_each_account(as_account):
    objects = AccountObjects(list)
    shared = objects.get()
    as_account("first")
    first = objects.get()
    as_account("second")

    assert objects.get() is not first
    as_account("first")
    assert objects.get() is first
    as_account(None)
    assert objects.get() is shared


def test_account_objects_removes_the_least_recently_used_object(as_account):
    objects = AccountObjects(list, max_accounts=2)
    created = {}
    for account in ("first", "second", "first", "third"):
        as_account(account)
        created[account] = objects.get()

    as_account("first")
    assert objects.get() is created["first"]
    as_account("second")
    assert objects.get() is not created["second"]


def test_account_directory_does_not_contain_the_account_name(tmp_path, as_account):
    assert account_directory(tmp_path) == tmp_path
    as_account("../first")
    first = account_directory(tmp_path)
    as_account("second")

    assert first.parent == account_directory(tmp_path).parent == tmp_path / "accounts"
    assert first != account_directory(tmp_path)
    assert first.name.isalnum()
