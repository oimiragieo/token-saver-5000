"""Every way to ingest a document keeps its facts, its file name and its link to the source."""

import json
import os

import pytest

from src.handlers.mcp_core import route_tool_call
from src.path_validator import PathValidator
from src.safe_identifier import file_id_for_path, validate_safe_storage_id

ORIGINAL = "The payment service retries a failed request three times. Then it alerts the operator."
REVISED = "The payment service retries a failed request five times. Then it stops the import."


async def call(name, context, **arguments):
    return json.loads(await route_tool_call(name, arguments, context))


@pytest.fixture
def context(handler_context, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    return {**handler_context, "path_validator": PathValidator([str(source)]), "source": source}


def active_text(context, file_id):
    graph = context["compressor"]._temporal_graph
    return " ".join(fact["content"] for fact in graph.get_active_facts(file_id))


@pytest.mark.asyncio
async def test_directory_and_batch_ingestion_record_facts(context):
    (context["source"] / "notes.txt").write_text(ORIGINAL)
    await call("ingest_directory", context, directory=str(context["source"]), patterns=["*.txt"])
    documents = [{"file_id": "batch.txt", "text": ORIGINAL}]
    await call("batch_ingest_documents", context, documents=documents)

    assert "three times" in active_text(context, "notes.txt")
    assert "three times" in active_text(context, "batch.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize("update", ["diff_reingest", "refresh_document"])
async def test_an_update_replaces_the_facts(context, update):
    path = context["source"] / "notes.txt"
    path.write_text(ORIGINAL)
    arguments = {"file_id": "notes", "text": ORIGINAL, "file_path": str(path)}
    await call("ingest_context", context, **arguments)
    path.write_text(REVISED)

    arguments = {"text": REVISED} if update == "diff_reingest" else {}
    await route_tool_call(update, {"file_id": "notes", **arguments}, context)

    assert "five times" in active_text(context, "notes")
    assert "three times" not in active_text(context, "notes")


@pytest.mark.asyncio
async def test_files_with_unusual_names_are_ingested(context):
    names = ["My plan (final).md", "c++ notes.md", "Übersicht.md", "plain.md"]
    for index, name in enumerate(names):
        (context["source"] / name).write_text(f"{ORIGINAL} Number {index}.")

    result = await call(
        "ingest_directory", context, directory=str(context["source"]), patterns=["*.md"]
    )

    assert "skipped_files" not in result
    ids = {os.path.basename(entry["path"]): entry["file_id"] for entry in result["results"]}
    assert set(ids) == set(names)
    assert ids["plain.md"] == "plain.md"
    assert len(set(ids.values())) == len(names)
    for index, name in enumerate(names):
        assert f"Number {index}" in active_text(context, ids[name])


@pytest.mark.parametrize(
    "path",
    ["a b.md", "docs/a+b.md", "a..b.md", "sc_notes/x.md", ".env file", "-x y", "x" * 20 + "é.txt"],
)
def test_the_id_of_a_path_is_valid_and_unique(path):
    file_id = file_id_for_path(path)
    assert validate_safe_storage_id(file_id, allow_subdirs=True, allow_empty=False) is None
    assert file_id == file_id_for_path(path)
    assert file_id != file_id_for_path(path.replace("a", "ä") + "!")


@pytest.mark.asyncio
async def test_an_invalid_feed_name_is_rejected(context):
    arguments = {"name": "my feed", "connector_type": "web", "config": {"pages": []}}
    with pytest.raises(Exception, match="name"):
        await route_tool_call("create_connector_feed", arguments, context)


@pytest.mark.asyncio
async def test_a_change_during_the_ingestion_is_reported(context):
    path = context["source"] / "notes.txt"
    path.write_text(REVISED)
    arguments = {"file_id": "notes", "text": ORIGINAL, "file_path": str(path)}
    await call("ingest_context", context, **arguments)

    assert not (await call("check_file_sync", context, file_id="notes"))["in_sync"]


@pytest.mark.asyncio
async def test_windows_line_endings_are_not_a_change(context):
    path = context["source"] / "notes.txt"
    text = f"{ORIGINAL}\r\n{REVISED}\r\n"
    path.write_bytes(text.encode())
    await call("ingest_context", context, file_id="notes", text=text, file_path=str(path))
    os.utime(path, (1, 1))

    assert (await call("check_file_sync", context, file_id="notes"))["in_sync"]


@pytest.mark.asyncio
async def test_a_document_without_an_access_can_be_stale(context, monkeypatch):
    from src.context_decay import AccessTracker

    await call("ingest_context", context, file_id="old", text=ORIGINAL)
    await call("ingest_context", context, file_id="new", text=REVISED)
    # A restart clears the accesses.
    monkeypatch.setattr(context["compressor"], "_access_tracker", AccessTracker())
    context["sync_manager"].file_metadata["old"].ingestion_time -= 7200

    result = await call("evict_stale", context, max_age_seconds=3600)
    assert result["stale_documents"] == ["old"]


@pytest.mark.asyncio
async def test_a_search_survives_the_replacement_of_a_document(context, monkeypatch):
    compressor = context["compressor"]
    await call("ingest_context", context, file_id="notes", text=ORIGINAL)
    found = compressor.search_semantic_with_scores_typed("payment", "notes", 5)
    found[0].append(("notes_n99", 0.1))
    monkeypatch.setattr(compressor, "search_semantic_with_scores_typed", lambda *a, **k: found)

    result = await call("search_semantic", context, query="payment", file_id="notes")
    assert [entry["node_id"] for entry in result["results"]] == ["notes_n0"]


@pytest.mark.asyncio
async def test_the_timeline_lists_an_access_once(context):
    await call("ingest_context", context, file_id="notes", text=ORIGINAL)
    await call("read_skeleton", context, file_id="notes")
    await call("search_semantic", context, query="payment", file_id="notes")

    events = (await call("search_timeline", context, file_id="notes"))["events"]
    types = [event["event_type"] for event in events]
    assert types.count("read_skeleton") == types.count("search_semantic") == 1
    assert all(event["timestamp"].endswith("Z") for event in events)


@pytest.mark.asyncio
async def test_a_result_does_not_repeat_the_skeleton(context):
    text = "\n\n".join(f"Section {i}. {ORIGINAL} {REVISED}" for i in range(40))
    await call("ingest_context", context, file_id="notes", text=text)

    plain = await call("read_skeleton", context, file_id="notes")
    skeleton = plain["skeleton_text"]
    assert not {"node_map", "cache_stable_prefix"} & set(plain)
    assert len(json.dumps(plain)) < len(json.dumps(skeleton)) + 2_500
    full = await call(
        "read_skeleton", context, file_id="notes", node_map=True, cache_stable_prefix=True
    )
    assert full["node_map"] and full["cache_stable_prefix"]

    bundle = await call("create_handoff_bundle", context, file_id="notes")
    replay = await call("replay_handoff_bundle", context, bundle_id=bundle["bundle"]["bundle_id"])
    line = max(skeleton.splitlines(), key=len)
    assert json.dumps(replay).count(json.dumps(line)[1:-1]) == 1


@pytest.mark.asyncio
async def test_levels_and_rewrite_prompts_follow_the_order_of_the_text(context, monkeypatch):
    text = "\n\n".join(f"Chapter {i:02d} begins here. {ORIGINAL} {REVISED}" * 3 for i in range(14))
    await call("ingest_context", context, file_id="notes", text=text)
    chunks = context["compressor"].chunks
    # Node IDs are in alphabetical order after a restart.
    monkeypatch.setattr(context["compressor"], "chunks", dict(sorted(chunks.items())))

    levels = (await call("get_multi_level_skeleton", context, doc_id="notes"))["levels"]
    prompt = await call("generate_rewrite_prompt", context, doc_id="notes")
    for found in (levels["full"]["text"], prompt["user_prompt"]):
        positions = [found.index(f"Chapter {i:02d}") for i in range(14)]
        assert positions == sorted(positions)


@pytest.mark.asyncio
async def test_a_rewrite_prompt_needs_an_existing_document(context):
    for arguments in ({"doc_id": "missing"}, {}):
        with pytest.raises(Exception, match="not found|requires"):
            await route_tool_call("generate_rewrite_prompt", arguments, context)


@pytest.mark.asyncio
async def test_versions_are_numbered_and_measured(context):
    path = context["source"] / "notes.txt"
    arguments = {"file_id": "versions", "file_path": str(path)}
    for number, text in enumerate([ORIGINAL, REVISED + " é"], start=1):
        path.write_text(text)
        assert (await call("ingest_context", context, text=text, **arguments))["version"] == number

    versions = (await call("get_version_history", context, doc_id="versions"))["versions"]
    assert [version["size_bytes"] for version in versions] == [len(ORIGINAL), len(REVISED) + 3]
    await route_tool_call("diff_reingest", {"file_id": "versions", "text": ORIGINAL}, context)
    versions = (await call("get_version_history", context, doc_id="versions"))["versions"]
    assert versions[-1]["compression_stats"]["total_tokens"] > 0


@pytest.mark.asyncio
async def test_a_feed_continues_after_a_document_that_fails(context, monkeypatch):
    compressor = context["compressor"]
    ingest = compressor.ingest_file_async

    async def failing(text, file_id, *args, **kwargs):
        if "three times" in text:
            raise ValueError(f"Document '{file_id}' is not valid")
        return await ingest(text, file_id, *args, **kwargs)

    monkeypatch.setattr(compressor, "ingest_file_async", failing)
    pages = [
        {"url": f"https://example.com/{i}", "content": text}
        for i, text in enumerate([ORIGINAL, REVISED])
    ]
    feed = {"name": "partial-feed", "connector_type": "web", "config": {"pages": pages}}
    await route_tool_call("create_connector_feed", feed, context)

    arguments = {"name": "partial-feed", "workspace_id": "acme"}
    result = json.loads(await route_tool_call("sync_connector_feed", arguments, context))
    assert (result["status"], result["ingested_documents"]) == ("partial", 1)
    failed, ingested = result["results"]
    assert failed["error"] == f"Document '{failed['file_id']}' is not valid"
    assert ingested["success"]
