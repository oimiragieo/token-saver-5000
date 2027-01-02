"""Tools for the history of facts, and filters of the timeline."""

import json

import pytest

from src.identity_scope import compose_scoped_file_id


@pytest.mark.asyncio
async def test_temporal_handlers_round_trip(handler_context, sample_text_short):
    from src.handlers.compression_handlers import (
        handle_ingest,
        handle_read_skeleton,
        handle_search_semantic,
    )
    from src.handlers.temporal_handlers import (
        handle_get_context_block,
        handle_invalidate_fact,
        handle_list_fact_history,
        handle_search_timeline,
    )

    await handle_ingest(handler_context, {"text": sample_text_short, "file_id": "temporal_doc"})

    facts_before = json.loads(
        await handle_list_fact_history(handler_context, {"file_id": "temporal_doc"})
    )
    fact_id = facts_before["facts"][0]["fact_id"]

    invalidated = json.loads(
        await handle_invalidate_fact(
            handler_context,
            {"fact_id": fact_id, "reason": "superseded by updated knowledge"},
        )
    )
    facts_after = json.loads(
        await handle_list_fact_history(
            handler_context,
            {"file_id": "temporal_doc", "include_invalidated": False},
        )
    )
    context_block = json.loads(
        await handle_get_context_block(handler_context, {"file_id": "temporal_doc"})
    )
    skeleton = json.loads(
        await handle_read_skeleton(handler_context, {"file_id": "temporal_doc", "node_map": True})
    )
    search = json.loads(
        await handle_search_semantic(
            handler_context,
            {"query": "machine learning", "file_id": "temporal_doc"},
        )
    )
    timeline = json.loads(
        await handle_search_timeline(handler_context, {"file_id": "temporal_doc"})
    )

    assert invalidated["status"] == "success"
    assert all(item["fact_id"] != fact_id for item in facts_after["facts"])
    assert context_block["context_block"]["active_fact_count"] == len(facts_after["facts"])
    assert fact_id not in skeleton["node_map"]
    assert all(result["node_id"] != fact_id for result in search["results"])
    assert timeline["total_events"] > 0


@pytest.mark.asyncio
async def test_temporal_handlers_include_invalidated_when_requested(
    handler_context, sample_text_short
):
    from src.handlers.compression_handlers import handle_ingest, handle_read_skeleton
    from src.handlers.temporal_handlers import handle_invalidate_fact, handle_list_fact_history

    await handle_ingest(handler_context, {"text": sample_text_short, "file_id": "temporal_doc_2"})
    facts_before = json.loads(
        await handle_list_fact_history(handler_context, {"file_id": "temporal_doc_2"})
    )
    fact_id = facts_before["facts"][0]["fact_id"]
    await handle_invalidate_fact(
        handler_context,
        {"fact_id": fact_id, "reason": "historical only"},
    )

    skeleton = json.loads(
        await handle_read_skeleton(
            handler_context,
            {"file_id": "temporal_doc_2", "include_invalidated": True, "node_map": True},
        )
    )

    assert fact_id in skeleton["node_map"]


@pytest.mark.asyncio
async def test_tools_do_not_return_a_text_from_after_the_time_as_of(handler_context):
    from src.handlers.mcp_core import route_tool_call

    async def call(tool, **arguments):
        return json.loads(await route_tool_call(tool, arguments, handler_context))

    await call("ingest_context", file_id="office", text="The office of the company is in Berlin.")
    graph = handler_context["compressor"]._temporal_graph
    berlin = graph.list_fact_history(doc_id="office")
    for version in graph._fact_history["office_n0"]:
        version.observed_at -= 1000
    await call("ingest_context", file_id="office", text="The office of the company is in Paris.")
    as_of = str(berlin[0]["observed_at_unix"] - 500)

    search = await call("search_semantic", query="Where is the office?", as_of=as_of)
    skeleton = await call("read_skeleton", file_id="office", as_of=as_of, selection_mode="baseline")
    block = (await call("get_context_block", file_id="office", as_of=as_of))["context_block"]

    assert search["results"] == []
    assert "Paris" not in skeleton["skeleton_text"]
    guided = await call(
        "read_skeleton", file_id="office", as_of=as_of, query="office", cache_stable_prefix=True
    )
    assert guided["cache_stable_prefix"] and "Paris" not in guided["cache_stable_prefix"]
    assert [fact["content"] for fact in block["active_facts"]] == [berlin[0]["content"]]
    assert "Paris" not in json.dumps(block)
    now = await call("search_semantic", query="Where is the office?")
    assert "Paris" in now["results"][0]["summary"]


@pytest.mark.asyncio
async def test_timeline_filters_apply_to_access_and_replay_events():
    from types import SimpleNamespace
    from src.compression_replay import CompressionReplayLog
    from src.context_decay import AccessTracker
    from src.handlers.temporal_handlers import handle_search_timeline
    from src.temporal_graph import TemporalGraph

    tracker = AccessTracker()
    replay = CompressionReplayLog()
    tracker.record_access("notes", timestamp=100)
    replay.record("notes", "text", 20, 10, 2, 0.8, timestamp=200)
    context = {
        "compressor": SimpleNamespace(
            _temporal_graph=TemporalGraph(), _access_tracker=tracker, _compression_replay=replay
        )
    }

    async def types(**kwargs):
        response = json.loads(await handle_search_timeline(context, kwargs))
        return [e["event_type"] for e in response["events"]]

    assert await types(until="1970-01-01T00:02:30Z") == ["access"]
    assert await types(since="150") == ["compression_record"]
    assert await types(event_types=["compression_record"]) == ["compression_record"]
    assert await types(fact_id="notes_n0") == []
    assert await types(query="notes_n0") == []


@pytest.mark.asyncio
async def test_timeline_without_a_scope_contains_only_events_without_a_scope(handler_context):
    from src.handlers.mcp_core import route_tool_call

    scope = {"workspace_id": "timeline-team"}
    document = {"file_id": "notes", "text": "The service restarts after a failure."}
    for fields in ({}, scope):
        await route_tool_call("ingest_context", {**document, **fields}, handler_context)
    timeline = handler_context["compressor"]._temporal_graph
    timeline.record_event("note", summary="Event without a document")

    async def documents(**arguments):
        response = await route_tool_call("search_timeline", arguments, handler_context)
        return {event["doc_id"] for event in json.loads(response)["events"]}

    assert await documents() == {"notes", None}
    assert await documents(**scope) == {compose_scoped_file_id("notes", **scope)}
    assert await documents(workspace_id="other-team") == set()
