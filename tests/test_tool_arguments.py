"""Values that JSON allows, but that cannot be stored or used in a calculation."""

import asyncio
import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from src.server import SemanticModulatorServer
from src.session_journal import SessionJournal
from src.validation_hooks import clean_arguments

HALF_EMOJI = json.loads('"Deploy it \\ud83d"')


def test_text_is_valid_after_cleaning():
    arguments = {
        "text": HALF_EMOJI,
        "items": [{HALF_EMOJI: [HALF_EMOJI]}, 1, None, True, 0.5],
        "pair": "\ud83d\ude42 end \udc00",
        "valid": "Größe 🙂",
        "file": "\ufeff# Title \ufeff",
    }
    cleaned, errors = clean_arguments(arguments)
    assert errors == []
    assert cleaned == {
        "text": "Deploy it \ufffd",
        "items": [{"Deploy it \ufffd": ["Deploy it \ufffd"]}, 1, None, True, 0.5],
        "pair": "🙂 end \ufffd",
        "valid": "Größe 🙂",
        "file": "# Title \ufeff",
    }


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 2**64, -(10**400)])
def test_numbers_that_cannot_be_used_are_reported(value):
    for argument in (value, [1, {"a": [value]}]):
        _, errors = clean_arguments({"limit": argument, "count": 2**63})
        assert len(errors) == 1
        assert errors[0].startswith("limit ")


def test_deeply_nested_values_are_reported():
    nested: list = []
    for _ in range(100_000):
        nested = [nested]
    assert clean_arguments({"metadata": nested})[1] == ["metadata is nested too deeply"]


@pytest.fixture
def call(tmp_path, monkeypatch):
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    context = SemanticModulatorServer()._build_context()
    from src.handlers.mcp_core import route_tool_call

    return lambda name, **arguments: asyncio.run(route_tool_call(name, arguments, context))


def test_a_cut_message_does_not_make_the_conversation_unusable(call):
    call("afm_add_message", session_id="chat", role="user", content=HALF_EMOJI)
    result = call("afm_build_context", session_id="chat", current_query="deploy", budget_tokens=500)
    assert "Deploy it \ufffd" in result


def test_a_huge_number_does_not_make_the_budget_unusable(call):
    refused = json.loads(call("check_budget", session_id="s", record_tokens=10**400))
    assert refused["validation_errors"] == [
        "record_tokens contains a number with more than 64 bits"
    ]
    assert "validation_errors" not in call("check_budget", session_id="s", record_tokens=5)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("prune_by_relevance", {"doc_id": "a", "query": "text", "keep_ratio": 1e308}),
        ("generate_rewrite_prompt", {"text": "Some text", "target_ratio": 1.5}),
        ("run_experiment", {"dataset_name": "a", "skeleton_ratio": 0}),
        ("run_experiment", {"dataset_name": "a", "similarity_threshold": -1}),
    ],
)
def test_ratios_outside_their_range_are_refused(tool, arguments, tmp_path, monkeypatch):
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path))

    async def run():
        server = SemanticModulatorServer().server
        async with create_connected_server_and_client_session(server) as client:
            return await client.call_tool(tool, arguments)

    result = asyncio.run(run())
    assert result.isError
    assert "Input validation error" in result.content[0].text


def test_a_session_id_can_be_longer_than_a_file_name(tmp_path):
    for session_id in ("x" * 300, "y" * 240, "short"):
        journal = SessionJournal(session_id, storage_dir=tmp_path)
        journal.write_event("savings", {"file_id": session_id[:5], "original_tokens": 1})
        journal.close()
    assert len(list(tmp_path.glob("*.db"))) == 3
    assert (tmp_path / "short.db").exists()
    again = SessionJournal("x" * 300, storage_dir=tmp_path)
    assert again.event_count() == 1
    again.close()
