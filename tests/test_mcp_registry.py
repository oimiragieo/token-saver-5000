import json
import re
from importlib import import_module
from unittest.mock import AsyncMock, patch

import pytest

from src.handlers import mcp_core
from src.handlers.mcp_core.registry import (
    _HANDLER_SPECS,
    REGISTERED_TOOLS,
    get_registered_tool,
    RegisteredTool,
    _build_registry,
)
from src.provider_profiles import get_provider_profile


def test_registry_is_the_schema_and_handler_join():
    entries = mcp_core.registered_tools("full")
    assert entries
    assert len(entries) == len({entry.name for entry in entries})
    assert all(isinstance(entry, RegisteredTool) for entry in entries)
    assert [entry.name for entry in entries] == sorted(entry.name for entry in entries)
    assert {entry.name for entry in entries} == {tool.name for tool in mcp_core.setup_mcp_tools()}
    assert all(callable(entry.handler) for entry in entries)


def test_setup_is_a_projection_of_registry_and_profiles_are_unchanged():
    full = mcp_core.setup_mcp_tools("full")
    core = mcp_core.setup_mcp_tools("core_stable")
    assert full == [entry.schema for entry in REGISTERED_TOOLS]
    assert core == [entry.schema for entry in mcp_core.registered_tools("core_stable")]
    assert {entry.name for entry in mcp_core.registered_tools("core_stable")} == {
        "ingest_context",
        "read_skeleton",
        "search_semantic",
        "modulate_region",
        "get_stats",
        "list_documents",
        "delete_document",
    }


def test_execution_metadata_has_typed_policy_homes_and_independent_flags():
    for entry in REGISTERED_TOOLS:
        assert entry.timeout is None or isinstance(entry.timeout, float)
        assert isinstance(entry.deps, tuple)
        assert entry.fixture_id
        assert entry.test_policy
        assert isinstance(entry.fixture_id, str)
        assert isinstance(entry.test_policy, str)
        for flag in (
            entry.read_only,
            entry.mutates_state,
            entry.destructive,
            entry.idempotent,
            entry.open_world,
            entry.experimental,
            entry.requires_model,
            entry.requires_context,
            entry.requires_auth,
        ):
            assert isinstance(flag, bool)
        assert not (entry.read_only and entry.destructive)


def test_every_handler_proxy_resolves_to_a_real_module_attribute():
    missing = []
    for entry in REGISTERED_TOOLS:
        module = import_module(entry.handler.__module__)
        if not hasattr(module, entry.handler.__name__):
            missing.append(f"{entry.name}:{entry.handler.__module__}.{entry.handler.__name__}")
    assert missing == []


def test_registry_build_rejects_an_unresolved_handler(monkeypatch):
    module, _ = _HANDLER_SPECS["ingest_context"]
    monkeypatch.setitem(
        _HANDLER_SPECS,
        "ingest_context",
        (module, "handle_missing_for_registry_test"),
    )

    with pytest.raises(
        RuntimeError,
        match="ingest_context:src.handlers.compression_handlers.handle_missing_for_registry_test",
    ):
        _build_registry()


@pytest.mark.asyncio
async def test_registry_handler_proxy_observes_runtime_handler_patches():
    """The registry looks up handlers at each call, so a patched handler is used."""
    with patch(
        "src.handlers.compression_handlers.handle_ingest",
        new_callable=AsyncMock,
        return_value="patched",
    ) as handler:
        result = await mcp_core.route_tool_call(
            "ingest_context", {"text": "x"}, {"compressor": object()}
        )
    handler.assert_awaited_once()
    assert result == "patched"


@pytest.mark.asyncio
async def test_get_multi_level_skeleton_routes_to_the_live_handler():
    context = {"compressor": object()}
    with patch(
        "src.handlers.compression_handlers.handle_multi_level_skeleton",
        new_callable=AsyncMock,
        return_value="skeleton",
    ) as handler:
        result = await mcp_core.route_tool_call(
            "get_multi_level_skeleton", {"doc_id": "fixture"}, context
        )
    handler.assert_awaited_once_with(context, {"doc_id": "fixture"})
    assert result == "skeleton"


def test_registry_build_rejects_non_coroutine_handler(monkeypatch):
    module, _ = _HANDLER_SPECS["ingest_context"]
    monkeypatch.setattr(
        module, "_dummy_sync_handler_for_test", lambda ctx, args: "sync", raising=False
    )
    monkeypatch.setitem(
        _HANDLER_SPECS,
        "ingest_context",
        (module, "_dummy_sync_handler_for_test"),
    )

    with pytest.raises(
        TypeError,
        match="ingest_context:src.handlers.compression_handlers._dummy_sync_handler_for_test",
    ):
        _build_registry()


def test_registered_tool_rejects_non_callable_handler():
    first_tool = REGISTERED_TOOLS[0]
    with pytest.raises(TypeError, match="RegisteredTool.handler must be callable"):
        RegisteredTool(
            schema=first_tool.schema,
            handler="not_a_callable",  # type: ignore[arg-type]
            fixture_id="test_fix",
            test_policy="test_pol",
        )


def test_registered_tool_rejects_non_coroutine_handler():
    first_tool = REGISTERED_TOOLS[0]
    with pytest.raises(TypeError, match="RegisteredTool.handler must be a coroutine function"):
        RegisteredTool(
            schema=first_tool.schema,
            handler=lambda ctx, args: "sync_return",  # type: ignore[arg-type]
            fixture_id="test_fix",
            test_policy="test_pol",
        )


def test_every_tool_states_whether_it_changes_data():
    unclear = [tool.name for tool in REGISTERED_TOOLS if tool.read_only == tool.mutates_state]
    assert unclear == []


def test_clients_receive_the_effects_of_every_tool():
    tools = {tool.name: tool.annotations for tool in mcp_core.setup_mcp_tools("full")}

    assert {name for name, hints in tools.items() if hints.destructiveHint} == {
        "afm_clear_history",
        "afm_import_history",
        "delete_document",
        "delete_memory",
        "invalidate_fact",
    }
    for entry in REGISTERED_TOOLS:
        assert tools[entry.name].readOnlyHint is entry.read_only
        assert tools[entry.name].openWorldHint is entry.open_world


def test_models_named_in_tool_descriptions_have_a_profile():
    unknown = set()
    for entry in mcp_core.registered_tools("full"):
        text = json.dumps([entry.schema.description, entry.schema.inputSchema])
        for model in re.findall(r"\b(?:claude|gpt|gemini|deepseek|grok)-[\w.-]*\w", text):
            try:
                get_provider_profile(model)
            except ValueError:
                unknown.add((entry.name, model))
    assert unknown == set()


def test_effect_lists_contain_only_registered_tools():
    from src.handlers.mcp_core import tool_effects

    names = {tool.name for tool in REGISTERED_TOOLS}
    for effect in ("_DESTRUCTIVE", "_MUTATING", "_READ_ONLY", "_IDEMPOTENT", "_OPEN_WORLD"):
        assert getattr(tool_effects, f"{effect}_NAMES") - names == set()


def test_clearing_the_history_is_marked_as_destructive():
    assert get_registered_tool("afm_clear_history").destructive
