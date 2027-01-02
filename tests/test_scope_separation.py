"""The data that a tool stores with scope fields is not visible from another scope."""

import json
from pathlib import Path

import pytest

from src.dataset_registry import DatasetRegistry
from src.handlers.mcp_core import route_tool_call
from src.prompt_registry import PromptRegistry
from src.semantic_modulator.app.ace_context_manager import ACEContextManager

SCOPE = {"workspace_id": "first"}
OTHER_SCOPES = [{}, {"workspace_id": "second"}, {"workspace_id": "first", "user_id": "ana"}]


@pytest.fixture
def call(handler_context, monkeypatch, tmp_path):
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path))
    handler_context["ace_contexts"] = ACEContextManager()
    PromptRegistry.reset_singleton()
    DatasetRegistry.reset_singleton()

    async def call_tool(tool, /, **arguments):
        return json.loads(await route_tool_call(tool, arguments, handler_context))

    yield call_tool
    PromptRegistry.reset_singleton()
    DatasetRegistry.reset_singleton()


@pytest.mark.asyncio
@pytest.mark.parametrize("other", OTHER_SCOPES, ids=["none", "workspace", "user"])
async def test_prompt_templates(call, other):
    template = {"description": "Test", "system_prompt": "Be exact.", "user_prompt_template": "Go."}
    await call("create_prompt_template", name="review", **template, **SCOPE)

    with pytest.raises(ValueError, match="Unknown prompt template 'review'"):
        await call("get_prompt_template", name="review", **other)
    await call(
        "create_prompt_template", name="review", **template | {"system_prompt": "No."}, **other
    )
    own = await call("get_prompt_template", name="review", **SCOPE)
    assert own["resolved_version"]["system_prompt"] == "Be exact."


@pytest.mark.asyncio
async def test_a_changed_default_template_stays_in_its_scope(call):
    name = PromptRegistry.get_registry().list_templates()[0]["name"]
    await call("update_prompt_template", name=name, system_prompt="Changed.", **SCOPE)

    for other in OTHER_SCOPES:
        template = await call("get_prompt_template", name=name, **other)
        assert template["resolved_version"]["system_prompt"] != "Changed."
    assert len((await call("list_prompt_templates", **SCOPE))["templates"]) == len(
        (await call("list_prompt_templates"))["templates"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("other", OTHER_SCOPES, ids=["none", "workspace", "user"])
async def test_datasets(call, other):
    case = {"case_id": "one", "name": "one", "text": "The service restarts.", "query": "restart"}
    case |= {"min_compression_ratio": 1.0, "min_token_savings_pct": 0.0}
    await call("create_dataset", name="cases", description="Test", cases=[case], **SCOPE)

    assert "cases" in {item["name"] for item in (await call("list_datasets", **SCOPE))["datasets"]}
    visible = {item["name"] for item in (await call("list_datasets", **other))["datasets"]}
    assert visible == {"benchmark-corpus"}


@pytest.mark.asyncio
@pytest.mark.parametrize("other", OTHER_SCOPES, ids=["none", "workspace", "user"])
async def test_journals_and_savings(call, other, tmp_path):
    session = {"session_id": tmp_path.name}  # The trackers are shared by all tests.
    own = SCOPE | session
    await call("filter_cli_output", text="tests/test_a.py::test_b PASSED\n" * 200, **own)
    await call("configure_for_client", model_id="claude-haiku-4.5", **own)

    assert (await call("get_savings_report", **own))["total_operations"] == 1
    journal = await call("recover_session", **own)
    assert (journal["session_id"], journal["event_count"]) == (tmp_path.name, 2)
    assert (await call("get_savings_report", **other, **session))["total_operations"] == 0
    assert (await call("recover_session", **other, **session))["event_count"] == 0


@pytest.mark.asyncio
async def test_a_session_without_other_fields_keeps_its_journal_file(call, tmp_path):
    await call("configure_for_client", model_id="claude-haiku-4.5", session_id="daily")
    await call("configure_for_client", model_id="claude-haiku-4.5", session_id="daily", **SCOPE)

    assert (tmp_path / "sessions" / "daily.db").is_file()
    assert len(list((tmp_path / "sessions" / "scopes").glob("*/daily.db"))) == 1


@pytest.mark.asyncio
async def test_settings_without_a_scope_apply_until_the_scope_has_its_own(call, tmp_path):
    session = {"session_id": tmp_path.name}  # The settings are shared by all tests.

    async def profile(**scope):
        result = await call("get_compression_profile", **scope, **session)
        return result["active_profile"]["name"]

    await call("set_compression_profile", profile_name="detailed", **session)
    assert await profile(**SCOPE) == "detailed"
    await call("set_compression_profile", profile_name="minimal", **SCOPE, **session)
    assert await profile(**SCOPE) == "minimal"
    assert await profile() == await profile(workspace_id="second") == "detailed"


@pytest.mark.asyncio
@pytest.mark.parametrize("other", OTHER_SCOPES, ids=["none", "workspace", "user"])
async def test_playbooks(call, other):
    insight = [{"bullet_type": "strategy", "text": "Restart the service first."}]
    await call("ace_curate", context_id="operations", insights=insight, **SCOPE)

    async def playbook(**scope):
        return json.dumps(await call("ace_get_playbook", context_id="operations", **scope))

    assert "Restart the service first." in await playbook(**SCOPE)
    assert "Restart the service first." not in await playbook(**other)


@pytest.mark.asyncio
async def test_saved_originals_belong_to_one_user(call):
    own = {"workspace_id": "first", "user_id": "ana"}
    saved = await call("filter_cli_output", text="tests/test_a.py::test_b PASSED\n" * 200, **own)

    assert len((await call("list_tee_entries", **own))["entries"]) == 1
    for other in ({"workspace_id": "first"}, {"workspace_id": "first", "user_id": "ben"}):
        assert (await call("list_tee_entries", **other))["entries"] == []
        original = await call("get_original_output", entry_id=saved["entry_id"], **other)
        assert original["status"] == "error"
        hidden = await call("manage_context", disable=[saved["tool_key"]], **other)
        assert hidden["status"] == "error"
    hidden = await call("manage_context", disable=[saved["tool_key"]], **own)
    assert hidden["status"] == "success"


@pytest.mark.asyncio
async def test_experiment_identifiers_do_not_count_the_runs_of_other_scopes(call):
    first = await call("run_experiment", dataset_name="benchmark-corpus", **SCOPE)
    second = await call("run_experiment", dataset_name="benchmark-corpus", workspace_id="second")

    identifiers = {run["run"]["run_id"].removeprefix("exp_") for run in (first, second)}
    assert len(identifiers) == 2
    assert all(len(identifier) == 12 for identifier in identifiers)


@pytest.mark.asyncio
async def test_totals_without_a_scope_contain_only_documents_without_a_scope(handler_context):
    async def stats(**scope):
        return await route_tool_call("get_stats", scope, handler_context)

    document = {"file_id": "notes", "text": "The service restarts after a failure."}
    await route_tool_call("ingest_context", {**document, **SCOPE}, handler_context)

    assert "Total files ingested: 0" in await stats()
    assert "Total files ingested: 1" in await stats(**SCOPE)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [{}, {"workspace_id": "second"}], ids=["none", "workspace"])
async def test_a_file_name_cannot_name_a_document_of_another_scope(
    handler_context, tmp_path, monkeypatch, scope
):
    from src.identity_scope import compose_scoped_file_id
    from src.path_validator import PathValidator

    context = {**handler_context, "path_validator": PathValidator([str(tmp_path)])}
    document = {"file_id": "main.py", "text": "The original service restarts after a failure."}
    await route_tool_call("ingest_context", {**document, **SCOPE}, context)
    names = (compose_scoped_file_id("main.py", **SCOPE), "scope__init__.py")
    for name in (*names, "other.py"):
        (tmp_path / name).write_text("def replaced():\n    return 'replaced text'\n")

    arguments = {"directory": str(tmp_path), "patterns": ["*.py"], **scope}
    result = json.loads(await route_tool_call("ingest_directory", arguments, context))

    assert [entry["file_id"] for entry in result["results"]] == ["other.py"]
    assert {Path(entry["path"]).name for entry in result["skipped_files"]} == set(names)
    assert all("reserved prefix 'scope__'" in e["error"] for e in result["skipped_files"])
    arguments = {"file_id": "main.py", **SCOPE}
    assert "original service" in await route_tool_call("read_skeleton", arguments, context)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("create_connector_feed", {"name": "scope__w=first__f=feed", "connector_type": "web"}),
        ("ingest_multimodal", {"doc_id": "scope__notes", "text_content": "Text", **SCOPE}),
    ],
)
async def test_names_with_the_reserved_prefix_are_rejected(call, name, arguments):
    if name == "create_connector_feed":
        arguments["config"] = {"pages": [{"url": "https://example.com/a", "content": "Text"}]}
    with pytest.raises(ValueError, match="reserved prefix 'scope__'"):
        result = await call(name, **arguments)
        if "validation_errors" in result:
            raise ValueError(json.dumps(result["validation_errors"]))
