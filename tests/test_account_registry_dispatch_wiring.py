"""End-to-end dispatch wiring tests for per-account registry isolation (DE-C6)."""

from __future__ import annotations

import json
import pytest

from src.account_registry import registry_account
from src.connector_registry import ConnectorRegistry
from src.dataset_registry import DatasetRegistry
from src.handlers import token_optimization_handlers as toh
from src.handlers.mcp_core import route_tool_call
from src.prompt_registry import PromptRegistry


@pytest.mark.asyncio
async def test_route_tool_call_connector_and_prompt_spam_does_not_evict_other_account():
    connector_registry = ConnectorRegistry(max_feeds=2)
    prompt_registry = PromptRegistry(seed_defaults=False, max_templates=2)
    web_config = {"pages": [{"url": "https://example.test", "content": "hello"}]}

    ctx_a = {
        "_registry_account": "acct-a",
        "connector_registry": connector_registry,
        "prompt_registry": prompt_registry,
    }
    ctx_b = {
        "_registry_account": "acct-b",
        "connector_registry": connector_registry,
        "prompt_registry": prompt_registry,
    }

    await route_tool_call(
        "create_connector_feed",
        {"name": "bob-feed", "connector_type": "web", "config": web_config},
        ctx_b,
    )
    await route_tool_call(
        "create_prompt_template",
        {
            "name": "bob-tpl",
            "description": "Bob template",
            "system_prompt": "Bob system",
            "user_prompt_template": "Bob {q}",
            "variables": ["q"],
        },
        ctx_b,
    )

    for i in range(5):
        await route_tool_call(
            "create_connector_feed",
            {"name": f"a-feed-{i}", "connector_type": "web", "config": web_config},
            ctx_a,
        )
        await route_tool_call(
            "create_prompt_template",
            {
                "name": f"a-tpl-{i}",
                "description": f"A {i}",
                "system_prompt": f"Sys {i}",
                "user_prompt_template": "A {q}",
                "variables": ["q"],
            },
            ctx_a,
        )

    bob_feeds = json.loads(await route_tool_call("list_connector_feeds", {}, ctx_b))
    assert [f["name"] for f in bob_feeds["feeds"]] == ["bob-feed"]

    bob_templates = json.loads(await route_tool_call("list_prompt_templates", {}, ctx_b))
    assert [t["name"] for t in bob_templates["templates"]] == ["bob-tpl"]

    alice_feeds = json.loads(await route_tool_call("list_connector_feeds", {}, ctx_a))
    assert {f["name"] for f in alice_feeds["feeds"]} == {"a-feed-3", "a-feed-4"}

    alice_templates = json.loads(await route_tool_call("list_prompt_templates", {}, ctx_a))
    assert {t["name"] for t in alice_templates["templates"]} == {"a-tpl-3", "a-tpl-4"}


@pytest.mark.asyncio
async def test_route_tool_call_invalid_prompt_update_and_deploy_consume_zero_capacity():
    prompt_registry = PromptRegistry(seed_defaults=True, max_templates=2)
    default_name = prompt_registry.list_templates()[0]["name"]
    ctx_a = {"_registry_account": "acct-a", "prompt_registry": prompt_registry}

    with pytest.raises(ValueError, match="At least one field must change"):
        await route_tool_call("update_prompt_template", {"name": default_name}, ctx_a)

    with pytest.raises(ValueError, match="Version 999 does not exist"):
        await route_tool_call(
            "deploy_prompt_version",
            {"name": default_name, "deployment_label": "production", "version": 999},
            ctx_a,
        )

    token = registry_account.set("acct-a")
    try:
        assert len(prompt_registry._templates) == 0
    finally:
        registry_account.reset(token)

    # Full per-account capacity remains available after invalid calls.
    for i in range(2):
        await route_tool_call(
            "create_prompt_template",
            {
                "name": f"custom-{i}",
                "description": f"desc {i}",
                "system_prompt": f"sys {i}",
                "user_prompt_template": "hi {x}",
                "variables": ["x"],
            },
            ctx_a,
        )
    token = registry_account.set("acct-a")
    try:
        assert set(prompt_registry._templates) == {"custom-0", "custom-1"}
    finally:
        registry_account.reset(token)


@pytest.mark.asyncio
async def test_route_tool_call_isolates_savings_trackers_and_dataset_registry(
    monkeypatch, tmp_path
):
    import src.session_journal as sj

    monkeypatch.setattr(sj, "default_journal_dir", lambda: tmp_path)
    dataset_registry = DatasetRegistry(seed_defaults=False, max_datasets=2)
    session_id = "shared-dispatch-session"

    ctx_a = {"_registry_account": "tenant-a", "dataset_registry": dataset_registry}
    ctx_b = {"_registry_account": "tenant-b", "dataset_registry": dataset_registry}

    raw_cli = "\n".join(f"PASSED tests/test_mod_{i}.py::test_ok" for i in range(40))
    try:
        await route_tool_call(
            "filter_cli_output",
            {"text": raw_cli, "command_hint": "pytest", "session_id": session_id},
            ctx_a,
        )
        report_a = json.loads(
            await route_tool_call("get_savings_report", {"session_id": session_id}, ctx_a)
        )
        report_b = json.loads(
            await route_tool_call("get_savings_report", {"session_id": session_id}, ctx_b)
        )

        assert report_a["total_operations"] >= 1
        assert report_a["total_tokens_saved"] > 0
        assert report_b["total_operations"] == 0
        assert report_b["total_tokens_saved"] == 0

        # Clearing B's in-memory tracker forces reload from SessionJournal; A's DB must not leak.
        token_b = registry_account.set("tenant-b")
        try:
            toh._savings_trackers.pop(session_id, None)
        finally:
            registry_account.reset(token_b)
        report_b_reloaded = json.loads(
            await route_tool_call("get_savings_report", {"session_id": session_id}, ctx_b)
        )
        assert report_b_reloaded["total_operations"] == 0
        assert report_b_reloaded["total_tokens_saved"] == 0

        case = {
            "case_id": "c1",
            "name": "Case 1",
            "text": "Stable prefixes enable prompt cache hits across requests. " * 4,
            "min_compression_ratio": 1.0,
            "min_token_savings_pct": 0.0,
        }
        await route_tool_call(
            "create_dataset",
            {"name": "shared-ds", "description": "Tenant A dataset", "cases": [case]},
            ctx_a,
        )
        listed_b = json.loads(await route_tool_call("list_datasets", {}, ctx_b))
        assert listed_b["datasets"] == []

        await route_tool_call(
            "create_dataset",
            {"name": "shared-ds", "description": "Tenant B dataset", "cases": [case]},
            ctx_b,
        )
        listed_a = json.loads(await route_tool_call("list_datasets", {}, ctx_a))
        listed_b_after = json.loads(await route_tool_call("list_datasets", {}, ctx_b))
        assert listed_a["datasets"][0]["description"] == "Tenant A dataset"
        assert listed_b_after["datasets"][0]["description"] == "Tenant B dataset"
    finally:
        for acct in ("tenant-a", "tenant-b"):
            tok = registry_account.set(acct)
            try:
                toh._savings_trackers.pop(session_id, None)
            finally:
                registry_account.reset(tok)


@pytest.mark.asyncio
async def test_route_tool_call_resets_registry_account_contextvar_on_success_and_error():
    connector_registry = ConnectorRegistry(max_feeds=2)
    assert registry_account.get() is None

    await route_tool_call(
        "list_connector_feeds",
        {},
        {"_registry_account": "inner-ok", "connector_registry": connector_registry},
    )
    assert registry_account.get() is None

    outer_token = registry_account.set("outer-acct")
    try:
        with pytest.raises(ValueError, match="Unknown connector feed"):
            await route_tool_call(
                "get_connector_feed",
                {"name": "missing-feed"},
                {"_registry_account": "inner-err", "connector_registry": connector_registry},
            )
        assert registry_account.get() == "outer-acct"
    finally:
        registry_account.reset(outer_token)

    assert registry_account.get() is None
