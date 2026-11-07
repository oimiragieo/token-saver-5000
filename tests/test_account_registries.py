"""Account namespaces cover registries, immutable defaults and cache diagnostics."""

from contextlib import contextmanager
import pytest
from src.account_registry import registry_account
from src.connector_registry import ConnectorRegistry
from src.prompt_registry import PromptRegistry
from src.prompt_cache_middleware import PromptCacheMiddleware


@contextmanager
def account(owner):
    token = registry_account.set(owner)
    try:
        yield
    finally:
        registry_account.reset(token)


def test_feeds_use_one_total_capacity_and_separate_unowned_namespace():
    registry = ConnectorRegistry(max_feeds=2)
    config = {"pages": [{"url": "https://example.test"}]}
    registry.create_feed(name="same", connector_type="web", config=config)
    for owner in ("alice", "bob"):
        with account(owner):
            assert registry.list_feeds() == []
            registry.create_feed(
                name="same", connector_type="web", config=config, metadata={"owner": owner}
            )
    assert len(registry._feeds.store) == 2
    assert registry.list_feeds() == []  # unowned oldest entry was evicted
    for owner in ("alice", "bob"):
        with account(owner):
            assert registry.get_feed("same")["metadata"]["owner"] == owner
    with account("other"):
        with pytest.raises(ValueError):
            registry.collect_documents("same")
        with pytest.raises(ValueError):
            registry.mark_synced("same", [])


def test_default_snapshot_is_immutable_even_after_standalone_mutation():
    registry = PromptRegistry()
    name = registry.list_templates()[0]["name"]
    original = registry.get_template(name)["resolved_version"]["system_prompt"]
    registry.update_template(name, system_prompt="unowned mutation")
    with account("alice"):
        assert registry.get_template(name)["resolved_version"]["system_prompt"] == original
        registry.update_template(name, system_prompt="alice secret")
    with account("bob"):
        assert registry.get_template(name)["resolved_version"]["system_prompt"] == original
    with account("alice"):
        assert registry.get_template(name)["resolved_version"]["system_prompt"] == "alice secret"


def test_every_prompt_cache_store_has_an_account_namespace():
    PromptCacheMiddleware.reset()
    stores = (
        "_expectations",
        "_sessions",
        "_prefix_collisions",
        "_deployment_cache_health",
        "_prefix_integrity_history",
        "_cache_creation_history",
    )
    for owner in (None, "alice", "bob"):
        with account(owner):
            for field in stores:
                store = getattr(PromptCacheMiddleware, field)
                assert dict(store) == {}
                store["same"] = {"owner": owner}
    for owner in (None, "alice", "bob"):
        with account(owner):
            for field in stores:
                assert getattr(PromptCacheMiddleware, field)["same"] == {"owner": owner}
    PromptCacheMiddleware.reset()
