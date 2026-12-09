"""Account namespaces cover registries, immutable defaults and cache diagnostics."""

from contextlib import contextmanager
import pytest
from src.account_registry import AccountMapping, registry_account
from src.bounded_registry import BoundedDict
from src.connector_registry import ConnectorRegistry
from src.constants import MAX_CONNECTOR_FEEDS, MAX_DATASETS, MAX_PROMPT_TEMPLATES
from src.dataset_registry import DatasetRegistry
from src.prompt_cache_middleware import PromptCacheMiddleware
from src.prompt_registry import PromptRegistry


@contextmanager
def account(owner):
    token = registry_account.set(owner)
    try:
        yield
    finally:
        registry_account.reset(token)


def test_account_mapping_two_level_bounds_and_lru_over_idle_accounts():
    mapping = AccountMapping(lambda: BoundedDict(2), max_accounts=2)

    with account("alice"):
        mapping["a1"] = 1
        mapping["a2"] = 2
        mapping["a3"] = 3  # Evicts alice's oldest ("a1") only

    with account("bob"):
        mapping["b1"] = 10
        mapping["b2"] = 20

    # Bob was never evicted by Alice; reading Alice refreshes Alice's LRU recency.
    with account("alice"):
        assert dict(mapping) == {"a2": 2, "a3": 3}
        assert "a2" in mapping
        stats = mapping.get_stats()
        assert stats["account"] == "alice"
        assert stats["active_accounts"] == 2
        assert stats["max_accounts"] == 2
        assert stats["total"] == 2
        assert stats["max_items"] == 2

    # Unseen-account reads must NOT create buckets or evict active accounts.
    with account("ghost"):
        assert "a2" not in mapping
        assert len(mapping) == 0
        assert list(mapping) == []

    # Writing to a 3rd account evicts the least-recently-used account ("bob").
    with account("carol"):
        mapping["c1"] = 100

    with account("alice"):
        assert dict(mapping) == {"a2": 2, "a3": 3}
    with account("bob"):
        assert dict(mapping) == {}
    with account("carol"):
        assert dict(mapping) == {"c1": 100}


def test_feeds_enforce_per_account_capacity_isolation_and_separate_unowned_namespace():
    registry = ConnectorRegistry()
    config = {"pages": [{"url": "https://example.test"}]}

    registry.create_feed(name="same", connector_type="web", config=config, metadata={"owner": None})
    with account("bob"):
        assert registry.list_feeds() == []
        registry.create_feed(
            name="same", connector_type="web", config=config, metadata={"owner": "bob"}
        )
        registry.create_feed(
            name="bob-keep", connector_type="web", config=config, metadata={"owner": "bob"}
        )

    with account("alice"):
        for i in range(MAX_CONNECTOR_FEEDS + 50):
            registry.create_feed(
                name=f"alice-{i}",
                connector_type="web",
                config=config,
                metadata={"owner": "alice", "index": i},
            )
        alice_feeds = {feed["name"] for feed in registry.list_feeds()}
        assert len(alice_feeds) == MAX_CONNECTOR_FEEDS
        assert "alice-0" not in alice_feeds
        assert f"alice-{MAX_CONNECTOR_FEEDS + 49}" in alice_feeds

    # Unowned and Bob namespaces remain completely intact.
    assert registry.get_feed("same")["metadata"]["owner"] is None
    with account("bob"):
        assert registry.get_feed("same")["metadata"]["owner"] == "bob"
        assert registry.get_feed("bob-keep")["metadata"]["owner"] == "bob"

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


def test_prompts_enforce_per_account_capacity_isolation():
    registry = PromptRegistry()
    default_name = registry.list_templates()[0]["name"]

    with account("bob"):
        registry.update_template(default_name, system_prompt="bob customized default")
        registry.create_template(
            name="bob-custom",
            description="Bob custom",
            system_prompt="bob system",
            user_prompt_template="bob {x}",
            variables=["x"],
        )

    with account("alice"):
        for i in range(MAX_PROMPT_TEMPLATES + 50):
            registry.create_template(
                name=f"alice-tpl-{i}",
                description=f"desc {i}",
                system_prompt=f"sys {i}",
                user_prompt_template="user {x}",
                variables=["x"],
            )
        assert len(registry._templates) == MAX_PROMPT_TEMPLATES
        with pytest.raises(ValueError, match="Unknown prompt template 'alice-tpl-0'"):
            registry.get_template("alice-tpl-0")
        assert (
            registry.get_template(f"alice-tpl-{MAX_PROMPT_TEMPLATES + 49}")["template"]["name"]
            == f"alice-tpl-{MAX_PROMPT_TEMPLATES + 49}"
        )

    with account("bob"):
        assert (
            registry.get_template(default_name)["resolved_version"]["system_prompt"]
            == "bob customized default"
        )
        assert registry.get_template("bob-custom")["template"]["name"] == "bob-custom"


def test_prompt_validation_failures_consume_zero_capacity():
    registry = PromptRegistry()
    default_name = registry.list_templates()[0]["name"]

    with account("alice"):
        with pytest.raises(ValueError, match="At least one field must change"):
            registry.update_template(default_name)
        assert len(registry._templates) == 0

        with pytest.raises(ValueError, match="Version 999 does not exist"):
            registry.deploy_version(default_name, 999, "production")
        assert len(registry._templates) == 0

        # Stable prefix mismatch rejection on a default template with an existing label
        # must also validate before copy-on-write if it fails.
        registry.update_template(default_name, system_prompt="changed system prefix")
        assert len(registry._templates) == 1
        with pytest.raises(ValueError, match="stable prompt prefix"):
            registry.deploy_version(default_name, 2, "production")

    with account("bob"):
        # Unacknowledged prefix change on a default template shouldn't copy-on-write
        # unless deploy actually succeeds; failing update on default consumes 0.
        with pytest.raises(ValueError, match="At least one field must change"):
            registry.update_template(default_name)
        assert len(registry._templates) == 0


def test_datasets_enforce_per_account_capacity_isolation():
    registry = DatasetRegistry(seed_defaults=True)
    case = {
        "case_id": "c1",
        "name": "case 1",
        "text": "Prompt caching works best with stable prefixes. " * 4,
        "min_compression_ratio": 1.0,
        "min_token_savings_pct": 0.0,
    }

    with account("bob"):
        registry.create_dataset(name="shared-ds", description="bob copy", cases=[case])
        registry.create_dataset(name="bob-only", description="bob only", cases=[case])

    with account("alice"):
        registry.create_dataset(name="shared-ds", description="alice copy", cases=[case])
        for i in range(MAX_DATASETS + 5):
            registry.create_dataset(name=f"alice-ds-{i}", description=f"d{i}", cases=[case])
        assert len(registry._datasets) == MAX_DATASETS
        assert registry.get_dataset("benchmark-corpus").name == "benchmark-corpus"
        with pytest.raises(ValueError, match="Unknown dataset 'bob-only'"):
            registry.get_dataset("bob-only")

    with account("bob"):
        assert registry.get_dataset("shared-ds").description == "bob copy"
        assert registry.get_dataset("bob-only").name == "bob-only"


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
