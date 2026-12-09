"""ACE context storage with per-account LRU eviction semantics."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import MutableMapping
from typing import Any

from src.account_registry import AccountMapping
from src.constants import MAX_ACE_CONTEXTS
from src.structured_logging import get_logger

logger = get_logger("semantic-modulator")


class _LRUContextStore(OrderedDict):
    """Per-account LRU OrderedDict with bounded eviction."""

    def __init__(self, max_contexts: int = MAX_ACE_CONTEXTS):
        super().__init__()
        self.max_contexts = max_contexts

    def __setitem__(self, key, value):
        if key in self:
            super().move_to_end(key)

        super().__setitem__(key, value)

        if self.max_contexts > 0 and len(self) > self.max_contexts:
            oldest_key = next(iter(self))
            del self[oldest_key]
            logger.info(
                "ace_context_evicted", evicted_context=oldest_key, max_contexts=self.max_contexts
            )

    def __getitem__(self, key):
        value = super().__getitem__(key)
        super().move_to_end(key)
        return value


class ACEContextManager(MutableMapping):
    """Account-isolated LRU-enabled ACE context storage with automatic eviction."""

    def __init__(self, max_contexts: int = MAX_ACE_CONTEXTS):
        self.max_contexts = max_contexts
        self._stores: AccountMapping = AccountMapping(
            lambda: _LRUContextStore(max_contexts=self.max_contexts)
        )
        logger.info(
            "ace_context_manager_initialized",
            max_contexts=max_contexts if max_contexts > 0 else "unlimited",
        )

    def __setitem__(self, key, value):
        self._stores[key] = value

    def __getitem__(self, key):
        return self._stores[key]

    def __delitem__(self, key):
        del self._stores[key]

    def __contains__(self, key):
        return key in self._stores

    def __iter__(self):
        return iter(self._stores)

    def __len__(self):
        return len(self._stores)

    def get_stats(self) -> dict[str, Any]:
        keys = list(self._stores.keys())
        count = len(keys)
        return {
            "total_contexts": count,
            "max_contexts_limit": self.max_contexts if self.max_contexts > 0 else "unlimited",
            "context_ids": keys,
            "approaching_limit": (
                count / self.max_contexts > 0.9 if self.max_contexts > 0 else False
            ),
        }
