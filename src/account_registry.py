"""Account namespaces for in-memory engine records; authentication owns the context."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, MutableMapping
from contextvars import ContextVar
from threading import RLock
from typing import Any

registry_account = ContextVar("registry_account", default=None)


class AccountMapping(MutableMapping):
    """Two-level per-account bounded store with LRU eviction over idle accounts."""

    def __init__(
        self,
        store_factory: Callable[[], MutableMapping] = dict,
        *,
        max_accounts: int = 10_000,
    ):
        if not callable(store_factory):
            raise TypeError("store_factory must be callable")
        if max_accounts < 1:
            raise ValueError("max_accounts must be >= 1")
        self._store_factory = store_factory
        self._max_accounts = max_accounts
        self._accounts: OrderedDict[Any, MutableMapping] = OrderedDict()
        self._lock = RLock()

    def __getitem__(self, key):
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                raise KeyError(key)
            self._accounts.move_to_end(owner)
            return bucket[key]

    def __setitem__(self, key, value):
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                new_bucket = self._store_factory()
                new_bucket[key] = value
                self._accounts[owner] = new_bucket
                self._accounts.move_to_end(owner)
                while len(self._accounts) > self._max_accounts:
                    self._accounts.popitem(last=False)
            else:
                self._accounts.move_to_end(owner)
                bucket[key] = value

    def __delitem__(self, key):
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                raise KeyError(key)
            del bucket[key]
            if len(bucket) == 0:
                del self._accounts[owner]
            else:
                self._accounts.move_to_end(owner)

    def __contains__(self, key):
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                return False
            self._accounts.move_to_end(owner)
            return key in bucket

    def __iter__(self):
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                return iter(())
            self._accounts.move_to_end(owner)
            return iter(list(bucket))

    def __len__(self):
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                return 0
            return len(bucket)

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            stats: dict[str, Any] = {
                "account": owner,
                "active_accounts": len(self._accounts),
                "max_accounts": self._max_accounts,
            }
            if bucket is not None and hasattr(bucket, "get_stats"):
                stats.update(bucket.get_stats())
            else:
                stats["total"] = len(bucket) if bucket is not None else 0
            return stats
