"""Separate in-memory registries for each account.

The transport authenticates the account and sets it for the request.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from pathlib import Path
from threading import RLock
from typing import Any, Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")

registry_account: ContextVar[Any] = ContextVar("registry_account", default=None)


def account_digest(owner: Any) -> str:
    """Return the SHA-256 digest of an account key, for use in file names."""
    return hashlib.sha256(f"{type(owner).__qualname__}:{owner!r}".encode()).hexdigest()


def account_directory(base: Path) -> Path:
    """Return the directory of the current account below ``base``, or ``base`` without an account.

    The directory name is a digest, so an account key cannot lead out of ``base``.
    """
    owner = registry_account.get()
    return base if owner is None else base / "accounts" / account_digest(owner)


@contextmanager
def account_scope(context: Mapping[str, Any] | None):
    """Set ``registry_account`` to ``context["_registry_account"]`` inside the block.

    Without this key, the current account stays as it is.
    """
    if context is not None and "_registry_account" in context:
        token = registry_account.set(context.get("_registry_account"))
        try:
            yield
        finally:
            registry_account.reset(token)
    else:
        yield


class AccountObjects(Generic[V]):
    """One object for each account, for stores that the whole process shares.

    ``factory`` creates the object when an account needs it for the first time. When there are more
    than ``max_accounts`` objects, the least recently used one is removed.
    """

    def __init__(self, factory: Callable[[], V], *, max_accounts: int = 10_000):
        self._factory = factory
        self._max_accounts = max_accounts
        self._objects: OrderedDict[Any, V] = OrderedDict()
        self._lock = RLock()

    def get(self) -> V:
        """Return the object of the current account."""
        owner = registry_account.get()
        with self._lock:
            if owner not in self._objects:
                self._objects[owner] = self._factory()
                if len(self._objects) > self._max_accounts:
                    self._objects.popitem(last=False)
            self._objects.move_to_end(owner)
            return self._objects[owner]

    def clear(self) -> None:
        """Remove the objects of all accounts."""
        with self._lock:
            self._objects.clear()


class AccountMapping(MutableMapping[K, V]):
    """Mapping with a separate store for each account.

    Every operation uses the store of the current ``registry_account``. ``store_factory`` creates
    the store of an account on the first write. When there are more than ``max_accounts`` stores,
    the store of the least recently used account is removed.
    """

    def __init__(
        self,
        store_factory: Callable[[], MutableMapping[K, V]] = dict,
        *,
        max_accounts: int = 10_000,
    ):
        if not callable(store_factory):
            raise TypeError("store_factory must be callable")
        if max_accounts < 1:
            raise ValueError("max_accounts must be >= 1")
        self._store_factory = store_factory
        self._max_accounts = max_accounts
        self._accounts: OrderedDict[Any, MutableMapping[K, V]] = OrderedDict()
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
