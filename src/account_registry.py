"""Separate in-memory registries for each account and scope.

The transport authenticates the account and sets it for the request. The dispatcher sets the scope
from the arguments of the tool call.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import logging
from pathlib import Path
from threading import RLock
from typing import Any, Generic, NamedTuple, TypeVar

logger = logging.getLogger(__name__)

K = TypeVar("K")
V = TypeVar("V")

registry_account: ContextVar[Any] = ContextVar("registry_account", default=None)
# Workspace, user, agent and session of the current tool call
caller_scope: ContextVar[tuple[str | None, ...]] = ContextVar("caller_scope", default=())


def full_scope() -> Hashable:
    """Return the scope of the current tool call, or None if it has no scope field."""
    scope = caller_scope.get()
    return scope if any(scope) else None


def group_scope() -> Hashable:
    """Return the scope without the session, for stores that have the session ID as key."""
    scope = caller_scope.get()[:3]
    return scope if any(scope) else None


def owner_scope() -> Hashable:
    """Return user and agent, for stores that have the workspace and the session in their keys."""
    scope = caller_scope.get()[1:3]
    return scope if any(scope) else None


def has_own_store() -> bool:
    """Tell whether the current call has an account or a scope, and therefore its own entries."""
    return registry_account.get() is not None or full_scope() is not None


@contextmanager
def without_scope():
    """Use the entries without a scope inside the block."""
    token = caller_scope.set(())
    try:
        yield
    finally:
        caller_scope.reset(token)


@contextmanager
def shared_store():
    """Use the entries without an account and without a scope inside the block."""
    token = registry_account.set(None)
    try:
        with without_scope():
            yield
    finally:
        registry_account.reset(token)


def account_digest(owner: Any) -> str:
    """Return the SHA-256 digest of an account or a scope, for use in file names."""
    return hashlib.sha256(f"{type(owner).__qualname__}:{owner!r}".encode()).hexdigest()


def account_directory(base: Path) -> Path:
    """Return the directory of the current account below ``base``, or ``base`` without an account.

    The directory name is a digest, so an account key cannot lead out of ``base``.
    """
    owner = registry_account.get()
    return base if owner is None else base / "accounts" / account_digest(owner)


def scope_directory(base: Path, scope: Hashable) -> Path:
    """Return the directory of the current account and the given scope below ``base``."""
    directory = account_directory(base)
    return directory if scope is None else directory / "scopes" / account_digest(scope)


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


def _log_removed_account(max_accounts: int) -> None:
    logger.warning(
        "The account limit of %d is reached. The data of the least recently used account was "
        "removed from memory.",
        max_accounts,
    )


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
                    _log_removed_account(self._max_accounts)
            self._objects.move_to_end(owner)
            return self._objects[owner]

    def clear(self) -> None:
        """Remove the objects of all accounts."""
        with self._lock:
            self._objects.clear()


class _ScopedKey(NamedTuple):
    scope: Hashable
    key: Any


class AccountMapping(MutableMapping[K, V]):
    """Mapping with a separate store for each account.

    Every operation uses the store of the current ``registry_account``. ``store_factory`` creates
    the store of an account on the first write. When there are more than ``max_accounts`` stores,
    the store of the least recently used account is removed.

    With ``scope``, each scope of an account has its own entries in the store of the account, and
    the limit of the store applies to all of them together. ``scope`` returns the scope of the
    current call, for example ``full_scope``.
    """

    def __init__(
        self,
        store_factory: Callable[[], MutableMapping[K, V]] = dict,
        *,
        max_accounts: int = 10_000,
        scope: Callable[[], Hashable] | None = None,
    ):
        if not callable(store_factory):
            raise TypeError("store_factory must be callable")
        if max_accounts < 1:
            raise ValueError("max_accounts must be >= 1")
        self._store_factory = store_factory
        self._max_accounts = max_accounts
        self._scope = scope
        self._accounts: OrderedDict[Any, MutableMapping[K, V]] = OrderedDict()
        self._lock = RLock()

    def _stored_key(self, key: Any) -> Any:
        scope = self._scope() if self._scope is not None else None
        return key if scope is None else _ScopedKey(scope, key)

    def _visible_keys(self, bucket: MutableMapping[K, V]) -> list[Any]:
        if self._scope is None:
            return list(bucket)
        scope = self._scope()
        if scope is None:
            return [key for key in bucket if not isinstance(key, _ScopedKey)]
        return [key.key for key in bucket if isinstance(key, _ScopedKey) and key.scope == scope]

    def __getitem__(self, key):
        stored_key = self._stored_key(key)
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                raise KeyError(key)
            self._accounts.move_to_end(owner)
            return bucket[stored_key]

    def __setitem__(self, key, value):
        stored_key = self._stored_key(key)
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                new_bucket = self._store_factory()
                new_bucket[stored_key] = value
                self._accounts[owner] = new_bucket
                self._accounts.move_to_end(owner)
                while len(self._accounts) > self._max_accounts:
                    self._accounts.popitem(last=False)
                    _log_removed_account(self._max_accounts)
            else:
                self._accounts.move_to_end(owner)
                bucket[stored_key] = value

    def __delitem__(self, key):
        stored_key = self._stored_key(key)
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                raise KeyError(key)
            del bucket[stored_key]
            if len(bucket) == 0:
                del self._accounts[owner]
            else:
                self._accounts.move_to_end(owner)

    def __contains__(self, key):
        stored_key = self._stored_key(key)
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                return False
            self._accounts.move_to_end(owner)
            return stored_key in bucket

    def __iter__(self):
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                return iter(())
            self._accounts.move_to_end(owner)
            return iter(self._visible_keys(bucket))

    def __len__(self):
        with self._lock:
            owner = registry_account.get()
            bucket = self._accounts.get(owner)
            if bucket is None:
                return 0
            return len(bucket if self._scope is None else self._visible_keys(bucket))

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
