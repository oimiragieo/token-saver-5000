"""Account namespaces for in-memory engine records; authentication owns the context."""

from collections.abc import MutableMapping
from contextvars import ContextVar

registry_account = ContextVar("registry_account", default=None)


class AccountMapping(MutableMapping):
    """A view over one shared store, preserving its global eviction bound."""

    def __init__(self, store=None):
        self.store = {} if store is None else store

    def __getitem__(self, key):
        return self.store[(registry_account.get(), key)]

    def __setitem__(self, key, value):
        self.store[(registry_account.get(), key)] = value

    def __delitem__(self, key):
        del self.store[(registry_account.get(), key)]

    def __iter__(self):
        owner = registry_account.get()
        return iter([key for account, key in self.store if account == owner])

    def __len__(self):
        return sum(1 for _ in self)

    def get_stats(self):
        return self.store.get_stats()
