"""Dictionary with a maximum number of entries."""

from __future__ import annotations
from collections import OrderedDict
from src.structured_logging import get_logger

# The structured logger accepts keyword arguments as fields. A standard logger does not.
logger = get_logger("semantic-modulator")


class BoundedDict(OrderedDict):
    """Dictionary that evicts the oldest inserted key when it holds more than max_items.

    Reading or assigning an existing key does not change its position, so a key that is updated
    often is still evicted.

    The limit applies to ``__setitem__``, ``update``, ``setdefault`` and ``|=``. The last three are
    overridden because the C implementation of ``OrderedDict`` does not call ``__setitem__`` for
    them.
    """

    def __init__(self, max_items: int):
        if max_items < 1:
            raise ValueError("max_items must be >= 1")
        self.max_items = max_items
        super().__init__()

    def __setitem__(self, key, value):
        is_new_key = key not in self
        super().__setitem__(key, value)
        if is_new_key and len(self) > self.max_items:
            oldest_key, _ = next(iter(self.items()))
            del self[oldest_key]
            logger.info(
                "bounded_registry_evicted", evicted_key=oldest_key, max_items=self.max_items
            )

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key, default=None):
        if key in self:
            return self[key]
        self[key] = default
        return default

    def __ior__(self, other):  # type: ignore[misc]  # dict.__or__ stays as it is
        self.update(other)
        return self

    def get_stats(self) -> dict:
        return {
            "total": len(self),
            "max_items": self.max_items,
            "approaching_limit": len(self) / self.max_items > 0.9,
        }
