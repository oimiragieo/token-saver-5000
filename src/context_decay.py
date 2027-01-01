"""Track when documents were last used, and score them by age and frequency of use."""

import math
import time
from collections import deque
from typing import Any, Dict, List, Optional

# Number of events that an AccessTracker keeps. Older events are removed.
MAX_ACCESS_EVENTS = 10_000


class AccessTracker:
    """Records when and how often documents are used."""

    def __init__(self):
        self._access_log: Dict[str, dict] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=MAX_ACCESS_EVENTS)

    def record_access(
        self,
        doc_id: str,
        timestamp: float | None = None,
        access_type: str = "access",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record that a document was used. The default time is the current one."""
        now = time.time() if timestamp is None else float(timestamp)
        if doc_id not in self._access_log:
            self._access_log[doc_id] = {
                "first_accessed": now,
                "last_accessed": now,
                "access_count": 1,
            }
        else:
            self._access_log[doc_id]["last_accessed"] = now
            self._access_log[doc_id]["access_count"] += 1
        self._events.append(
            {
                "doc_id": doc_id,
                "event_type": access_type,
                "timestamp": now,
                "metadata": dict(metadata or {}),
            }
        )

    def forget_document(self, doc_id: str) -> None:
        self._access_log.pop(doc_id, None)
        self._events = deque(
            (event for event in self._events if event["doc_id"] != doc_id),
            maxlen=MAX_ACCESS_EVENTS,
        )

    def get_access_info(self, doc_id: str) -> Optional[dict]:
        """Return the first access, the last access and the number of accesses, or None."""
        return self._access_log.get(doc_id)

    def find_stale(self, max_age_seconds: float = 3600) -> List[str]:
        """Return the IDs of the documents that were last used more than ``max_age_seconds`` ago."""
        now = time.time()
        stale = []
        for doc_id, info in self._access_log.items():
            age = now - info["last_accessed"]
            if age > max_age_seconds:
                stale.append(doc_id)
        return stale

    def get_all_stats(self) -> Dict[str, dict]:
        """Return the access data of all documents by ID."""
        return dict(self._access_log)

    def get_access_timeline(
        self,
        doc_id: str | None = None,
        *,
        since: float | None = None,
        until: float | None = None,
        access_type: str | None = None,
        limit: int | None = 50,
    ) -> List[dict[str, Any]]:
        """Return the matching access events, newest first."""
        events: List[dict[str, Any]] = []
        for event in reversed(self._events):
            if doc_id is not None and event["doc_id"] != doc_id:
                continue
            if access_type is not None and event["event_type"] != access_type:
                continue
            if since is not None and event["timestamp"] < since:
                continue
            if until is not None and event["timestamp"] > until:
                continue
            events.append(dict(event))
            if limit is not None and len(events) >= limit:
                break
        return events


def compute_decay_score(
    last_accessed: float,
    access_count: int,
    base_importance: float,
    half_life_seconds: float = 3600,
) -> float:
    """Return an importance score that falls with the time since the last access.

    The base importance is halved after every ``half_life_seconds``. The number of accesses adds up
    to 0.2.

    Args:
        last_accessed: Unix time of the last access
        access_count: Number of accesses
        base_importance: Importance without decay, from 0.0 to 1.0
        half_life_seconds: Time in seconds after which the importance is halved

    Returns:
        Score from 0.0 to 1.0
    """
    age = time.time() - last_accessed
    decay_factor = math.pow(0.5, age / half_life_seconds)

    freq_boost = min(0.2, math.log1p(access_count) * 0.05)

    score = base_importance * decay_factor + freq_boost
    return max(0.0, min(1.0, score))
