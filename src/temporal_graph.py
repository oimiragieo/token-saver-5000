"""History of the facts in documents, with the time at which each version became valid or invalid."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
import sys
from datetime import datetime, timezone

# datetime.UTC requires Python 3.11.
if sys.version_info >= (3, 11):
    from datetime import UTC
else:
    UTC = timezone.utc
from threading import RLock
from typing import Any

from .constants import MAX_FACT_VERSIONS, MAX_TIMELINE_EVENTS

# Reason for the invalidation of a fact that a new version of its document no longer contains.
_REMOVED_FROM_DOCUMENT = "removed_from_document_state"


def coerce_timestamp(value: float | int | str | None = None) -> float:
    """Return a time as Unix seconds.

    Args:
        value: Unix seconds, ISO 8601 text or a date such as "20260131". A text without a time
            zone is in UTC. None means the current time.

    Raises:
        ValueError: If the text has another format, or the year is not between 1 and 9999
    """
    if value is None:
        return time.time()
    seconds = float(value) if isinstance(value, (int, float)) else _parse_time(value)
    try:
        format_timestamp(seconds)
    except (ValueError, OverflowError, OSError):
        raise ValueError(f"The time '{value}' is outside the supported range") from None
    return seconds


def _parse_time(value: str) -> float:
    """Return a time in text form as Unix seconds."""

    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    if len(normalized) == 8 and normalized.isdigit():
        normalized = f"{normalized[:4]}-{normalized[4:6]}-{normalized[6:]}"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        try:
            return float(normalized)
        except ValueError:
            raise ValueError(
                f"Invalid time '{value}'. Use Unix seconds or ISO 8601, for example "
                "2026-01-31T12:00:00Z"
            ) from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def format_timestamp(value: float) -> str:
    """Return Unix seconds as ISO 8601 text in UTC with the suffix Z."""
    return datetime.fromtimestamp(value, UTC).isoformat().replace("+00:00", "Z")


@dataclass
class TemporalFactVersion:
    """One version of a fact and the time in which it is valid."""

    fact_id: str
    doc_id: str
    content: str
    observed_at: float
    version: int
    metadata: dict[str, Any] = field(default_factory=dict)
    invalidated_at: float | None = None
    invalidation_reason: str | None = None

    def is_active(self, as_of: float | None = None) -> bool:
        """Return whether the version is valid at a time, by default now."""
        reference = time.time() if as_of is None else as_of
        return self.observed_at <= reference and (
            self.invalidated_at is None or self.invalidated_at > reference
        )

    def to_dict(self, as_of: float | None = None) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "doc_id": self.doc_id,
            "content": self.content,
            "version": self.version,
            "metadata": dict(self.metadata),
            "observed_at": format_timestamp(self.observed_at),
            "observed_at_unix": self.observed_at,
            "invalidated_at": (
                format_timestamp(self.invalidated_at) if self.invalidated_at is not None else None
            ),
            "invalidated_at_unix": self.invalidated_at,
            "invalidation_reason": self.invalidation_reason,
            "active": self.is_active(as_of),
        }


@dataclass
class TemporalEvent:
    """An event in the history of a document or fact."""

    event_id: int
    event_type: str
    timestamp: float
    doc_id: str | None = None
    fact_id: str | None = None
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": format_timestamp(self.timestamp),
            "timestamp_unix": self.timestamp,
            "doc_id": self.doc_id,
            "fact_id": self.fact_id,
            "summary": self.summary,
            "metadata": dict(self.metadata),
        }


class TemporalGraph:
    """Store the versions of the facts and a timeline of events in memory.

    Times can have any format that ``coerce_timestamp`` accepts. Several threads can use a graph.
    It keeps the last ``MAX_TIMELINE_EVENTS`` events and ``MAX_FACT_VERSIONS`` versions of a fact.
    """

    def __init__(self):
        self._lock = RLock()
        self._fact_history: dict[str, list[TemporalFactVersion]] = {}
        self._doc_fact_ids: dict[str, set[str]] = {}
        self._timeline: deque[TemporalEvent] = deque(maxlen=MAX_TIMELINE_EVENTS)
        self._next_event_id = 1

    def forget_document(self, doc_id: str) -> None:
        """Remove the events of a document and all versions of its facts."""
        with self._lock:
            self._doc_fact_ids.pop(doc_id, None)
            for fact_id, history in list(self._fact_history.items()):
                if history and history[0].doc_id == doc_id:
                    del self._fact_history[fact_id]
            self._timeline = deque(
                (event for event in self._timeline if event.doc_id != doc_id),
                maxlen=self._timeline.maxlen,
            )

    def record_event(
        self,
        event_type: str,
        *,
        doc_id: str | None = None,
        fact_id: str | None = None,
        summary: str = "",
        metadata: dict[str, Any] | None = None,
        timestamp: float | int | str | None = None,
    ) -> dict[str, Any]:
        """Add an event to the timeline and return it."""
        with self._lock:
            event = self._append_event(
                event_type=event_type,
                doc_id=doc_id,
                fact_id=fact_id,
                summary=summary,
                metadata=metadata,
                timestamp=timestamp,
            )
            return event.to_dict()

    def record_document_state(
        self,
        doc_id: str,
        facts: list[dict[str, Any]],
        *,
        metadata: dict[str, Any] | None = None,
        timestamp: float | int | str | None = None,
    ) -> dict[str, Any]:
        """Record all facts of a document at a time.

        A changed fact gets a new version. A fact that is missing from ``facts`` becomes invalid.

        Args:
            doc_id: Document identifier
            facts: Dictionaries with ``fact_id``, ``content`` and optionally ``metadata``
            metadata: Additional fields for the event of the document
            timestamp: Time of the observation, by default now

        Raises:
            ValueError: If a fact belongs to another document
        """
        observed_at = coerce_timestamp(timestamp)
        with self._lock:
            current_fact_ids: set[str] = set()
            previous_fact_ids = set(self._doc_fact_ids.get(doc_id, set()))

            for fact in facts:
                fact_id = str(fact["fact_id"])
                content = str(fact["content"])
                fact_metadata = dict(fact.get("metadata") or {})
                current_fact_ids.add(fact_id)

                history = self._fact_history.setdefault(fact_id, [])
                active_version = self._latest_version_before(history, observed_at, active_only=True)
                if active_version is not None and active_version.doc_id != doc_id:
                    raise ValueError(
                        f"Fact '{fact_id}' already belongs to document '{active_version.doc_id}'"
                    )

                if (
                    active_version is not None
                    and active_version.content == content
                    and active_version.metadata == fact_metadata
                ):
                    self._append_event(
                        "fact_observed",
                        doc_id=doc_id,
                        fact_id=fact_id,
                        summary=content[:160],
                        metadata={"version": active_version.version, **fact_metadata},
                        timestamp=observed_at,
                    )
                    continue

                if active_version is not None:
                    active_version.invalidated_at = observed_at
                    active_version.invalidation_reason = "superseded"
                    self._append_event(
                        "fact_superseded",
                        doc_id=doc_id,
                        fact_id=fact_id,
                        summary=content[:160],
                        metadata={"previous_version": active_version.version},
                        timestamp=observed_at,
                    )

                new_version = TemporalFactVersion(
                    fact_id=fact_id,
                    doc_id=doc_id,
                    content=content,
                    observed_at=observed_at,
                    version=history[-1].version + 1 if history else 1,
                    metadata=fact_metadata,
                )
                history.append(new_version)
                del history[:-MAX_FACT_VERSIONS]
                self._append_event(
                    "fact_observed" if new_version.version == 1 else "fact_updated",
                    doc_id=doc_id,
                    fact_id=fact_id,
                    summary=content[:160],
                    metadata={"version": new_version.version, **fact_metadata},
                    timestamp=observed_at,
                )

            for removed_fact_id in sorted(previous_fact_ids - current_fact_ids):
                history = self._fact_history.get(removed_fact_id, [])
                if self._latest_version_before(history, observed_at, active_only=True) is None:
                    continue  # Invalidated earlier.
                self._invalidate_active_fact_locked(
                    removed_fact_id,
                    reason=_REMOVED_FROM_DOCUMENT,
                    timestamp=observed_at,
                    metadata={"doc_id": doc_id},
                )

            self._doc_fact_ids[doc_id] = current_fact_ids
            self._append_event(
                "document_observed",
                doc_id=doc_id,
                summary=f"Captured {len(current_fact_ids)} facts",
                metadata={"fact_count": len(current_fact_ids), **dict(metadata or {})},
                timestamp=observed_at,
            )
            return {
                "doc_id": doc_id,
                "active_fact_count": len(current_fact_ids),
                "observed_at": format_timestamp(observed_at),
            }

    def record_access(
        self,
        doc_id: str,
        *,
        access_type: str = "access",
        metadata: dict[str, Any] | None = None,
        timestamp: float | int | str | None = None,
    ) -> dict[str, Any]:
        """Add an event of the type ``access_type`` for a document and return it."""
        return self.record_event(
            access_type,
            doc_id=doc_id,
            summary=f"{access_type} for {doc_id}",
            metadata=metadata,
            timestamp=timestamp,
        )

    def invalidate_fact(
        self,
        fact_id: str,
        *,
        reason: str,
        metadata: dict[str, Any] | None = None,
        timestamp: float | int | str | None = None,
    ) -> dict[str, Any]:
        """Mark the valid version of a fact as invalid and return it.

        Raises:
            ValueError: If the fact has no valid version at the time
        """
        with self._lock:
            version = self._invalidate_active_fact_locked(
                fact_id,
                reason=reason,
                timestamp=coerce_timestamp(timestamp),
                metadata=metadata,
            )
            return version.to_dict()

    def list_fact_history(
        self,
        *,
        doc_id: str | None = None,
        fact_id: str | None = None,
        include_invalidated: bool = True,
        as_of: float | int | str | None = None,
    ) -> list[dict[str, Any]]:
        """Return the versions of the facts, newest first.

        Args:
            doc_id: Return only the facts of this document
            fact_id: Return only the versions of this fact
            include_invalidated: Whether to return versions that are not valid
            as_of: Leave out versions after this time and use it to decide what is valid
        """
        reference = None if as_of is None else coerce_timestamp(as_of)
        with self._lock:
            fact_ids = [fact_id] if fact_id is not None else sorted(self._fact_history)
            history: list[dict[str, Any]] = []
            for current_fact_id in fact_ids:
                for version in self._fact_history.get(current_fact_id, []):
                    if doc_id is not None and version.doc_id != doc_id:
                        continue
                    if reference is not None and version.observed_at > reference:
                        continue
                    if not include_invalidated and not version.is_active(reference):
                        continue
                    history.append(version.to_dict(reference))

            history.sort(
                key=lambda entry: (entry["observed_at_unix"], entry["version"]), reverse=True
            )
            return history

    def get_active_facts(
        self,
        doc_id: str,
        *,
        as_of: float | int | str | None = None,
        include_invalidated: bool = False,
    ) -> list[dict[str, Any]]:
        """Return the facts of a document at a time, by default those of its last recorded state.

        Each fact has the text that it had at the time ``as_of``. Facts that were not valid at
        this time are left out unless ``include_invalidated`` is set. Facts that the document no
        longer contained are always left out.
        """
        reference = None if as_of is None else coerce_timestamp(as_of)
        with self._lock:
            if reference is None:
                fact_ids = self._doc_fact_ids.get(doc_id, set())
            else:
                fact_ids = {
                    fact_id
                    for fact_id, history in self._fact_history.items()
                    if any(version.doc_id == doc_id for version in history)
                }
            active: list[dict[str, Any]] = []
            for fact_id in sorted(fact_ids):
                version = self._latest_version_before(
                    self._fact_history.get(fact_id, []), reference
                )
                if version is None or version.doc_id != doc_id:
                    continue
                if not version.is_active(reference) and (
                    not include_invalidated or version.invalidation_reason == _REMOVED_FROM_DOCUMENT
                ):
                    continue
                active.append(version.to_dict(reference))

            active.sort(
                key=lambda entry: (entry["active"], entry["observed_at_unix"]), reverse=True
            )
            return active

    def is_fact_active(self, fact_id: str, *, as_of: float | int | str | None = None) -> bool:
        """Return whether the newest text of a fact is valid at a time.

        The result is True for an unknown fact.
        """
        reference = None if as_of is None else coerce_timestamp(as_of)
        with self._lock:
            return self._is_newest_text_valid(self._fact_history.get(fact_id, []), reference)

    def get_invalidated_fact_ids(
        self, doc_id: str, *, as_of: float | int | str | None = None
    ) -> set[str]:
        """Return the facts in the last recorded state of a document whose text is not valid."""
        reference = None if as_of is None else coerce_timestamp(as_of)
        with self._lock:
            return {
                fact_id
                for fact_id in self._doc_fact_ids.get(doc_id, set())
                if not self._is_newest_text_valid(self._fact_history.get(fact_id, []), reference)
            }

    def search_timeline(
        self,
        *,
        query: str | None = None,
        doc_id: str | None = None,
        fact_id: str | None = None,
        event_types: list[str] | None = None,
        since: float | int | str | None = None,
        until: float | int | str | None = None,
        include_invalidated: bool = True,
        limit: int | None = 50,
    ) -> list[dict[str, Any]]:
        """Return the events that match all given filters, last recorded first.

        Args:
            query: Text that the event must contain. Case is ignored.
            doc_id: Document of the event
            fact_id: Fact of the event
            event_types: Allowed event types
            since: Earliest time
            until: Latest time
            include_invalidated: Whether to return ``fact_invalidated`` and ``fact_superseded``
            limit: Maximum number of events, or None for all
        """
        query_text = (query or "").strip().lower()
        since_ts = None if since is None else coerce_timestamp(since)
        until_ts = None if until is None else coerce_timestamp(until)
        allowed_types = set(event_types or [])
        invalidation_types = {"fact_invalidated", "fact_superseded"}

        with self._lock:
            events: list[dict[str, Any]] = []
            for event in reversed(self._timeline):
                if doc_id is not None and event.doc_id != doc_id:
                    continue
                if fact_id is not None and event.fact_id != fact_id:
                    continue
                if allowed_types and event.event_type not in allowed_types:
                    continue
                if not include_invalidated and event.event_type in invalidation_types:
                    continue
                if since_ts is not None and event.timestamp < since_ts:
                    continue
                if until_ts is not None and event.timestamp > until_ts:
                    continue

                payload = event.to_dict()
                searchable = " ".join(
                    [
                        payload.get("event_type") or "",
                        payload.get("doc_id") or "",
                        payload.get("fact_id") or "",
                        payload.get("summary") or "",
                        json.dumps(payload.get("metadata") or {}, sort_keys=True),
                    ]
                ).lower()
                if query_text and query_text not in searchable:
                    continue

                events.append(payload)
                if limit is not None and len(events) >= limit:
                    break
            return events

    def _append_event(
        self,
        event_type: str,
        *,
        doc_id: str | None = None,
        fact_id: str | None = None,
        summary: str = "",
        metadata: dict[str, Any] | None = None,
        timestamp: float | int | str | None = None,
    ) -> TemporalEvent:
        event = TemporalEvent(
            event_id=self._next_event_id,
            event_type=event_type,
            timestamp=coerce_timestamp(timestamp),
            doc_id=doc_id,
            fact_id=fact_id,
            summary=summary,
            metadata=dict(metadata or {}),
        )
        self._next_event_id += 1
        self._timeline.append(event)
        return event

    def _invalidate_active_fact_locked(
        self,
        fact_id: str,
        *,
        reason: str,
        timestamp: float,
        metadata: dict[str, Any] | None = None,
    ) -> TemporalFactVersion:
        history = self._fact_history.get(fact_id, [])
        active_version = self._latest_version_before(history, timestamp, active_only=True)
        if active_version is None:
            raise ValueError(
                f"Fact '{fact_id}' has no active version, so it cannot be invalidated."
            )

        active_version.invalidated_at = timestamp
        active_version.invalidation_reason = reason
        self._append_event(
            "fact_invalidated",
            doc_id=active_version.doc_id,
            fact_id=fact_id,
            summary=reason,
            metadata=metadata,
            timestamp=timestamp,
        )
        return active_version

    def _is_newest_text_valid(
        self, history: list[TemporalFactVersion], reference: float | None
    ) -> bool:
        """Return whether the newest text of a fact was valid at a time.

        Documents store only the newest text. A new version can have the same text, because a
        change of the metadata also creates a version.
        """
        if not history:
            return True
        version = self._latest_version_before(history, reference, active_only=True)
        return version is not None and version.content == history[-1].content

    @staticmethod
    def _latest_version_before(
        history: list[TemporalFactVersion],
        reference: float | None,
        *,
        active_only: bool = False,
    ) -> TemporalFactVersion | None:
        if not history:
            return None

        chosen: TemporalFactVersion | None = None
        for version in history:
            if reference is not None and version.observed_at > reference:
                continue
            chosen = version

        if chosen is None:
            return None
        if active_only and not chosen.is_active(reference):
            return None
        return chosen
