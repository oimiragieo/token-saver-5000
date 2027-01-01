"""Record the settings and results of compressions and recommend settings by content type."""

import time
from collections import OrderedDict, deque
from threading import RLock
from typing import Any, Dict, List, Optional

from src.account_registry import registry_account
from src.constants import MAX_REPLAY_LOG_ENTRIES
from src.identity_scope import scope_matches


class CompressionReplayLog:
    """Records compressions and calculates statistics, separately for each account."""

    def __init__(self, max_accounts: int = 10_000):
        # One bounded log per account. The oldest events are removed first.
        self._max_entries = MAX_REPLAY_LOG_ENTRIES
        self._max_accounts = max_accounts
        self._logs: "OrderedDict[Any, deque[dict]]" = OrderedDict()
        self._lock = RLock()

    def _get_or_create_log(self) -> "deque[dict]":
        owner = registry_account.get()
        bucket = self._logs.get(owner)
        if bucket is None:
            bucket = deque(maxlen=self._max_entries)
            self._logs[owner] = bucket
            self._logs.move_to_end(owner)
            while len(self._logs) > self._max_accounts:
                self._logs.popitem(last=False)
        else:
            self._logs.move_to_end(owner)
        return bucket

    @property
    def _log(self) -> "deque[dict]":
        with self._lock:
            return self._get_or_create_log()

    def _entries(self, scope_kw: Optional[Dict[str, Any]] = None) -> List[dict]:
        with self._lock:
            owner = registry_account.get()
            bucket = self._logs.get(owner)
            if bucket is None:
                return []
            self._logs.move_to_end(owner)
            entries = list(bucket)
        if scope_kw is not None:
            entries = [e for e in entries if scope_matches(e["doc_id"], **scope_kw)]
        return entries

    def record(
        self,
        doc_id: str,
        content_type: str,
        input_tokens: int,
        output_tokens: int,
        ratio: float,
        fidelity_score: float,
        *,
        timestamp: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record a compression.

        Args:
            doc_id: Scoped ID of the document
            content_type: Type of the content, for example "code" or "prose"
            input_tokens: Number of tokens before the compression
            output_tokens: Number of tokens after the compression
            ratio: Compression ratio
            fidelity_score: Measured fidelity, from 0.0 to 1.0
            timestamp: Unix time of the compression (default: now)
            metadata: Additional data to store with the record
        """
        entry = {
            "doc_id": doc_id,
            "content_type": content_type,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "ratio": ratio,
            "fidelity_score": fidelity_score,
            "timestamp": time.time() if timestamp is None else float(timestamp),
            "event_type": "compression_record",
            "metadata": dict(metadata or {}),
        }
        with self._lock:
            self._get_or_create_log().append(entry)

    def forget_document(self, doc_id: str) -> None:
        with self._lock:
            owner = registry_account.get()
            records = self._logs.get(owner)
            if records:
                self._logs[owner] = deque(
                    (r for r in records if r["doc_id"] != doc_id), maxlen=records.maxlen
                )

    def get_history(self, doc_id: str) -> List[dict]:
        """Return the records of a document, oldest first."""
        return [e for e in self._entries() if e["doc_id"] == doc_id]

    def get_insights(self, *, scope_kw: Optional[Dict[str, Any]] = None) -> Dict[str, dict]:
        """Return statistics by content type.

        ``best_ratio`` is the ratio of the compression with the highest fidelity score.
        """
        entries_source = self._entries(scope_kw=scope_kw)
        if not entries_source:
            return {}

        by_type: Dict[str, List[dict]] = {}
        for entry in entries_source:
            ct = entry["content_type"]
            by_type.setdefault(ct, []).append(entry)

        insights = {}
        for content_type, entries in by_type.items():
            best_entry = max(entries, key=lambda e: e["fidelity_score"])
            avg_fidelity = sum(e["fidelity_score"] for e in entries) / len(entries)

            insights[content_type] = {
                "best_ratio": best_entry["ratio"],
                "best_fidelity": best_entry["fidelity_score"],
                "avg_fidelity": round(avg_fidelity, 4),
                "count": len(entries),
                "avg_input_tokens": int(sum(e["input_tokens"] for e in entries) / len(entries)),
            }

        return insights

    def recommend_ratio(
        self,
        content_type: str,
        min_fidelity: float = 0.8,
        *,
        scope_kw: Optional[Dict[str, Any]] = None,
    ) -> Optional[float]:
        """Return the ratio of the recorded compression with the highest fidelity score.

        Args:
            content_type: Type of the content
            min_fidelity: Minimum fidelity score of a record
            scope_kw: Scope whose documents are considered (default: all documents of the account)

        Returns:
            The ratio, or None if no record of this type has the minimum fidelity score
        """
        entries = [e for e in self._entries(scope_kw=scope_kw) if e["content_type"] == content_type]
        if not entries:
            return None

        qualifying = [e for e in entries if e["fidelity_score"] >= min_fidelity]
        if not qualifying:
            return None

        best = max(qualifying, key=lambda e: e["fidelity_score"])
        return best["ratio"]

    def get_timeline(
        self,
        doc_id: str | None = None,
        *,
        since: float | None = None,
        until: float | None = None,
        content_type: str | None = None,
        limit: int | None = 50,
        scope_kw: Optional[Dict[str, Any]] = None,
    ) -> List[dict[str, Any]]:
        """Return the matching records, newest first."""
        events: List[dict[str, Any]] = []
        for entry in reversed(self._entries(scope_kw=scope_kw)):
            if doc_id is not None and entry["doc_id"] != doc_id:
                continue
            if content_type is not None and entry["content_type"] != content_type:
                continue
            if since is not None and entry["timestamp"] < since:
                continue
            if until is not None and entry["timestamp"] > until:
                continue
            events.append(dict(entry))
            if limit is not None and len(events) >= limit:
                break
        return events
