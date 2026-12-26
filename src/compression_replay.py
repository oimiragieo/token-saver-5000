"""
Compression replay log for tracking and optimizing compression strategies.

Based on ACON (2025) — tracks which compression settings produced the best
results per content type, enabling data-driven strategy optimization.
"""

import time
from collections import OrderedDict, deque
from threading import RLock
from typing import Any, Dict, List, Optional

from src.account_registry import registry_account
from src.constants import MAX_REPLAY_LOG_ENTRIES
from src.identity_scope import scope_matches


class CompressionReplayLog:
    """Records compression events and computes insights, isolated per account."""

    def __init__(self, max_accounts: int = 10_000):
        # Bounded via deque(maxlen=...) per account (B5, A1 sibling): FIFO eviction of the
        # oldest recorded event once the cap is exceeded, so a long-running
        # MCP server cannot grow this log without bound and tenants cannot evict each other.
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
        """Record a compression event.

        Args:
            doc_id: Document identifier
            content_type: Type of content (code, prose, etc.)
            input_tokens: Input token count
            output_tokens: Output token count
            ratio: Compression ratio used
            fidelity_score: Measured fidelity score (0-1)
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
        """Get compression history for a specific document."""
        return [e for e in self._entries() if e["doc_id"] == doc_id]

    def get_insights(self, *, scope_kw: Optional[Dict[str, Any]] = None) -> Dict[str, dict]:
        """Compute insights: best ratio per content type.

        Returns:
            Map of content_type -> {best_ratio, avg_fidelity, count}
        """
        entries_source = self._entries(scope_kw=scope_kw)
        if not entries_source:
            return {}

        # Group by content type
        by_type: Dict[str, List[dict]] = {}
        for entry in entries_source:
            ct = entry["content_type"]
            by_type.setdefault(ct, []).append(entry)

        insights = {}
        for content_type, entries in by_type.items():
            # Best ratio = the one with highest fidelity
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
        """Recommend compression ratio based on past performance.

        Args:
            content_type: Type of content to get recommendation for
            min_fidelity: Minimum acceptable fidelity score

        Returns:
            Recommended ratio, or None if no data available
        """
        entries = [e for e in self._entries(scope_kw=scope_kw) if e["content_type"] == content_type]
        if not entries:
            return None

        # Filter by min fidelity, then pick the most compressed (lowest ratio)
        qualifying = [e for e in entries if e["fidelity_score"] >= min_fidelity]
        if not qualifying:
            return None

        # Best = highest fidelity among qualifying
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
        """Return replay records as timeline events."""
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
