"""Record of the tokens that compression saves, with estimates of their cost.

Costs are estimates: the number of input tokens times the list price of the model, without
prompt caching or discounts. A result with more tokens than its source counts as a loss.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .account_registry import account_digest, registry_account
from .cli_benchmark.pricing import PRO_PLAN_PRICE, get_model_rates

logger = logging.getLogger("semantic-modulator")

_SECONDS_PER_DAY = 24 * 3600


@dataclass
class SavingsEvent:
    """A single compression savings event."""

    timestamp: float
    tool_name: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    model: str
    cost_without_compression: float  # what it would have cost raw
    cost_with_compression: float  # what it actually costs
    dollars_saved: float  # the difference
    compression_ratio: float
    event_type: str = "compress"
    cached_tokens: int = 0
    uncached_tokens: int = 0
    net_billed_dollars_saved: float = 0.0
    file_id: str | None = None


@dataclass
class SavingsReport:
    """Cumulative savings report for a session."""

    session_id: str
    model: str
    # Lifetime totals
    total_operations: int = 0
    total_original_tokens: int = 0
    total_compressed_tokens: int = 0
    total_tokens_saved: int = 0
    total_cost_without: float = 0.0
    total_cost_with: float = 0.0
    total_dollars_saved: float = 0.0
    # Averages
    avg_compression_ratio: float = 0.0
    avg_savings_pct: float = 0.0
    # None when the recorded period is too short for a projection
    monthly_projected_savings: float | None = None
    roi_vs_pro_plan: float | None = None  # Projection divided by the plan price
    # Operations whose savings cover the plan price, None without savings
    breakeven_operations: int | None = None
    # Time range
    first_event_time: float | None = None
    last_event_time: float | None = None
    # Per-tool breakdown
    by_tool: dict[str, dict[str, Any]] = field(default_factory=dict)


def project_month(dollars: float, first: float | None, last: float | None) -> float | None:
    """Extrapolate savings to 30 days, or return None for a period shorter than a day."""
    if first is None or last is None or last - first < _SECONDS_PER_DAY:
        return None
    return round(dollars * 30 * _SECONDS_PER_DAY / (last - first), 2)


class SavingsTracker:
    """Tracks token savings across compression operations.

    Persists events to SessionJournal and provides real-time reports.
    Degrades gracefully if the journal fails to initialize or write.
    """

    PRO_PLAN_PRICE = PRO_PLAN_PRICE

    def __init__(
        self,
        session_id: str = "default",
        model: str = "claude-sonnet-4-6",
        storage_dir: Any = None,
    ):
        self._session_id = session_id
        self._model = model
        self._storage_dir = storage_dir
        self._events: list[SavingsEvent] = []
        self._journal: Any = None
        self._init_journal()
        self._load_from_journal()

    def _init_journal(self) -> None:
        """Initialize the SessionJournal, failing gracefully on error."""
        try:
            from .session_journal import SessionJournal, default_journal_dir

            owner = registry_account.get()
            storage_dir = self._storage_dir
            if owner is not None:
                base_dir = Path(storage_dir) if storage_dir is not None else default_journal_dir()
                storage_dir = base_dir / "accounts" / account_digest(owner)
            self._journal = SessionJournal(self._session_id, storage_dir=storage_dir)
        except Exception as exc:
            logger.warning(f"SavingsTracker: could not initialize SessionJournal: {exc}")
            self._journal = None

    def _load_from_journal(self) -> None:
        """Load prior savings events and expansion debits from the session journal."""
        if self._journal is None:
            return
        try:
            for row in self._journal.recover().operations:
                data = row.data
                debit = row.event_type == "expansion_debit"
                self._events.append(
                    self._make_event(
                        timestamp=row.timestamp,
                        tool_name=data.get("tool_name", "ingest_context"),
                        original_tokens=data.get("original_tokens", 0),
                        compressed_tokens=(
                            data["expanded_tokens"] if debit else data["compressed_tokens"]
                        ),
                        model=data.get("model") or self._model,
                        file_id=data.get("file_id") or None,
                        debit=debit,
                    )
                )
        except Exception as exc:
            logger.warning(f"SavingsTracker: could not load events from journal: {exc}")

    @staticmethod
    def _make_event(
        timestamp: float,
        tool_name: str,
        original_tokens: int,
        compressed_tokens: int,
        model: str,
        file_id: str | None = None,
        *,
        debit: bool = False,
    ) -> SavingsEvent:
        """Use the same pricing and rounding for live and replayed calls."""
        rate = get_model_rates(model)["input"]
        cost_without = original_tokens * rate / 1_000_000
        cost_with = compressed_tokens * rate / 1_000_000
        dollars = round(cost_without - cost_with, 6)
        return SavingsEvent(
            timestamp=timestamp,
            tool_name=tool_name,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            tokens_saved=original_tokens - compressed_tokens,
            model=model,
            cost_without_compression=round(cost_without, 6),
            cost_with_compression=round(cost_with, 6),
            dollars_saved=dollars,
            compression_ratio=(
                round(original_tokens / compressed_tokens, 1) if compressed_tokens > 0 else 0.0
            ),
            event_type="expansion_debit" if debit else "compress",
            uncached_tokens=compressed_tokens,
            net_billed_dollars_saved=dollars,
            file_id=file_id,
        )

    def record(
        self,
        tool_name: str,
        original_tokens: int,
        compressed_tokens: int,
        model: str | None = None,
        file_id: str | None = None,
    ) -> SavingsEvent:
        """Record a compression savings event.

        Call this after any compression operation to track savings.
        """
        event = self._make_event(
            time.time(),
            tool_name,
            original_tokens,
            compressed_tokens,
            model or self._model,
            file_id,
        )
        self._events.append(event)

        # Persist to journal, degrading gracefully on failure
        if self._journal is not None:
            try:
                payload: dict[str, Any] = {
                    "event_type": "compress",
                    "tool_name": tool_name,
                    "original_tokens": original_tokens,
                    "compressed_tokens": compressed_tokens,
                    "tokens_saved": event.tokens_saved,
                    "dollars_saved": event.dollars_saved,
                    "model": event.model,
                    "compression_ratio": event.compression_ratio,
                }
                if file_id is not None:
                    payload["file_id"] = file_id
                self._journal.write_event("savings", payload, timestamp=event.timestamp)
            except Exception as exc:
                logger.warning(f"SavingsTracker: failed to persist savings event: {exc}")

        return event

    def record_expansion_debit(
        self,
        tool_name: str,
        expanded_tokens: int,
        reason: str = "expansion",
        model: str | None = None,
    ) -> SavingsEvent:
        """Record the tokens of compressed content that was expanded again as a loss."""
        model = model or self._model
        tokens = max(0, int(expanded_tokens))
        event = self._make_event(time.time(), tool_name, 0, tokens, model, debit=True)
        self._events.append(event)

        if self._journal is not None:
            try:
                self._journal.write_event(
                    "expansion_debit",
                    {
                        "event_type": "expansion_debit",
                        "tool_name": tool_name,
                        "expanded_tokens": tokens,
                        "tokens_saved": -tokens,
                        "dollars_saved": event.dollars_saved,
                        "reason": reason,
                        "model": model,
                    },
                    timestamp=event.timestamp,
                )
            except Exception as exc:
                logger.warning(f"SavingsTracker: failed to persist expansion debit: {exc}")

        return event

    def get_report(self) -> SavingsReport:
        """Generate a cumulative savings report."""
        report = SavingsReport(
            session_id=self._session_id,
            model=self._model,
        )

        if not self._events:
            return report

        report.total_operations = len(self._events)
        report.total_original_tokens = sum(e.original_tokens for e in self._events)
        report.total_compressed_tokens = sum(e.compressed_tokens for e in self._events)
        report.total_tokens_saved = sum(e.tokens_saved for e in self._events)
        report.total_cost_without = round(sum(e.cost_without_compression for e in self._events), 4)
        report.total_cost_with = round(sum(e.cost_with_compression for e in self._events), 4)
        report.total_dollars_saved = round(sum(e.dollars_saved for e in self._events), 4)

        if report.total_original_tokens > 0:
            report.avg_savings_pct = round(
                report.total_tokens_saved / report.total_original_tokens * 100, 1
            )
        if report.total_compressed_tokens > 0:
            report.avg_compression_ratio = round(
                report.total_original_tokens / report.total_compressed_tokens, 1
            )

        report.first_event_time = self._events[0].timestamp
        report.last_event_time = self._events[-1].timestamp

        report.monthly_projected_savings = project_month(
            report.total_dollars_saved, report.first_event_time, report.last_event_time
        )
        if report.monthly_projected_savings is not None:
            report.roi_vs_pro_plan = round(
                report.monthly_projected_savings / self.PRO_PLAN_PRICE, 1
            )
        if report.total_dollars_saved > 0:
            report.breakeven_operations = math.ceil(
                self.PRO_PLAN_PRICE * report.total_operations / report.total_dollars_saved
            )

        # Per-tool breakdown
        by_tool: dict[str, dict[str, Any]] = {}
        for e in self._events:
            if e.tool_name not in by_tool:
                by_tool[e.tool_name] = {
                    "operations": 0,
                    "tokens_saved": 0,
                    "dollars_saved": 0.0,
                }
            by_tool[e.tool_name]["operations"] += 1
            by_tool[e.tool_name]["tokens_saved"] += e.tokens_saved
            by_tool[e.tool_name]["dollars_saved"] = round(
                by_tool[e.tool_name]["dollars_saved"] + e.dollars_saved, 6
            )
        report.by_tool = by_tool

        return report

    def get_inline_summary(self, event: SavingsEvent) -> str:
        """Return one line with the savings of an event and of the session.

        Example: "Saved 3,400 tokens ($0.051) | Session total: $2.34 saved"
        """
        report = self.get_report()
        return (
            f"Saved {event.tokens_saved:,} tokens (${event.dollars_saved:.3f})"
            f" | Session total: ${report.total_dollars_saved:.2f} saved"
        )

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def model(self) -> str:
        return self._model

    @model.setter
    def model(self, value: str) -> None:
        self._model = value
