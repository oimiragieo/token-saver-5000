"""Report of the tokens that compression saved in all sessions.

The command ``gotcontext-stats``, also installed as ``token-saver-stats``, reads the journals of
``SessionJournal``. It shows totals, values per day and per tool, and estimated costs, and can write
JSON and CSV.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cli_benchmark.pricing import get_model_rates
from .savings_tracker import project_month
from .session_journal import default_journal_dir

_SECONDS_PER_DAY = 86_400


@dataclass
class AggregatedReport:
    """Totals of the savings in all sessions."""

    total_sessions: int = 0
    total_events: int = 0
    total_original_tokens: int = 0
    total_compressed_tokens: int = 0
    total_tokens_saved: int = 0
    total_dollars_saved: float = 0.0
    avg_compression_ratio: float = 0.0
    avg_savings_pct: float = 0.0
    first_event_time: float | None = None
    last_event_time: float | None = None
    by_tool: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_day: dict[str, dict[str, Any]] = field(default_factory=dict)
    model: str = "claude-sonnet-4-6"
    unreadable_sessions: int = 0
    skipped_events: int = 0


class SavingsDashboard:
    """Calculate savings from the journals of all sessions."""

    def __init__(
        self,
        storage_dir: Path | str | None = None,
        model: str = "claude-sonnet-4-6",
    ) -> None:
        self._storage_dir = Path(storage_dir) if storage_dir else default_journal_dir()
        self._model = model

    def _iter_session_dbs(self) -> list[Path]:
        """Return the journal databases in the storage directory."""
        if not self._storage_dir.exists():
            return []
        # Sessions with a workspace, user or agent are in a directory for each scope.
        return sorted([*self._storage_dir.glob("*.db"), *self._storage_dir.glob("scopes/*/*.db")])

    @staticmethod
    def _add_event(
        report: AggregatedReport, event_type: str, ts: float, ev: dict[str, Any], input_rate: float
    ) -> None:
        if not isinstance(ev, dict):
            raise ValueError("Expected a journal object")
        is_debit = event_type == "expansion_debit" or ev.get("event_type") == "expansion_debit"
        if is_debit:
            expanded = ev.get("expanded_tokens")
            comp = max(
                0, int(expanded) if expanded is not None else abs(int(ev.get("tokens_saved", 0)))
            )
            orig = 0
            saved = int(ev.get("tokens_saved", -comp))
        else:
            orig = int(ev.get("original_tokens", 0))
            comp = int(ev.get("compressed_tokens", 0))
            saved = int(ev.get("tokens_saved", orig - comp))

        tool = ev.get("tool_name", "expansion" if is_debit else "unknown")
        # The journal contains the price of the model during the call, not of the selected one.
        dollars = saved * input_rate / 1_000_000
        if not isinstance(tool, str) or not math.isfinite(float(ev.get("dollars_saved", 0.0))):
            raise ValueError("Invalid journal values")

        # An invalid timestamp must raise an error before any total changes.
        day = time.strftime("%Y-%m-%d", time.localtime(ts))
        report.total_events += 1
        report.total_original_tokens += orig
        report.total_compressed_tokens += comp
        report.total_tokens_saved += saved
        report.total_dollars_saved += dollars
        if report.first_event_time is None or ts < report.first_event_time:
            report.first_event_time = ts
        if report.last_event_time is None or ts > report.last_event_time:
            report.last_event_time = ts
        for groups, key in ((report.by_tool, tool), (report.by_day, day)):
            if key not in groups:
                groups[key] = {"operations": 0, "tokens_saved": 0, "dollars_saved": 0.0}
            group = groups[key]
            group["operations"] += 1
            group["tokens_saved"] += saved
            group["dollars_saved"] = round(group["dollars_saved"] + dollars, 6)

    def aggregate(self, days: int | None = None) -> AggregatedReport:
        """Return the totals of all sessions.

        Journals that cannot be read and invalid events are counted in ``unreadable_sessions`` and
        ``skipped_events``.

        Args:
            days: Include only the events of this number of days before now. ``total_sessions``
                always counts all journals.
        """
        report = AggregatedReport(model=self._model)
        cutoff = (time.time() - days * _SECONDS_PER_DAY) if days else 0.0
        rates = get_model_rates(self._model)

        db_files = self._iter_session_dbs()
        report.total_sessions = len(db_files)

        query = (
            "SELECT event_type, timestamp, data_json FROM events "
            "WHERE event_type IN ('savings', 'expansion_debit') "
        )
        if days:
            query += "AND timestamp >= ? "
        query += "ORDER BY id ASC"
        for db_path in db_files:
            try:
                uri = db_path.resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True)) as conn:
                    for kind, ts, raw in conn.execute(query, (cutoff,) if days else ()):
                        try:
                            self._add_event(
                                report, kind, float(ts), json.loads(raw), rates["input"]
                            )
                        except (ValueError, TypeError, OverflowError, OSError):
                            report.skipped_events += 1
            except (sqlite3.Error, OSError):
                report.unreadable_sessions += 1

        report.total_dollars_saved = round(report.total_dollars_saved, 4)

        if report.total_original_tokens > 0:
            report.avg_savings_pct = round(
                report.total_tokens_saved / report.total_original_tokens * 100, 1
            )
        if report.total_compressed_tokens > 0:
            report.avg_compression_ratio = round(
                report.total_original_tokens / report.total_compressed_tokens, 1
            )

        return report


def format_summary(report: AggregatedReport) -> str:
    """Return the totals as text."""
    lines = [
        "Token Saver savings summary",
        "=" * 40,
        f"Sessions:      {report.total_sessions}",
        f"Operations:    {report.total_events:,}",
        f"Tokens saved:  {report.total_tokens_saved:,}",
        f"Dollars saved: ${report.total_dollars_saved:.4f}",
        f"Avg savings:   {report.avg_savings_pct}%",
        f"Avg ratio:     {report.avg_compression_ratio}x",
        f"Model:         {report.model}",
    ]
    if report.first_event_time:
        first = time.strftime("%Y-%m-%d %H:%M", time.localtime(report.first_event_time))
        last = time.strftime("%Y-%m-%d %H:%M", time.localtime(report.last_event_time or 0))
        lines.append(f"Period:        {first} to {last}")

    projection = project_month(
        report.total_dollars_saved, report.first_event_time, report.last_event_time
    )
    if projection is not None:
        lines.append(f"Projection:    ${projection:.2f} in 30 days")

    return "\n".join(lines)


def format_daily(report: AggregatedReport) -> str:
    """Return a text table with one row per day."""
    if not report.by_day:
        return "No daily data available."
    lines = ["Date         | Ops   | Tokens Saved | $ Saved", "-" * 50]
    for day in sorted(report.by_day.keys()):
        d = report.by_day[day]
        lines.append(
            f"{day}  | {d['operations']:>5} | {d['tokens_saved']:>12,} | ${d['dollars_saved']:.4f}"
        )
    return "\n".join(lines)


def format_by_tool(report: AggregatedReport) -> str:
    """Return a text table with one row per tool, largest savings first."""
    if not report.by_tool:
        return "No per-tool data available."
    lines = ["Tool                      | Ops   | Tokens Saved | $ Saved", "-" * 60]
    sorted_tools = sorted(report.by_tool.items(), key=lambda x: x[1]["tokens_saved"], reverse=True)
    for tool, d in sorted_tools:
        lines.append(
            f"{tool:<26}| {d['operations']:>5} | {d['tokens_saved']:>12,} | ${d['dollars_saved']:.4f}"
        )
    return "\n".join(lines)


def format_cost(report: AggregatedReport) -> str:
    """Return the cost of the input tokens with and without compression as text."""
    rates = get_model_rates(report.model)
    lines = [
        f"Model: {report.model}",
        f"Input rate: ${rates['input']}/MTok",
        "",
        f"Total input tokens (raw):        {report.total_original_tokens:>12,}",
        f"Total input tokens (compressed):  {report.total_compressed_tokens:>12,}",
        f"Tokens saved:                    {report.total_tokens_saved:>12,}",
        "",
        f"Cost without compression: ${report.total_original_tokens * rates['input'] / 1e6:.4f}",
        f"Cost with compression:    ${report.total_compressed_tokens * rates['input'] / 1e6:.4f}",
        f"Savings:                  ${report.total_dollars_saved:.4f}",
    ]
    return "\n".join(lines)


def report_to_dict(report: AggregatedReport) -> dict[str, Any]:
    """Return the report as a dictionary for JSON output."""
    return {
        "total_sessions": report.total_sessions,
        "unreadable_sessions": report.unreadable_sessions,
        "skipped_events": report.skipped_events,
        "total_events": report.total_events,
        "total_original_tokens": report.total_original_tokens,
        "total_compressed_tokens": report.total_compressed_tokens,
        "total_tokens_saved": report.total_tokens_saved,
        "total_dollars_saved": report.total_dollars_saved,
        "avg_compression_ratio": report.avg_compression_ratio,
        "avg_savings_pct": report.avg_savings_pct,
        "first_event_time": report.first_event_time,
        "last_event_time": report.last_event_time,
        "by_tool": report.by_tool,
        "by_day": report.by_day,
        "model": report.model,
    }


def report_to_csv(report: AggregatedReport) -> str:
    """Return the values per day as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["date", "operations", "tokens_saved", "dollars_saved"])
    for day in sorted(report.by_day.keys()):
        d = report.by_day[day]
        writer.writerow([day, d["operations"], d["tokens_saved"], d["dollars_saved"]])
    return buf.getvalue()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Show the tokens and costs that Token Saver saved in all sessions."
    )
    parser.add_argument("--daily", action="store_true", help="Add a table with the values per day")
    parser.add_argument("--weekly", action="store_true", help="Include only the last 7 days")
    parser.add_argument(
        "--by-tool", action="store_true", help="Add a table with the values per tool"
    )
    parser.add_argument(
        "--cost", action="store_true", help="Add the cost with and without compression"
    )
    parser.add_argument("--json", action="store_true", help="Write the report as JSON")
    parser.add_argument("--csv", action="store_true", help="Write the values per day as CSV")
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-6",
        help="Model whose input price is used (default: claude-sonnet-4-6)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Include only the last N days. --weekly overrides this value",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=None,
        help="Directory of the session journals (default: sessions in the data directory)",
    )
    return parser


def main() -> None:
    """Run the ``gotcontext-stats`` command."""
    args = build_arg_parser().parse_args()
    dashboard = SavingsDashboard(storage_dir=args.storage_dir, model=args.model)
    days = args.days
    if args.weekly:
        days = 7

    report = dashboard.aggregate(days=days)
    if report.unreadable_sessions or report.skipped_events:
        print(
            f"Incomplete savings report. Unreadable sessions: {report.unreadable_sessions}. "
            f"Skipped events: {report.skipped_events}.",
            file=sys.stderr,
        )

    if args.json:
        print(json.dumps(report_to_dict(report), indent=2))
        return

    if args.csv:
        print(report_to_csv(report), end="")
        return

    print(format_summary(report))

    if args.daily:
        print()
        print(format_daily(report))

    if args.by_tool:
        print()
        print(format_by_tool(report))

    if args.cost:
        print()
        print(format_cost(report))
