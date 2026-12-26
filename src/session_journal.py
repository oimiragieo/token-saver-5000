"""
Session Journal (v0.13.0)

SQLite-backed event journal for session state recovery after conversation compaction.
Each session writes to an isolated DB file under .semantic_modulator_data/sessions/.

Supports:
- Journaling ingest, configure, profile, and tool_call events.
- Session recovery that aggregates the full event history into a compact summary.
- WAL mode for safe concurrent writes.
"""

from __future__ import annotations

from collections import Counter
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .data_dir import data_path
from .safe_identifier import validate_safe_storage_id


def default_journal_dir() -> Path:
    """Return the directory that holds one journal database per session."""
    return data_path("sessions")


@dataclass
class JournalEvent:
    """A single persisted session event."""

    event_type: str
    timestamp: float
    data: dict[str, Any]
    event_id: int = 0


@dataclass
class SessionSummary:
    """Aggregated view of all events for a session."""

    session_id: str
    event_count: int = 0
    first_event_time: float | None = None
    last_event_time: float | None = None
    ingested_files: list[dict[str, Any]] = field(default_factory=list)
    client_config: dict[str, Any] | None = None
    active_profile: str | None = None
    tool_call_stats: dict[str, int] = field(default_factory=dict)
    total_tokens_saved: int = 0
    savings_events: list[dict[str, Any]] = field(default_factory=list)
    expansion_debits: list[dict[str, Any]] = field(default_factory=list)

    def to_context_digest(self) -> str:
        """Markdown digest bounded to 800 characters for re-orientation after compaction."""
        files = [f.get("file_id") for f in self.ingested_files if f.get("file_id")]
        files_str = ", ".join(str(f)[:64] for f in files[:5]) if files else "none"
        if len(files) > 5:
            files_str += f" (+{len(files) - 5} more)"
        profile_str = (self.active_profile or "default")[:48]
        tools_str = (
            ", ".join(f"{k[:32]}:{v}" for k, v in sorted(self.tool_call_stats.items())[:5])
            or "none"
        )
        if len(self.tool_call_stats) > 5:
            tools_str += f" (+{len(self.tool_call_stats) - 5} more)"
        return (
            f"[gotcontext session digest: session `{self.session_id[:16]}` | "
            f"{self.event_count} events | {self.total_tokens_saved:,} tokens saved]\n"
            f"- Active profile: `{profile_str}`\n"
            f"- Ingested context: {files_str}\n"
            f"- Activity: {tools_str}"
        )[:800]


class SessionJournal:
    """
    Append-only SQLite journal for a single session.

    Each session is isolated in its own DB file so that concurrent sessions
    never contend on the same SQLite connection.
    """

    def __init__(
        self,
        session_id: str,
        storage_dir: Path | str | None = None,
    ) -> None:
        # CWE-22 defense: session_id builds a SQLite db PATH below
        # (`{session_id}.db`). Reject before the join is ever constructed --
        # this is the sole chokepoint regardless of which caller (MCP tool
        # handler, SavingsTracker, tests) supplies session_id, so validating
        # here (rather than only at the MCP entry point) covers every path.
        id_error = validate_safe_storage_id(session_id, "session_id", allow_subdirs=False)
        if id_error:
            raise ValueError(f"Unsafe session_id: {id_error}")

        self._session_id = session_id
        self._storage_dir = Path(storage_dir) if storage_dir is not None else default_journal_dir()
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        db_path = self._storage_dir / f"{session_id}.db"
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        """Create the events table and index if they do not exist."""
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type  TEXT    NOT NULL,
                timestamp   REAL    NOT NULL,
                data_json   TEXT    NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_type ON events (event_type);
            """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def write_event(self, event_type: str, data: dict[str, Any]) -> JournalEvent:
        """Insert an event and return it with the auto-assigned event_id."""
        ts = time.time()
        data_json = json.dumps(data)
        cur = self._conn.execute(
            "INSERT INTO events (event_type, timestamp, data_json) VALUES (?, ?, ?)",
            (event_type, ts, data_json),
        )
        self._conn.commit()
        return JournalEvent(
            event_type=event_type,
            timestamp=ts,
            data=data,
            event_id=cur.lastrowid or 0,
        )

    # ------------------------------------------------------------------
    # Read / Recovery
    # ------------------------------------------------------------------

    def recover(self) -> SessionSummary:
        """
        Aggregate all events into a SessionSummary.

        Aggregation rules:
        - ingested_files: list of {file_id, original_tokens, compressed_tokens}
          extracted from every "ingest" event.
        - client_config: data from the LAST "configure" event.
        - active_profile: profile_name from the LAST "profile" event.
        - tool_call_stats: {tool_name: count} from all "tool_call" events.
        - total_tokens_saved: sum of (original_tokens - compressed_tokens)
          across all "ingest" events.
        """
        rows = self._conn.execute(
            "SELECT id, event_type, timestamp, data_json FROM events ORDER BY id ASC"
        ).fetchall()

        if not rows:
            return SessionSummary(session_id=self._session_id)

        ingested_files: list[dict[str, Any]] = []
        client_config: dict[str, Any] | None = None
        active_profile: str | None = None
        tool_call_stats: dict[str, int] = {}
        total_tokens_saved: int = 0
        savings_events: list[dict[str, Any]] = []
        expansion_debits: list[dict[str, Any]] = []
        timestamps: list[float] = []

        for _row_id, event_type, timestamp, data_json in rows:
            timestamps.append(timestamp)
            try:
                data = json.loads(data_json)
            except json.JSONDecodeError:
                data = {}

            if event_type == "ingest":
                file_id = data.get("file_id") or data.get("doc_id") or ""
                original = int(data.get("original_tokens", 0))
                compressed = int(data.get("compressed_tokens", 0))
                ingested_files.append(
                    {
                        "file_id": file_id,
                        "original_tokens": original,
                        "compressed_tokens": compressed,
                    }
                )

            elif event_type == "expansion_debit" or (
                event_type == "savings" and data.get("event_type") == "expansion_debit"
            ):
                expanded = max(0, int(data.get("expanded_tokens", 0)))
                expansion_debits.append(
                    {
                        "tool_name": data.get("tool_name", "expansion"),
                        "expanded_tokens": expanded,
                        "reason": data.get("reason", "expansion"),
                        "model": data.get("model"),
                        "timestamp": timestamp,
                    }
                )

            elif event_type == "savings":
                savings_events.append(
                    {
                        "tool_name": data.get("tool_name", "ingest_context"),
                        "original_tokens": int(data.get("original_tokens", 0)),
                        "compressed_tokens": int(data.get("compressed_tokens", 0)),
                        "model": data.get("model"),
                        "file_id": data.get("file_id") or data.get("doc_id") or None,
                        "timestamp": timestamp,
                    }
                )

            elif event_type == "configure":
                client_config = data

            elif event_type == "profile":
                active_profile = data.get("profile_name")

            elif event_type == "tool_call":
                tool_name = data.get("tool_name", "unknown")
                tool_call_stats[tool_name] = tool_call_stats.get(tool_name, 0) + 1

        # Reconcile explicit ingest-tool savings events with legacy ingest-only events
        # so neither savings-only nor legacy ingest-only journals lose tokens,
        # non-ingest tools (e.g. read_skeleton) never suppress legacy ingest savings,
        # and matching non-empty file_id/doc_id pairs are never double-counted.
        _ingest_tools = {
            "ingest_context",
            "ingest_directory",
            "batch_ingest_documents",
            "ingest_file",
        }
        savings_file_counts = Counter(
            ev["file_id"]
            for ev in savings_events
            if ev.get("file_id") and ev.get("tool_name") in _ingest_tools
        )
        legacy_ingest_saved = 0
        for inf in ingested_files:
            fid = inf.get("file_id") or inf.get("doc_id")
            if fid and savings_file_counts[fid] > 0:
                savings_file_counts[fid] -= 1
            else:
                legacy_ingest_saved += max(0, inf["original_tokens"] - inf["compressed_tokens"])

        savings_total_saved = sum(
            max(0, ev["original_tokens"] - ev["compressed_tokens"]) for ev in savings_events
        )
        debit_total = sum(d["expanded_tokens"] for d in expansion_debits)
        total_tokens_saved = savings_total_saved + legacy_ingest_saved - debit_total

        return SessionSummary(
            session_id=self._session_id,
            event_count=len(rows),
            first_event_time=min(timestamps),
            last_event_time=max(timestamps),
            ingested_files=ingested_files,
            client_config=client_config,
            active_profile=active_profile,
            tool_call_stats=tool_call_stats,
            total_tokens_saved=total_tokens_saved,
            savings_events=savings_events,
            expansion_debits=expansion_debits,
        )

    def event_count(self) -> int:
        """Return the total number of events in this journal."""
        row = self._conn.execute("SELECT COUNT(*) FROM events").fetchone()
        return row[0] if row else 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
