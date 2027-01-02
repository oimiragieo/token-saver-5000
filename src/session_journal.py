"""Event journal of a session, from which its state is restored after a conversation was compacted.

Each session has its own SQLite file in the ``sessions`` folder of the data directory.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .data_dir import data_path
from .safe_identifier import validate_safe_storage_id

_INGEST_TOOLS = {"ingest_context", "ingest_directory", "batch_ingest_documents", "ingest_file"}
# File systems allow 255 bytes. SQLite adds up to 8 characters to the names of its temporary files.
_MAX_FILE_NAME_BYTES = 240


def default_journal_dir() -> Path:
    """Return the directory that holds one journal database per session."""
    return data_path("sessions")


@dataclass
class JournalEvent:
    """An event of a session."""

    event_type: str
    timestamp: float
    data: dict[str, Any]
    event_id: int = 0


@dataclass
class SessionSummary:
    """State of a session that results from all its events."""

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

    operations: list[JournalEvent] = field(default_factory=list)

    @property
    def recovered_files(self) -> list[dict[str, Any]]:
        """Return the stored documents, from both "ingest" and "savings" events."""
        if not self.operations:
            return self.ingested_files
        return [
            {key: event.data[key] for key in ("file_id", "original_tokens", "compressed_tokens")}
            for event in self.operations
            if event.event_type == "ingest"
            or (
                event.event_type == "savings"
                and event.data["tool_name"] in _INGEST_TOOLS
                and event.data.get("file_id")
            )
        ]

    def to_context_digest(self) -> str:
        """Return a Markdown summary of at most 800 characters."""
        files = [f.get("file_id") for f in self.recovered_files if f.get("file_id")]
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


def _journal_file_name(session_id: str) -> str:
    """Return the name of the database file. A session ID that is too long for it is hashed."""
    name = f"{session_id}.db"
    if len(name.encode("utf-8")) > _MAX_FILE_NAME_BYTES:
        name = f"{hashlib.sha256(session_id.encode('utf-8')).hexdigest()}.db"
    return name


class SessionJournal:
    """Journal of one session. Events are only added."""

    def __init__(
        self,
        session_id: str,
        storage_dir: Path | str | None = None,
    ) -> None:
        # The ID becomes a file name, so it must not lead out of the directory (CWE-22).
        id_error = validate_safe_storage_id(session_id, "session_id", allow_subdirs=False)
        if id_error:
            raise ValueError(f"Unsafe session_id: {id_error}")

        self._session_id = session_id
        self._storage_dir = Path(storage_dir) if storage_dir is not None else default_journal_dir()
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        db_path = self._storage_dir / _journal_file_name(session_id)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        """Create the table and the index if they do not exist."""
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

    def write_event(
        self, event_type: str, data: dict[str, Any], *, timestamp: float | None = None
    ) -> JournalEvent:
        """Store an event and return it with its ``event_id``."""
        ts = time.time() if timestamp is None else timestamp
        data_json = json.dumps(data)
        # The write-ahead log handles several connections. The lock keeps threads that share this
        # connection from mixing their transactions and row IDs.
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO events (event_type, timestamp, data_json) VALUES (?, ?, ?)",
                (event_type, ts, data_json),
            )
            event_id = cur.lastrowid or 0
        return JournalEvent(
            event_type=event_type,
            timestamp=ts,
            data=data,
            event_id=event_id,
        )

    def recover(self) -> SessionSummary:
        """Return the state of the session from its events in the order of insertion."""
        summary = SessionSummary(session_id=self._session_id)
        records: list[JournalEvent] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, event_type, timestamp, data_json FROM events ORDER BY id ASC"
            ).fetchall()
        for row_id, event_type, timestamp, data_json in rows:
            summary.event_count += 1
            if summary.first_event_time is None or timestamp < summary.first_event_time:
                summary.first_event_time = timestamp
            if summary.last_event_time is None or timestamp > summary.last_event_time:
                summary.last_event_time = timestamp
            try:
                data = json.loads(data_json)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue

            if event_type == "configure":
                summary.client_config = data
            elif event_type == "profile":
                summary.active_profile = data.get("profile_name")
            elif event_type == "tool_call":
                tool = data.get("tool_name", "unknown")
                summary.tool_call_stats[tool] = summary.tool_call_stats.get(tool, 0) + 1
            elif event_type == "expansion_debit" or (
                event_type == "savings" and data.get("event_type") == "expansion_debit"
            ):
                debit = {
                    "tool_name": data.get("tool_name", "expansion"),
                    "expanded_tokens": max(0, int(data.get("expanded_tokens", 0))),
                    "reason": data.get("reason", "expansion"),
                    "model": data.get("model"),
                    "timestamp": timestamp,
                }
                summary.expansion_debits.append(debit)
                records.append(JournalEvent("expansion_debit", timestamp, debit, row_id))
            elif event_type in ("ingest", "savings"):
                record = {
                    "file_id": data.get("file_id")
                    or data.get("doc_id")
                    or ("" if event_type == "ingest" else None),
                    "original_tokens": int(data.get("original_tokens", 0)),
                    "compressed_tokens": int(data.get("compressed_tokens", 0)),
                }
                if event_type == "ingest":
                    summary.ingested_files.append(record)
                else:
                    record.update(
                        tool_name=data.get("tool_name", "ingest_context"),
                        model=data.get("model"),
                        timestamp=timestamp,
                    )
                    summary.savings_events.append(record)
                records.append(JournalEvent(event_type, timestamp, record, row_id))

        # An "ingest" and a "savings" event with the same values describe one operation.
        matches = Counter(
            (r["file_id"], r["original_tokens"], r["compressed_tokens"])
            for r in summary.savings_events
            if r["file_id"] and r["tool_name"] in _INGEST_TOOLS
        )
        for event in records:
            record = event.data
            if event.event_type == "ingest":
                key = (record["file_id"], record["original_tokens"], record["compressed_tokens"])
                if matches[key]:
                    matches[key] -= 1
                    continue
            summary.operations.append(event)
            if event.event_type == "expansion_debit":
                summary.total_tokens_saved -= record["expanded_tokens"]
            else:
                summary.total_tokens_saved += (
                    record["original_tokens"] - record["compressed_tokens"]
                )
        return summary

    def event_count(self) -> int:
        """Return the number of events."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM events").fetchone()
        return row[0] if row else 0

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()
