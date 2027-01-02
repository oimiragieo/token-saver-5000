"""Events, summaries, persistence and SQLite settings of the session journal."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from src.savings_tracker import SavingsTracker
from src.session_journal import JournalEvent, SessionJournal, SessionSummary


def _make_journal(tmp_path: Path, session_id: str = "test-session") -> SessionJournal:
    return SessionJournal(session_id=session_id, storage_dir=tmp_path)


class TestWriteEvent:
    def test_shared_journal_serializes_insert_and_id(self, tmp_path):
        from concurrent.futures import ThreadPoolExecutor

        journal = _make_journal(tmp_path)
        try:

            def write(i):
                return journal.write_event("savings", {"file_id": str(i), "original_tokens": i})

            with ThreadPoolExecutor(max_workers=8) as pool:
                writes = list(pool.map(write, range(96)))
            stored = {e.event_id: e.data["file_id"] for e in journal.recover().operations}
            assert len(stored) == journal.event_count() == len(writes)
            assert all(stored[e.event_id] == e.data["file_id"] for e in writes)
        finally:
            journal.close()

    def test_write_event_stores_in_db(self, tmp_path: Path) -> None:
        """The test reads the event directly from the database."""
        j = _make_journal(tmp_path)
        j.write_event(
            "ingest", {"file_id": "doc1", "original_tokens": 100, "compressed_tokens": 10}
        )
        j.close()

        db_path = tmp_path / "test-session.db"
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT event_type, data_json FROM events").fetchall()
        conn.close()

        assert len(rows) == 1
        assert rows[0][0] == "ingest"
        data = json.loads(rows[0][1])
        assert data["file_id"] == "doc1"

    def test_write_event_returns_event_with_id(self, tmp_path: Path) -> None:
        j = _make_journal(tmp_path)
        event = j.write_event("configure", {"model_id": "gpt-4"})
        j.close()

        assert isinstance(event, JournalEvent)
        assert event.event_id > 0
        assert event.event_type == "configure"
        assert event.data == {"model_id": "gpt-4"}
        assert event.timestamp > 0

    def test_event_count_matches_number_of_writes(self, tmp_path: Path) -> None:
        j = _make_journal(tmp_path)
        for i in range(5):
            j.write_event("tool_call", {"tool_name": f"tool_{i}"})
        assert j.event_count() == 5
        j.close()


class TestRecover:
    def test_recover_empty_session(self, tmp_path: Path) -> None:
        j = _make_journal(tmp_path)
        summary = j.recover()
        j.close()

        assert isinstance(summary, SessionSummary)
        assert summary.event_count == 0
        assert summary.ingested_files == []
        assert summary.client_config is None
        assert summary.active_profile is None
        assert summary.tool_call_stats == {}
        assert summary.total_tokens_saved == 0

    def test_recover_with_ingest_events(self, tmp_path: Path) -> None:
        j = _make_journal(tmp_path)
        j.write_event(
            "ingest", {"file_id": "readme.md", "original_tokens": 500, "compressed_tokens": 50}
        )
        j.write_event(
            "ingest", {"file_id": "main.py", "original_tokens": 300, "compressed_tokens": 30}
        )
        summary = j.recover()
        j.close()

        assert len(summary.ingested_files) == 2
        file_ids = [f["file_id"] for f in summary.ingested_files]
        assert "readme.md" in file_ids
        assert "main.py" in file_ids

    def test_recover_with_configure_event(self, tmp_path: Path) -> None:
        """The configuration comes from the configure event."""
        j = _make_journal(tmp_path)
        j.write_event(
            "configure",
            {"model_id": "gpt-3.5", "provider": "openai", "context_window_tokens": 4096},
        )
        summary = j.recover()
        j.close()

        assert summary.client_config is not None
        assert summary.client_config["model_id"] == "gpt-3.5"

    def test_recover_with_profile_event(self, tmp_path: Path) -> None:
        """The profile comes from the profile event."""
        j = _make_journal(tmp_path)
        j.write_event("profile", {"profile_name": "balanced"})
        summary = j.recover()
        j.close()

        assert summary.active_profile == "balanced"

    def test_recover_with_tool_calls(self, tmp_path: Path) -> None:
        j = _make_journal(tmp_path)
        j.write_event("tool_call", {"tool_name": "ingest_context"})
        j.write_event("tool_call", {"tool_name": "ingest_context"})
        j.write_event("tool_call", {"tool_name": "read_skeleton"})
        summary = j.recover()
        j.close()

        assert summary.tool_call_stats["ingest_context"] == 2
        assert summary.tool_call_stats["read_skeleton"] == 1

    def test_recover_total_tokens_saved(self, tmp_path: Path) -> None:
        """The saving of an event is the original size minus the compressed size."""
        j = _make_journal(tmp_path)
        j.write_event("ingest", {"file_id": "a", "original_tokens": 1000, "compressed_tokens": 100})
        j.write_event("ingest", {"file_id": "b", "original_tokens": 500, "compressed_tokens": 50})
        summary = j.recover()
        j.close()

        # (1,000 - 100) + (500 - 50) = 1,350
        assert summary.total_tokens_saved == 1350

    def test_recovered_savings_match_the_savings_report(self, tmp_path: Path) -> None:
        """An operation that made a text longer is a loss in both."""
        tracker = SavingsTracker("losses", storage_dir=tmp_path)
        tracker.record("ingest_context", 100, 150, file_id="short")
        tracker.record("ingest_context", 100, 90, file_id="long")
        summary = tracker._journal.recover()
        tracker._journal.close()
        assert summary.total_tokens_saved == tracker.get_report().total_tokens_saved == -40

    def test_last_configure_wins(self, tmp_path: Path) -> None:
        """The last of several configure events is used."""
        j = _make_journal(tmp_path)
        j.write_event(
            "configure",
            {"model_id": "old-model", "provider": "openai", "context_window_tokens": 4096},
        )
        j.write_event(
            "configure",
            {"model_id": "new-model", "provider": "anthropic", "context_window_tokens": 200000},
        )
        summary = j.recover()
        j.close()

        assert summary.client_config is not None
        assert summary.client_config["model_id"] == "new-model"

    def test_last_profile_event_wins(self, tmp_path: Path) -> None:
        """The last of several profile events is used."""
        j = _make_journal(tmp_path)
        j.write_event("profile", {"profile_name": "minimal"})
        j.write_event("profile", {"profile_name": "detailed"})
        summary = j.recover()
        j.close()

        assert summary.active_profile == "detailed"

    def test_multiple_ingests_all_listed(self, tmp_path: Path) -> None:
        j = _make_journal(tmp_path)
        for i in range(10):
            j.write_event(
                "ingest", {"file_id": f"file_{i}", "original_tokens": 100, "compressed_tokens": 10}
            )
        summary = j.recover()
        j.close()

        assert len(summary.ingested_files) == 10


class TestSessionIsolation:
    def test_session_isolation(self, tmp_path: Path) -> None:
        j1 = SessionJournal(session_id="session-A", storage_dir=tmp_path)
        j2 = SessionJournal(session_id="session-B", storage_dir=tmp_path)
        j1.write_event("configure", {"model_id": "claude"})
        summary_b = j2.recover()
        j1.close()
        j2.close()

        assert summary_b.event_count == 0
        assert summary_b.client_config is None


class TestPersistence:
    def test_close_and_reopen_persists_data(self, tmp_path: Path) -> None:
        j = _make_journal(tmp_path)
        j.write_event("profile", {"profile_name": "minimal"})
        j.close()

        j2 = _make_journal(tmp_path)
        summary = j2.recover()
        j2.close()

        assert summary.active_profile == "minimal"

    def test_auto_creates_directory(self, tmp_path: Path) -> None:
        nested_dir = tmp_path / "nested" / "deep"
        assert not nested_dir.exists()
        j = SessionJournal(session_id="new-session", storage_dir=nested_dir)
        j.close()
        assert nested_dir.exists()


class TestWALMode:
    def test_wal_mode_enabled(self, tmp_path: Path) -> None:
        j = _make_journal(tmp_path)
        row = j._conn.execute("PRAGMA journal_mode").fetchone()
        j.close()
        assert row is not None
        assert row[0] == "wal"


class TestContextDigest:
    def test_to_context_digest_format(self, tmp_path: Path) -> None:
        j = _make_journal(tmp_path, session_id="sess-digest-123")
        j.write_event("profile", {"profile_name": "balanced"})
        j.write_event(
            "ingest", {"file_id": "api/main.py", "original_tokens": 1000, "compressed_tokens": 150}
        )
        j.write_event("tool_call", {"tool_name": "read_skeleton"})
        summary = j.recover()
        j.close()

        digest = summary.to_context_digest()
        assert "sess-digest-123" in digest
        assert "850 tokens saved" in digest
        assert "balanced" in digest
        assert "api/main.py" in digest
        assert "read_skeleton:1" in digest

    def test_digest_bounds_large_session_metadata(self) -> None:
        summary = SessionSummary(
            session_id="session" * 100,
            ingested_files=[{"file_id": "file" * 1000} for _ in range(20)],
            active_profile="profile" * 1000,
            tool_call_stats={f"tool{i}" * 100: i for i in range(100)},
        )
        digest = summary.to_context_digest()
        assert len(digest) <= 800
        assert "session digest" in digest
        assert "+15 more" in digest
