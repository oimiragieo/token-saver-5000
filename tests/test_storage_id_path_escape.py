"""file_id and session_id cannot point outside their storage directory.

``Path`` replaces the whole path if the right operand is absolute, so absolute paths, drive
letters and UNC prefixes must be rejected as well as "..". The tests use the real validator,
the MCP validation hook, ``PersistenceManager`` and ``SessionJournal`` with real files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.persistence import PersistenceManager
from src.safe_identifier import validate_safe_storage_id
from src.semantic_compressor_types import SemanticNode
from src.session_journal import SessionJournal
from src.validation_hooks import validate_tool_input


class TestValidateSafeStorageId:
    """The validator accepts only allowed characters and relative paths."""

    def test_legit_relative_file_id_with_subdirs_accepted(self):
        assert (
            validate_safe_storage_id("docs/guides/foo/bar.md", "file_id", allow_subdirs=True)
            is None
        )

    def test_posix_absolute_path_rejected(self):
        error = validate_safe_storage_id("/etc/passwd", "file_id", allow_subdirs=True)
        assert error and "absolute" in error

    def test_leading_slash_without_full_absolute_semantics_rejected(self):
        error = validate_safe_storage_id("//etc/passwd", "file_id", allow_subdirs=True)
        assert error

    def test_windows_drive_letter_rejected(self):
        error = validate_safe_storage_id(
            "C:/Windows/System32/config", "file_id", allow_subdirs=True
        )
        assert error

    def test_windows_drive_letter_backslash_rejected(self):
        error = validate_safe_storage_id(
            r"C:\Windows\System32\config", "file_id", allow_subdirs=True
        )
        assert error

    def test_unc_path_rejected(self):
        error = validate_safe_storage_id(r"\\server\share\file", "file_id", allow_subdirs=True)
        assert error

    def test_dotdot_still_rejected(self):
        error = validate_safe_storage_id("../secret", "file_id", allow_subdirs=True)
        assert error

    def test_no_subdirs_mode_rejects_any_slash(self):
        error = validate_safe_storage_id("a/b", "session_id", allow_subdirs=False)
        assert error

    def test_no_subdirs_mode_accepts_simple_id(self):
        assert validate_safe_storage_id("session-A_1.2", "session_id", allow_subdirs=False) is None

    def test_no_subdirs_mode_rejects_absolute_path(self):
        error = validate_safe_storage_id("/etc/passwd", "session_id", allow_subdirs=False)
        assert error

    def test_empty_value_is_not_an_error(self):
        assert validate_safe_storage_id("", "file_id", allow_subdirs=True) is None


class TestIngestFileIdEscapeRejected:
    """The validation hook rejects the identifier before the handler is called."""

    def test_absolute_posix_path_rejected(self):
        errors = validate_tool_input("ingest_context", {"text": "hi", "file_id": "/etc/passwd"})
        assert errors

    def test_windows_drive_letter_rejected(self):
        errors = validate_tool_input(
            "ingest_context",
            {"text": "hi", "file_id": "C:/Windows/System32/config"},
        )
        assert errors

    def test_unc_path_rejected(self):
        errors = validate_tool_input(
            "ingest_context",
            {"text": "hi", "file_id": r"\\attacker\share\payload"},
        )
        assert errors

    def test_legit_relative_file_id_still_accepted(self):
        """The validation hook accepts a relative identifier with subdirectories."""
        assert (
            validate_tool_input(
                "ingest_context", {"text": "hi", "file_id": "docs/guides/foo/bar.md"}
            )
            == []
        )


class TestDeleteDocumentFileIdEscapeRejected:
    def test_absolute_path_rejected(self):
        errors = validate_tool_input("delete_document", {"file_id": "/etc/passwd"})
        assert errors

    def test_legit_file_id_accepted(self):
        assert validate_tool_input("delete_document", {"file_id": "src/auth.py"}) == []


class TestBatchIngestDocumentsFileIdEscapeRejected:
    def test_one_malicious_document_file_id_rejected(self):
        errors = validate_tool_input(
            "batch_ingest_documents",
            {
                "documents": [
                    {"file_id": "safe-doc", "text": "hi"},
                    {"file_id": "/etc/passwd", "text": "hi"},
                ]
            },
        )
        assert errors

    def test_all_legit_file_ids_accepted(self):
        errors = validate_tool_input(
            "batch_ingest_documents",
            {
                "documents": [
                    {"file_id": "safe-doc-1", "text": "hi"},
                    {"file_id": "safe/doc-2.md", "text": "hi"},
                ]
            },
        )
        assert errors == []


class TestPersistenceManagerRejectsEscapingFileId:
    """The tests use real files and the real path check."""

    def _manager(self, tmp_path: Path):
        from src.persistence import PersistenceManager

        return PersistenceManager(storage_dir=str(tmp_path / ".semantic_modulator_data"))

    def test_save_document_with_absolute_file_id_does_not_escape_documents_dir(self, tmp_path):
        pm = self._manager(tmp_path)
        outside_target = tmp_path / "outside.json"
        assert not outside_target.exists()

        malicious_file_id = str(tmp_path / "outside")
        result = pm.save_document(
            malicious_file_id,
            chunks={},
            graph_data={},
            metadata={},
        )

        assert result is False
        assert not outside_target.exists()
        assert list(pm.documents_dir.iterdir()) == []

    def test_load_document_with_absolute_file_id_returns_none(self, tmp_path):
        pm = self._manager(tmp_path)
        # A file outside documents_dir that must not be read.
        secret = tmp_path / "secret.json"
        secret.write_text('{"leaked": true}', encoding="utf-8")

        loaded = pm.load_document(str(tmp_path / "secret"))
        assert loaded is None

    def test_delete_document_with_absolute_file_id_does_not_touch_real_file(self, tmp_path):
        pm = self._manager(tmp_path)
        victim = tmp_path / "victim_graph.json"
        victim.write_text("{}", encoding="utf-8")

        malicious_file_id = str(tmp_path / "victim")
        result = pm.delete_document(malicious_file_id)

        assert result is False
        assert victim.exists()

    def test_legit_relative_file_id_still_saves_and_loads(self, tmp_path):
        pm = self._manager(tmp_path)
        ok = pm.save_document(
            "docs/guides/report",
            chunks={},
            graph_data={"nodes": []},
            metadata={"title": "t"},
        )
        assert ok is True
        loaded = pm.load_document("docs/guides/report")
        assert loaded is not None
        assert loaded["metadata"]["title"] == "t"


class TestSessionJournalRejectsUnsafeSessionId:
    """The constructor rejects the identifier before it opens the database."""

    def test_absolute_path_session_id_raises(self, tmp_path):
        malicious_session_id = str(tmp_path / "escape")
        with pytest.raises(ValueError):
            SessionJournal(session_id=malicious_session_id, storage_dir=tmp_path / "sessions")

    def test_traversal_session_id_raises(self, tmp_path):
        with pytest.raises(ValueError):
            SessionJournal(session_id="../../evil", storage_dir=tmp_path / "sessions")

    def test_slash_session_id_raises(self, tmp_path):
        with pytest.raises(ValueError):
            SessionJournal(session_id="a/b", storage_dir=tmp_path / "sessions")

    def test_legit_session_id_still_works(self, tmp_path):
        journal = SessionJournal(session_id="session-A_1", storage_dir=tmp_path / "sessions")
        try:
            journal.write_event(
                "ingest", {"file_id": "x", "original_tokens": 10, "compressed_tokens": 2}
            )
            assert journal.event_count() == 1
        finally:
            journal.close()

    def test_no_db_file_created_outside_storage_dir_for_traversal_attempt(self, tmp_path):
        storage_dir = tmp_path / "sessions"
        with pytest.raises(ValueError):
            SessionJournal(session_id="../escape", storage_dir=storage_dir)
        # No database was created in the parent directory.
        assert not (tmp_path / "escape.db").exists()


class TestIdsThatNameAnotherDocument:
    """The ids "./a.md", "x//a.md" and "a.md/" would share a file with "a.md"."""

    @pytest.mark.parametrize(
        ("file_id", "suggestion"),
        [
            ("./src/main.py", "'src/main.py'"),
            ("docs//guide.md", "'docs/guide.md'"),
            ("docs/./guide.md", "'docs/guide.md'"),
            ("notes/", "'notes'"),
            (".", "must not"),
        ],
    )
    def test_new_documents_with_such_an_id_are_rejected(self, file_id, suggestion):
        document = {"file_id": file_id, "text": "Some text for the document."}
        errors = validate_tool_input("ingest_context", document)
        assert len(errors) == 1 and suggestion in errors[0]
        errors = validate_tool_input("batch_ingest_documents", {"documents": [document]})
        assert len(errors) == 1 and suggestion in errors[0]

    @pytest.mark.parametrize("file_id", [".env", "src/.hidden/a.md", "a.b/c.d", "-", "a/b/c"])
    def test_other_ids_with_dots_and_slashes_are_valid(self, file_id):
        document = {"file_id": file_id, "text": "Some text for the document."}
        assert validate_tool_input("ingest_context", document) == []

    @pytest.mark.parametrize("file_id", ["./src/main.py", "docs//guide.md", "notes/", "plain"])
    def test_a_stored_document_keeps_its_id_after_a_restart(self, tmp_path, file_id):
        manager = PersistenceManager(storage_dir=str(tmp_path))
        manager.use_chromadb = False
        nodes = {f"{file_id}_n0": SemanticNode(f"{file_id}_n0", "text", np.ones(2), 1.0, {})}
        assert manager.save_document(file_id, nodes, {"nodes": [], "links": []}, {})

        manager = PersistenceManager(storage_dir=str(tmp_path))
        manager.use_chromadb = False
        assert manager.list_documents() == [file_id]
        loaded = manager.load_document(file_id)
        assert loaded is not None and list(loaded["chunks"]) == list(nodes)
        assert validate_tool_input("delete_document", {"file_id": file_id}) == []
        assert manager.delete_document(file_id)
        assert manager.list_documents() == []

    def test_a_wrong_id_in_a_file_is_ignored(self, tmp_path):
        manager = PersistenceManager(storage_dir=str(tmp_path))
        manager.use_chromadb = False
        for file_id in ("one", "two"):
            assert manager.save_document(file_id, {}, {"nodes": [], "links": []}, {})
        path = manager.documents_dir / "two.json"
        for wrong in ("one", "three", "../one", "scope__u=a__f=two", "", 3):
            path.write_text(json.dumps({**json.loads(path.read_text()), "file_id": wrong}))
            assert sorted(manager.list_documents()) == ["one", "two"]
