"""file sync manager — consolidated from coverage_boost1-4/4b (backlog N10 re-filing).

Moved verbatim (byte-for-byte class bodies); nothing reworded.
"""

from unittest.mock import MagicMock
import pytest


class TestFileSyncManager:
    def test_register_file_relative_path_raises(self):
        from src.file_sync_manager import FileSyncManager

        fsm = FileSyncManager()
        with pytest.raises(ValueError, match="Security violation"):
            fsm.register_file("doc1", "content", "relative/path.txt")

    def test_get_file_diff_no_metadata(self):
        from src.file_sync_manager import FileSyncManager

        fsm = FileSyncManager()
        assert fsm.get_file_diff("nonexistent") is None

    def test_get_file_diff_no_version_manager(self, tmp_path):
        from src.file_sync_manager import FileSyncManager

        fsm = FileSyncManager()

        f = tmp_path / "test.txt"
        f.write_text("content")
        fsm.register_file("doc1", str(f), "content")

        result = fsm.get_file_diff("doc1")
        assert "WARN" in result

    def test_get_file_diff_with_version_manager(self, tmp_path):
        from src.file_sync_manager import FileSyncManager

        fsm = FileSyncManager()

        f = tmp_path / "test.txt"
        f.write_text("content")
        fsm.register_file("doc1", str(f), "content")

        vm = MagicMock()
        vm.diff_with_current_file.return_value = "no changes"
        result = fsm.get_file_diff("doc1", version_manager=vm)
        assert result == "no changes"

    def test_get_file_diff_exception(self, tmp_path):
        from src.file_sync_manager import FileSyncManager

        fsm = FileSyncManager()

        f = tmp_path / "test.txt"
        f.write_text("content")
        fsm.register_file("doc1", str(f), "content")

        vm = MagicMock()
        vm.diff_with_current_file.side_effect = Exception("boom")
        result = fsm.get_file_diff("doc1", version_manager=vm)
        assert result is None

    def test_check_sync_mtime_changed_content_same(self, tmp_path):
        from src.file_sync_manager import FileSyncManager

        fsm = FileSyncManager()

        f = tmp_path / "test.txt"
        f.write_text("content")
        fsm.register_file("doc1", str(f), "content")

        # Simulate mtime change
        fsm.file_metadata["doc1"].mtime = 0

        result = fsm.check_file_sync("doc1")
        assert result["in_sync"] is True
