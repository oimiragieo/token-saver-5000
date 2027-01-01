"""Versions, comparisons with the current file, damaged files and statistics of VersionManager."""

import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from unittest.mock import patch
import pytest

from src.version_manager import VersionManager


class TestVersionManager:
    def _make_vm(self, tmp_path):
        from src.version_manager import VersionManager

        return VersionManager(storage_dir=str(tmp_path / "versions"))

    def test_add_version_relative_path_raises(self, tmp_path):
        vm = self._make_vm(tmp_path)
        with pytest.raises(ValueError, match="Security violation"):
            vm.add_version("doc1", "content", "abc123", file_path="relative/path.txt")

    def test_get_latest_content_none(self, tmp_path):
        vm = self._make_vm(tmp_path)
        assert vm.get_latest_content("nonexistent") is None

    def test_get_latest_content_exists(self, tmp_path):
        vm = self._make_vm(tmp_path)
        vm.add_version("doc1", "hello", "abc789", file_path=None)
        assert vm.get_latest_content("doc1") == "hello"

    def test_diff_no_cached_version(self, tmp_path):
        vm = self._make_vm(tmp_path)
        result = vm.diff_with_current_file("doc1")
        assert "No cached versions" in result

    def test_diff_specified_version_not_found(self, tmp_path):
        vm = self._make_vm(tmp_path)
        vm.add_version("doc1", "content", "abc123", file_path=None)
        result = vm.diff_with_current_file("doc1", cached_version_id=999)
        assert "not found" in result

    def test_diff_no_file_path(self, tmp_path):
        vm = self._make_vm(tmp_path)
        vm.add_version("doc1", "content", "abc123", file_path=None)
        result = vm.diff_with_current_file("doc1")
        assert "No source file path" in result

    def test_diff_no_content(self, tmp_path):
        vm = self._make_vm(tmp_path)
        vm.add_version("doc1", "", "empty123", file_path=os.path.abspath(__file__))
        result = vm.diff_with_current_file("doc1")
        assert "empty" in result

    def test_diff_file_not_on_disk(self, tmp_path):
        vm = self._make_vm(tmp_path)
        vm.add_version("doc1", "content", "abc123", file_path=str(tmp_path / "missing.txt"))
        result = vm.diff_with_current_file("doc1")
        assert "not found" in result

    def test_diff_permission_error(self, tmp_path):
        vm = self._make_vm(tmp_path)
        f = tmp_path / "perm.txt"
        f.write_text("original")
        vm.add_version("doc1", "content", "abc123", file_path=str(f))

        with patch("builtins.open", side_effect=PermissionError("denied")):
            result = vm.diff_with_current_file("doc1")
        assert "Permission denied" in result

    def test_diff_unicode_error(self, tmp_path):
        vm = self._make_vm(tmp_path)
        f = tmp_path / "enc.txt"
        f.write_text("original")
        vm.add_version("doc1", "content", "abc123", file_path=str(f))

        with patch("builtins.open", side_effect=UnicodeDecodeError("utf-8", b"", 0, 1, "bad")):
            result = vm.diff_with_current_file("doc1")
        assert "Encoding error" in result

    @pytest.mark.asyncio
    async def test_delete_versions_async(self, tmp_path):
        vm = self._make_vm(tmp_path)
        vm.add_version("doc1", "content", "abc123", file_path=None)
        await vm.delete_versions_async("doc1")
        assert "doc1" not in vm.versions

    def test_save_all_versions_no_doc(self, tmp_path):
        vm = self._make_vm(tmp_path)
        vm._save_all_versions("nonexistent")  # An unknown document is not an error.

    def test_load_index_corrupt_file(self, tmp_path):
        vm = self._make_vm(tmp_path)
        bad_file = vm.storage_dir / "bad.json"
        bad_file.write_text("NOT JSON")
        vm._load_index()  # A damaged file is not an error.

    def test_get_stats(self, tmp_path):
        vm = self._make_vm(tmp_path)
        vm.add_version("doc1", "hello world", "abc456", file_path=None)
        stats = vm.get_stats()
        assert stats["total_documents"] == 1
        assert stats["total_versions"] == 1


def test_versions_are_found_by_number_after_old_ones_are_removed(tmp_path):
    manager = VersionManager(storage_dir=str(tmp_path), max_versions=3)
    for number in range(1, 7):
        manager.add_version("doc", f"content {number}\n", checksum=f"{number:032d}")
    assert [manager.get_version("doc", number) for number in (0, 1, 3, 7)] == [None] * 4
    assert manager.get_version("doc", 5).content == "content 5\n"
    diff = manager.diff_versions("doc", 4, 6)
    assert "-content 4" in diff and "+content 6" in diff
    assert "Available versions: 4, 5, 6" in manager.diff_with_current_file("doc", 2)


def test_start_message_names_the_default_directory(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path))
    with caplog.at_level("INFO", logger="version_manager"):
        manager = VersionManager()

    assert str(manager.storage_dir) in caplog.text


def test_prune_waits_for_other_changes(tmp_path):
    manager = VersionManager(storage_dir=str(tmp_path), max_versions=5)
    for number in range(4):
        manager.add_version("doc", f"text {number}", f"sum{number}")
    manager.max_versions = 2

    with ThreadPoolExecutor(max_workers=1) as pool:
        with manager._lock:
            pruned = pool.submit(manager.prune_old_versions)
            with pytest.raises(FutureTimeoutError):
                pruned.result(timeout=0.2)
        assert pruned.result(timeout=10) == {"doc": 2}
    assert [version["version_id"] for version in manager.get_version_history("doc")] == [3, 4]
