import os
import tempfile
import threading
import time


from src.file_sync_manager import FileSyncManager
from src.version_manager import VersionManager


class TestFileSyncManager:
    def setup_method(self):
        self.sync_manager = FileSyncManager()

    def test_register_file_with_path(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("Test content for sync")
            temp_path = f.name

        try:
            metadata = self.sync_manager.register_file(
                doc_id="test_doc", file_path=temp_path, content="Test content for sync"
            )

            assert metadata.doc_id == "test_doc"
            assert metadata.file_path == temp_path
            assert metadata.checksum is not None
            assert metadata.mtime is not None
            assert metadata.size_bytes > 0

            assert "test_doc" in self.sync_manager.file_metadata

        finally:
            os.unlink(temp_path)

    def test_register_file_text_only(self):
        metadata = self.sync_manager.register_file(
            doc_id="text_only", file_path=None, content="Just text, no file"
        )

        assert metadata.doc_id == "text_only"
        assert metadata.file_path is None
        assert metadata.checksum is not None
        assert metadata.mtime is None
        assert metadata.size_bytes == len("Just text, no file".encode("utf-8"))

    def test_check_file_sync_unchanged(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("Original content")
            temp_path = f.name

        try:
            self.sync_manager.register_file("unchanged_doc", temp_path, "Original content")

            status = self.sync_manager.check_file_sync("unchanged_doc")

            assert status["in_sync"] is True
            assert "unchanged" in status["reason"].lower()
            assert status["has_source_file"] is True

        finally:
            os.unlink(temp_path)

    def test_check_file_sync_modified(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("Original content")
            temp_path = f.name

        try:
            self.sync_manager.register_file("modified_doc", temp_path, "Original content")

            # The modification time must differ.
            time.sleep(0.1)

            with open(temp_path, "w") as f:
                f.write("Modified content")

            status = self.sync_manager.check_file_sync("modified_doc")

            assert status["in_sync"] is False
            assert "changed" in status["reason"].lower()
            assert status["has_source_file"] is True
            assert "current_checksum" in status
            assert "cached_checksum" in status
            assert status["current_checksum"] != status["cached_checksum"]

        finally:
            os.unlink(temp_path)

    def test_check_file_sync_deleted(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("Content")
            temp_path = f.name

        self.sync_manager.register_file("deleted_doc", temp_path, "Content")

        os.unlink(temp_path)

        status = self.sync_manager.check_file_sync("deleted_doc")

        assert status["in_sync"] is False
        assert "deleted" in status["reason"].lower()
        assert status["has_source_file"] is False

    def test_check_file_sync_text_only(self):
        self.sync_manager.register_file("text_doc", None, "Text content")

        status = self.sync_manager.check_file_sync("text_doc")

        assert status["in_sync"] is True
        assert "text-only" in status["reason"].lower()
        assert status["has_source_file"] is False

    def test_check_file_sync_unregistered(self):
        status = self.sync_manager.check_file_sync("nonexistent")

        assert status["in_sync"] is False
        assert "not registered" in status["reason"].lower()
        assert status["has_source_file"] is False

    def test_get_stale_documents(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f1:
            f1.write("Content 1")
            temp1 = f1.name

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f2:
            f2.write("Content 2")
            temp2 = f2.name

        try:
            self.sync_manager.register_file("doc1", temp1, "Content 1")
            self.sync_manager.register_file("doc2", temp2, "Content 2")

            time.sleep(0.1)
            with open(temp1, "w") as f:
                f.write("Modified content 1")

            stale = self.sync_manager.get_stale_documents()

            assert "doc1" in stale
            assert "doc2" not in stale

        finally:
            os.unlink(temp1)
            os.unlink(temp2)

    def test_get_sync_summary(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("Content")
            temp_path = f.name

        try:
            self.sync_manager.register_file("file_doc", temp_path, "Content")
            self.sync_manager.register_file("text_doc", None, "Text only")

            time.sleep(0.1)
            with open(temp_path, "w") as f:
                f.write("Modified")

            summary = self.sync_manager.get_sync_summary()

            assert summary["total_documents"] == 2
            assert summary["out_of_sync"] == 1
            assert summary["no_source_file"] == 1
            assert len(summary["details"]) == 2

        finally:
            os.unlink(temp_path)

    def test_update_metadata(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("Original")
            temp_path = f.name

        try:
            meta1 = self.sync_manager.register_file("update_doc", temp_path, "Original")
            checksum1 = meta1.checksum

            time.sleep(0.1)
            self.sync_manager.update_metadata("update_doc", temp_path, "Updated")

            meta2 = self.sync_manager.file_metadata["update_doc"]
            assert meta2.checksum != checksum1

        finally:
            os.unlink(temp_path)

    def test_remove_metadata(self):
        self.sync_manager.register_file("remove_doc", None, "Content")

        assert "remove_doc" in self.sync_manager.file_metadata

        self.sync_manager.remove_metadata("remove_doc")

        assert "remove_doc" not in self.sync_manager.file_metadata

    def test_export_import_metadata(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("Content")
            temp_path = f.name

        try:
            self.sync_manager.register_file("doc1", temp_path, "Content")
            self.sync_manager.register_file("doc2", None, "Text")

            exported = self.sync_manager.export_metadata()

            assert len(exported) == 2
            assert "doc1" in exported
            assert "doc2" in exported

            new_manager = FileSyncManager()
            new_manager.import_metadata(exported)

            assert len(new_manager.file_metadata) == 2
            assert new_manager.file_metadata["doc1"].checksum == exported["doc1"]["checksum"]

        finally:
            os.unlink(temp_path)

    def test_checksum_calculation(self):
        content = "Test content for checksum"
        checksum1 = self.sync_manager._calculate_checksum(content)

        checksum2 = self.sync_manager._calculate_checksum(content)
        assert checksum1 == checksum2

        checksum3 = self.sync_manager._calculate_checksum("Different content")
        assert checksum1 != checksum3

    def test_lru_eviction_on_max_entries(self):
        """The entries with the oldest ingestion time are evicted when max_entries is exceeded."""
        sync = FileSyncManager(max_entries=5)

        for i in range(7):
            time.sleep(0.01)
            sync.register_file(f"doc{i}", None, f"Content {i}")

        assert len(sync.file_metadata) == 5

        assert "doc0" not in sync.file_metadata
        assert "doc1" not in sync.file_metadata

        for i in range(2, 7):
            assert f"doc{i}" in sync.file_metadata

    def test_lru_eviction_unlimited(self):
        """max_entries=0 disables eviction."""
        sync = FileSyncManager(max_entries=0)

        for i in range(20):
            sync.register_file(f"doc{i}", None, f"Content {i}")

        assert len(sync.file_metadata) == 20

    def test_lru_eviction_stats(self):
        """approaching_limit is true above 90% of max_entries."""
        sync = FileSyncManager(max_entries=10)

        for i in range(8):
            sync.register_file(f"doc{i}", None, f"Content {i}")

        stats = sync.get_stats()

        assert stats["total_entries"] == 8
        assert stats["max_entries_limit"] == 10
        assert stats["approaching_limit"] is False  # 80%

        sync.register_file("doc8", None, "Content 8")
        sync.register_file("doc9", None, "Content 9")

        stats = sync.get_stats()
        assert stats["total_entries"] == 10
        assert stats["approaching_limit"] is True  # 100%

    def test_lru_eviction_preserves_newest(self):
        sync = FileSyncManager(max_entries=3)

        for i in range(5):
            time.sleep(0.01)
            sync.register_file(f"doc{i}", None, f"Content {i}")

        assert len(sync.file_metadata) == 3
        assert "doc2" in sync.file_metadata
        assert "doc3" in sync.file_metadata
        assert "doc4" in sync.file_metadata

    def test_get_stats_empty(self):
        sync = FileSyncManager(max_entries=100)
        stats = sync.get_stats()

        assert stats["total_entries"] == 0
        assert stats["max_entries_limit"] == 100
        assert stats["oldest_entry_time"] is None
        assert stats["newest_entry_time"] is None
        assert stats["approaching_limit"] is False

    def test_get_stats_with_entries(self):
        sync = FileSyncManager(max_entries=100)

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("A" * 1000)
            temp_path = f.name

        try:
            sync.register_file("doc1", temp_path, "A" * 1000)
            sync.register_file("doc2", None, "B" * 500)

            stats = sync.get_stats()

            assert stats["total_entries"] == 2
            assert stats["entries_with_source_file"] == 1
            assert stats["text_only_entries"] == 1
            assert stats["total_size_mb"] > 0
            assert stats["oldest_entry_time"] is not None
            assert stats["newest_entry_time"] is not None

        finally:
            os.unlink(temp_path)


class TestVersionManager:
    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.version_manager = VersionManager(storage_dir=self.temp_dir)

    def teardown_method(self):
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_add_version(self):
        # The path must be absolute, because add_version validates it.
        test_file_path = (
            os.path.abspath("/tmp/test_file.txt")
            if os.name != "nt"
            else os.path.abspath("C:\\temp\\test_file.txt")
        )

        version = self.version_manager.add_version(
            doc_id="test_doc",
            content="First version content",
            checksum="abc123",
            file_path=test_file_path,
            metadata={"author": "test"},
            compression_stats={"ratio": 5.0},
        )

        assert version.version_id == 1
        assert version.doc_id == "test_doc"
        assert version.content == "First version content"
        assert version.checksum == "abc123"
        assert version.file_path == test_file_path

    def test_add_multiple_versions(self):
        v1 = self.version_manager.add_version("doc", "Version 1", "check1")
        v2 = self.version_manager.add_version("doc", "Version 2", "check2")
        v3 = self.version_manager.add_version("doc", "Version 3", "check3")

        assert v1.version_id == 1
        assert v2.version_id == 2
        assert v3.version_id == 3
        assert len(self.version_manager.versions["doc"]) == 3

    def test_get_version(self):
        self.version_manager.add_version("doc", "V1", "c1")
        self.version_manager.add_version("doc", "V2", "c2")
        self.version_manager.add_version("doc", "V3", "c3")

        v2 = self.version_manager.get_version("doc", 2)

        assert v2 is not None
        assert v2.version_id == 2
        assert v2.content == "V2"

    def test_get_version_invalid(self):
        self.version_manager.add_version("doc", "V1", "c1")

        assert self.version_manager.get_version("nonexistent", 1) is None

        assert self.version_manager.get_version("doc", 99) is None
        assert self.version_manager.get_version("doc", 0) is None

    def test_get_latest_version(self):
        self.version_manager.add_version("doc", "V1", "c1")
        self.version_manager.add_version("doc", "V2", "c2")
        self.version_manager.add_version("doc", "V3", "c3")

        latest = self.version_manager.get_latest_version("doc")

        assert latest is not None
        assert latest.version_id == 3
        assert latest.content == "V3"

    def test_get_version_history(self):
        self.version_manager.add_version("doc", "V1" * 100, "c1")
        self.version_manager.add_version("doc", "V2" * 200, "c2")

        history = self.version_manager.get_version_history("doc")

        assert len(history) == 2
        assert history[0]["version_id"] == 1
        assert history[1]["version_id"] == 2
        assert history[0]["checksum"] == "c1"
        assert "content_length" in history[0]
        assert "timestamp" in history[0]

    def test_diff_versions(self):
        content1 = "Line 1\nLine 2\nLine 3\n"
        content2 = "Line 1\nModified Line 2\nLine 3\n"

        self.version_manager.add_version("doc", content1, "c1")
        self.version_manager.add_version("doc", content2, "c2")

        diff = self.version_manager.diff_versions("doc", 1, 2)

        assert diff is not None
        assert "-Line 2" in diff
        assert "+Modified Line 2" in diff

    def test_diff_versions_invalid(self):
        self.version_manager.add_version("doc", "V1", "c1")

        assert self.version_manager.diff_versions("doc", 1, 99) is None
        assert self.version_manager.diff_versions("nonexistent", 1, 2) is None

    def test_diff_with_current_file(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("Original content")
            temp_path = f.name

        try:
            self.version_manager.add_version("doc", "Original content", "c1", file_path=temp_path)

            with open(temp_path, "w") as f:
                f.write("Modified content on disk")

            diff = self.version_manager.diff_with_current_file("doc")

            assert diff is not None
            assert "-Original content" in diff
            assert "+Modified content on disk" in diff

        finally:
            os.unlink(temp_path)

    def test_diff_with_current_file_no_changes(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("Same content")
            temp_path = f.name

        try:
            self.version_manager.add_version("doc", "Same content", "c1", file_path=temp_path)

            diff = self.version_manager.diff_with_current_file("doc")

            assert diff is not None
            assert "No differences" in diff

        finally:
            os.unlink(temp_path)

    def test_get_all_documents(self):
        self.version_manager.add_version("doc1", "Content", "c1")
        self.version_manager.add_version("doc2", "Content", "c2")
        self.version_manager.add_version("doc3", "Content", "c3")

        all_docs = self.version_manager.get_all_documents()

        assert len(all_docs) == 3
        assert "doc1" in all_docs
        assert "doc2" in all_docs
        assert "doc3" in all_docs

    def test_delete_versions(self):
        self.version_manager.add_version("doc", "V1", "c1")
        self.version_manager.add_version("doc", "V2", "c2")

        assert "doc" in self.version_manager.versions

        self.version_manager.delete_versions("doc")

        assert "doc" not in self.version_manager.versions

    def test_get_stats(self):
        self.version_manager.add_version("doc1", "A" * 1000, "c1")
        self.version_manager.add_version("doc1", "B" * 2000, "c2")
        self.version_manager.add_version("doc2", "C" * 500, "c3")

        stats = self.version_manager.get_stats()

        assert stats["total_documents"] == 2
        assert stats["total_versions"] == 3
        assert stats["total_size_mb"] > 0
        assert stats["avg_versions_per_doc"] == 1.5

    def test_persistence_save_and_load(self):
        """Versions stay available after a restart."""
        self.version_manager.add_version("doc1", "Content 1", "c1")
        self.version_manager.add_version("doc1", "Content 2", "c2")

        new_manager = VersionManager(storage_dir=self.temp_dir)

        assert "doc1" in new_manager.versions
        assert len(new_manager.versions["doc1"]) == 2

        latest = new_manager.get_latest_version("doc1")
        assert latest.content == "Content 2"

    def test_automatic_pruning_on_add(self):
        """The oldest versions are deleted when a document has more than max_versions."""
        vm = VersionManager(storage_dir=self.temp_dir, max_versions=5)

        for i in range(8):
            vm.add_version("doc", f"Version {i}", f"checksum{i}")

        assert len(vm.versions["doc"]) == 5

        first_version = vm.versions["doc"][0]
        assert first_version.version_id == 4
        assert first_version.content == "Version 3"

        last_version = vm.versions["doc"][-1]
        assert last_version.version_id == 8
        assert last_version.content == "Version 7"

    def test_automatic_pruning_persists_to_disk(self):
        """Deleted versions do not return after a restart."""
        vm = VersionManager(storage_dir=self.temp_dir, max_versions=3)

        for i in range(5):
            vm.add_version("test_doc", f"Content {i}", f"check{i}")

        assert len(vm.versions["test_doc"]) == 3

        vm2 = VersionManager(storage_dir=self.temp_dir)

        assert len(vm2.versions["test_doc"]) == 3
        assert vm2.versions["test_doc"][0].version_id == 3
        assert vm2.versions["test_doc"][-1].version_id == 5

    def test_manual_pruning_single_document(self):
        # max_versions=0 disables automatic pruning.
        vm = VersionManager(storage_dir=self.temp_dir, max_versions=0)

        for i in range(15):
            vm.add_version("doc1", f"V{i}", f"c{i}")

        assert len(vm.versions["doc1"]) == 15

        vm.max_versions = 10
        pruned = vm.prune_old_versions("doc1")

        assert pruned["doc1"] == 5
        assert len(vm.versions["doc1"]) == 10
        assert vm.versions["doc1"][0].version_id == 6
        assert vm.versions["doc1"][-1].version_id == 15

    def test_manual_pruning_all_documents(self):
        # max_versions=0 disables automatic pruning.
        vm = VersionManager(storage_dir=self.temp_dir, max_versions=0)

        for i in range(10):
            vm.add_version("doc1", f"V{i}", f"c{i}")
        for i in range(7):
            vm.add_version("doc2", f"V{i}", f"c{i}")
        for i in range(3):
            vm.add_version("doc3", f"V{i}", f"c{i}")

        vm.max_versions = 5
        pruned = vm.prune_old_versions()

        assert pruned["doc1"] == 5
        assert pruned["doc2"] == 2
        assert "doc3" not in pruned  # below the limit

        assert len(vm.versions["doc1"]) == 5
        assert len(vm.versions["doc2"]) == 5
        assert len(vm.versions["doc3"]) == 3

    def test_pruning_with_unlimited_max_versions(self):
        """max_versions=0 disables pruning, including manual pruning."""
        vm = VersionManager(storage_dir=self.temp_dir, max_versions=0)

        for i in range(20):
            vm.add_version("doc", f"V{i}", f"c{i}")

        assert len(vm.versions["doc"]) == 20

        pruned = vm.prune_old_versions()
        assert len(pruned) == 0

    def test_pruning_stats(self):
        """No document needs pruning, because add_version prunes automatically."""
        vm = VersionManager(storage_dir=self.temp_dir, max_versions=5)

        for i in range(10):
            vm.add_version("doc1", "A" * 1000, f"c{i}")

        for i in range(3):
            vm.add_version("doc2", "B" * 500, f"c{i}")

        stats = vm.get_stats()

        assert stats["max_versions_limit"] == 5
        assert stats["docs_needing_pruning"] == 0
        assert stats["potential_savings_mb"] == 0

    def test_pruning_memory_efficiency(self):
        """The content of pruned versions does not stay in memory."""
        vm = VersionManager(storage_dir=self.temp_dir, max_versions=10)

        for i in range(50):
            content = f"Version {i} " * 100  # at least 1,000 bytes per version
            vm.add_version("doc", content, f"checksum{i}")

        assert len(vm.versions["doc"]) == 10

        total_size = sum(len(v.content.encode("utf-8")) for v in vm.versions["doc"])

        # Ten versions have about 11 KB, and 50 versions would have about 54 KB.
        assert total_size < 20000

    def test_pruning_preserves_version_ids(self):
        """Pruning does not renumber the remaining versions."""
        vm = VersionManager(storage_dir=self.temp_dir, max_versions=3)

        for i in range(7):
            vm.add_version("doc", f"Content {i}", f"check{i}")

        assert len(vm.versions["doc"]) == 3
        assert vm.versions["doc"][0].version_id == 5
        assert vm.versions["doc"][1].version_id == 6
        assert vm.versions["doc"][2].version_id == 7

        assert "Content 4" in vm.versions["doc"][0].content
        assert "Content 5" in vm.versions["doc"][1].content
        assert "Content 6" in vm.versions["doc"][2].content


class TestACEContextManager:
    def test_basic_add_and_get(self):
        from src.server import ACEContextManager

        manager = ACEContextManager(max_contexts=5)

        manager["ctx1"] = {"data": "value1"}
        manager["ctx2"] = {"data": "value2"}

        assert manager["ctx1"]["data"] == "value1"
        assert manager["ctx2"]["data"] == "value2"

        assert len(manager) == 2

    def test_automatic_lru_eviction(self):
        from src.server import ACEContextManager

        manager = ACEContextManager(max_contexts=3)

        for i in range(5):
            manager[f"ctx{i}"] = {"data": f"value{i}"}

        assert len(manager) == 3
        assert "ctx0" not in manager
        assert "ctx1" not in manager
        assert "ctx2" in manager
        assert "ctx3" in manager
        assert "ctx4" in manager

    def test_access_tracking_moves_to_end(self):
        """Reading a context counts as use."""
        from src.server import ACEContextManager

        manager = ACEContextManager(max_contexts=3)

        manager["ctx1"] = {"data": "v1"}
        manager["ctx2"] = {"data": "v2"}
        manager["ctx3"] = {"data": "v3"}

        _ = manager["ctx1"]

        manager["ctx4"] = {"data": "v4"}

        assert len(manager) == 3
        assert "ctx1" in manager  # used after ctx2
        assert "ctx2" not in manager  # least recently used
        assert "ctx3" in manager
        assert "ctx4" in manager

    def test_update_existing_key_moves_to_end(self):
        from src.server import ACEContextManager

        manager = ACEContextManager(max_contexts=3)

        manager["ctx1"] = {"data": "v1"}
        manager["ctx2"] = {"data": "v2"}
        manager["ctx3"] = {"data": "v3"}

        manager["ctx1"] = {"data": "updated"}

        manager["ctx4"] = {"data": "v4"}

        assert len(manager) == 3
        assert "ctx1" in manager  # used after ctx2
        assert manager["ctx1"]["data"] == "updated"
        assert "ctx2" not in manager  # least recently used
        assert "ctx3" in manager
        assert "ctx4" in manager

    def test_unlimited_mode(self):
        """max_contexts=0 disables eviction."""
        from src.server import ACEContextManager

        manager = ACEContextManager(max_contexts=0)

        for i in range(20):
            manager[f"ctx{i}"] = {"data": f"value{i}"}

        assert len(manager) == 20
        assert "ctx0" in manager
        assert "ctx19" in manager

    def test_get_stats(self):
        from src.server import ACEContextManager

        manager = ACEContextManager(max_contexts=5)

        manager["ctx1"] = {"data": "v1"}
        manager["ctx2"] = {"data": "v2"}
        manager["ctx3"] = {"data": "v3"}

        stats = manager.get_stats()

        assert stats["total_contexts"] == 3
        assert stats["max_contexts_limit"] == 5
        assert "ctx1" in stats["context_ids"]
        assert "ctx2" in stats["context_ids"]
        assert "ctx3" in stats["context_ids"]
        assert stats["approaching_limit"] is False  # 60%

    def test_approaching_limit_warning(self):
        """approaching_limit is true above 90% of max_contexts."""
        from src.server import ACEContextManager

        manager = ACEContextManager(max_contexts=10)

        for i in range(9):
            manager[f"ctx{i}"] = {"data": f"value{i}"}

        stats = manager.get_stats()
        assert stats["approaching_limit"] is False  # 90%

        manager["ctx10"] = {"data": "value10"}
        stats = manager.get_stats()
        assert stats["approaching_limit"] is True  # 100%

    def test_eviction_order(self):
        from src.server import ACEContextManager

        manager = ACEContextManager(max_contexts=5)

        for i in range(5):
            manager[f"ctx{i}"] = {"order": i}

        # These reads move both contexts to the end of the order.
        _ = manager["ctx0"]
        _ = manager["ctx2"]

        # The next three contexts evict ctx1, ctx3 and ctx4, in this order.
        manager["ctx5"] = {"order": 5}
        manager["ctx6"] = {"order": 6}
        manager["ctx7"] = {"order": 7}

        assert len(manager) == 5
        assert "ctx0" in manager
        assert "ctx1" not in manager
        assert "ctx2" in manager
        assert "ctx3" not in manager
        assert "ctx4" not in manager
        assert "ctx5" in manager
        assert "ctx6" in manager
        assert "ctx7" in manager

    def test_stats_unlimited_mode(self):
        from src.server import ACEContextManager

        manager = ACEContextManager(max_contexts=0)

        for i in range(5):
            manager[f"ctx{i}"] = {"data": f"value{i}"}

        stats = manager.get_stats()

        assert stats["total_contexts"] == 5
        assert stats["max_contexts_limit"] == "unlimited"
        assert stats["approaching_limit"] is False  # there is no limit


class TestIntegration:
    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.sync_manager = FileSyncManager()
        self.version_manager = VersionManager(storage_dir=self.temp_dir)

    def teardown_method(self):
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_full_workflow(self):
        """A changed file is detected, compared with its version and registered again."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("Original document content")
            temp_path = f.name

        try:
            sync_meta = self.sync_manager.register_file(
                "workflow_doc", temp_path, "Original document content"
            )

            self.version_manager.add_version(
                "workflow_doc", "Original document content", sync_meta.checksum, temp_path
            )

            sync_status = self.sync_manager.check_file_sync("workflow_doc")
            assert sync_status["in_sync"] is True

            time.sleep(0.1)
            with open(temp_path, "w") as f:
                f.write("Modified document content")

            sync_status = self.sync_manager.check_file_sync("workflow_doc")
            assert sync_status["in_sync"] is False

            diff = self.version_manager.diff_with_current_file("workflow_doc")
            assert "-Original document content" in diff
            assert "+Modified document content" in diff

            # Register the new content, as a refresh does.
            new_meta = self.sync_manager.register_file(
                "workflow_doc", temp_path, "Modified document content"
            )
            self.version_manager.add_version(
                "workflow_doc", "Modified document content", new_meta.checksum, temp_path
            )

            sync_status = self.sync_manager.check_file_sync("workflow_doc")
            assert sync_status["in_sync"] is True

            history = self.version_manager.get_version_history("workflow_doc")
            assert len(history) == 2

            version_diff = self.version_manager.diff_versions("workflow_doc", 1, 2)
            assert "-Original document content" in version_diff

        finally:
            os.unlink(temp_path)


class TestThreadSafety:
    def setup_method(self):
        self.sync_manager = FileSyncManager()
        self.errors = []  # exceptions in a thread do not fail the test by themselves

    def test_concurrent_register_file(self):
        def register_files(thread_id, count):
            try:
                for i in range(count):
                    doc_id = f"thread{thread_id}_doc{i}"
                    content = f"Content from thread {thread_id}, document {i}"
                    self.sync_manager.register_file(doc_id, None, content)
            except Exception as e:
                self.errors.append(f"Thread {thread_id}: {e}")

        threads = []
        for thread_id in range(10):
            t = threading.Thread(target=register_files, args=(thread_id, 20))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert len(self.errors) == 0, f"Errors occurred: {self.errors}"

        assert len(self.sync_manager.file_metadata) == 200

    def test_concurrent_check_sync(self):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            temp_path = f.name
            f.write("Test content")

        try:
            for i in range(50):
                self.sync_manager.register_file(
                    f"doc{i}",
                    temp_path if i % 2 == 0 else None,
                    "Test content",
                )

            def check_sync_repeatedly(thread_id, iterations):
                try:
                    for _ in range(iterations):
                        for i in range(50):
                            self.sync_manager.check_file_sync(f"doc{i}")
                except Exception as e:
                    self.errors.append(f"Thread {thread_id}: {e}")

            threads = []
            for thread_id in range(5):
                t = threading.Thread(target=check_sync_repeatedly, args=(thread_id, 100))
                threads.append(t)
                t.start()

            for t in threads:
                t.join()

            assert len(self.errors) == 0, f"Errors occurred: {self.errors}"

        finally:
            os.unlink(temp_path)

    def test_concurrent_mixed_operations(self):
        def register_worker(thread_id):
            try:
                for i in range(10):
                    self.sync_manager.register_file(
                        f"register_{thread_id}_{i}", None, f"Content {i}"
                    )
            except Exception as e:
                self.errors.append(f"Register thread {thread_id}: {e}")

        def check_worker(thread_id):
            try:
                for i in range(10):
                    self.sync_manager.check_file_sync(f"check_doc_{i}")
            except Exception as e:
                self.errors.append(f"Check thread {thread_id}: {e}")

        def remove_worker(thread_id):
            try:
                for i in range(10):
                    self.sync_manager.remove_metadata(f"remove_{thread_id}_{i}")
            except Exception as e:
                self.errors.append(f"Remove thread {thread_id}: {e}")

        def export_worker(thread_id):
            try:
                for _ in range(10):
                    self.sync_manager.export_metadata()
            except Exception as e:
                self.errors.append(f"Export thread {thread_id}: {e}")

        def get_summary_worker(thread_id):
            try:
                for _ in range(10):
                    self.sync_manager.get_sync_summary()
            except Exception as e:
                self.errors.append(f"Summary thread {thread_id}: {e}")

        for i in range(20):
            self.sync_manager.register_file(f"check_doc_{i}", None, f"Content {i}")

        threads = []

        for i in range(3):
            t = threading.Thread(target=register_worker, args=(i,))
            threads.append(t)

        for i in range(2):
            t = threading.Thread(target=check_worker, args=(i,))
            threads.append(t)

        for i in range(2):
            t = threading.Thread(target=remove_worker, args=(i,))
            threads.append(t)

        for i in range(2):
            t = threading.Thread(target=export_worker, args=(i,))
            threads.append(t)

        for i in range(2):
            t = threading.Thread(target=get_summary_worker, args=(i,))
            threads.append(t)

        for t in threads:
            t.start()

        for t in threads:
            t.join()

        assert len(self.errors) == 0, f"Errors occurred: {self.errors}"

    def test_concurrent_iteration_safety(self):
        """Changes during an iteration do not cause "dictionary changed size during iteration"."""

        for i in range(100):
            self.sync_manager.register_file(f"doc{i}", None, f"Content {i}")

        def modifier_thread():
            try:
                for i in range(50):
                    self.sync_manager.register_file(f"new_doc{i}", None, "New content")
                    self.sync_manager.remove_metadata(f"doc{i}")
            except Exception as e:
                self.errors.append(f"Modifier: {e}")

        def iterator_thread(thread_id):
            try:
                for _ in range(20):
                    self.sync_manager.get_stale_documents()
                    self.sync_manager.get_sync_summary()
                    self.sync_manager.export_metadata()
            except Exception as e:
                self.errors.append(f"Iterator {thread_id}: {e}")

        threads = []

        t = threading.Thread(target=modifier_thread)
        threads.append(t)

        for i in range(5):
            t = threading.Thread(target=iterator_thread, args=(i,))
            threads.append(t)

        for t in threads:
            t.start()

        for t in threads:
            t.join()

        assert len(self.errors) == 0, f"Errors occurred: {self.errors}"


def test_checksums_work_where_md5_is_blocked_for_security_purposes(monkeypatch):
    """A system in FIPS mode accepts MD5 only with usedforsecurity=False."""
    import hashlib

    original = hashlib.md5

    def restricted(data, *, usedforsecurity=True):
        if usedforsecurity:
            raise ValueError("disabled for FIPS")
        return original(data, usedforsecurity=False)

    monkeypatch.setattr(hashlib, "md5", restricted)

    assert FileSyncManager().compute_checksum("text") == original(b"text").hexdigest()


def test_refreshed_document_keeps_its_source():
    manager = FileSyncManager()
    manager.register_file("doc", None, "old", source_type="github", source_id="docs")
    manager.update_metadata("doc", None, "new")
    metadata = manager.file_metadata["doc"]
    assert (metadata.source_type, metadata.source_id) == ("github", "docs")
    assert metadata.checksum == manager.compute_checksum("new")
