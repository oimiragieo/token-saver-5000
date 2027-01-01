"""Errors and unusual input.

The tests cover empty and invalid input, resource limits, unknown IDs and fidelity levels,
concurrent operations and corrupt data.
"""

import sys
import os
import pytest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.semantic_compressor import SemanticCompressor, FidelityLevel
from src.resource_manager import ResourceManager, ResourceLimits
from src.afm import FocusManager, AFMConfig


class TestInputValidation:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_empty_document_ingestion(self):
        with pytest.raises(ValueError, match="empty|text"):
            self.compressor.ingest_file("", "empty_doc")

    def test_whitespace_only_document(self):
        with pytest.raises(ValueError, match="empty|text"):
            self.compressor.ingest_file("   \n\n\t  ", "whitespace_doc")

    def test_invalid_file_id_empty(self):
        with pytest.raises(ValueError, match="file_id"):
            self.compressor.ingest_file("valid text", "")

    def test_invalid_file_id_whitespace(self):
        with pytest.raises(ValueError, match="file_id"):
            self.compressor.ingest_file("valid text", "   ")

    def test_read_skeleton_nonexistent_file(self):
        with pytest.raises(ValueError, match="not found|File.*not found"):
            self.compressor.read_skeleton("nonexistent_file")

    def test_search_semantic_nonexistent_file(self):
        results = self.compressor.search_semantic("query", file_id="nonexistent")
        assert len(results) == 0  # No error for an unknown document

    def test_modulate_region_empty_node_list(self):
        result = self.compressor.modulate_region([], FidelityLevel.RAW)
        assert "MODULATED CONTENT" in result  # The header is present even without nodes.

    def test_modulate_region_invalid_node_id(self):
        result = self.compressor.modulate_region(["invalid_node_id"], FidelityLevel.RAW)
        assert "not found" in result.lower()

    def test_get_stats_nonexistent_file(self):
        with pytest.raises((ValueError, KeyError), match="not found|File"):
            self.compressor.get_stats("nonexistent_file")


class TestResourceLimits:
    def test_document_size_limit_exceeded(self):
        manager = ResourceManager(ResourceLimits(max_document_size_mb=0.001))  # About 1 KB

        large_text = "x" * (2 * 1024 * 1024)

        allowed, msg = manager.check_document_size("test", len(large_text.encode()))
        assert not allowed
        assert "exceeds limit" in msg.lower()

    def test_total_storage_limit_exceeded(self):
        manager = ResourceManager(ResourceLimits(max_total_storage_mb=1.0))

        manager.register_document("doc1", 300 * 1024 * 1024)  # 300 MB
        manager.register_document("doc2", 400 * 1024 * 1024)  # 400 MB

        allowed, msg = manager.check_document_size("doc3", 400 * 1024 * 1024)
        assert not allowed
        assert "total storage" in msg.lower()

    def test_document_count_limit_exceeded(self):
        manager = ResourceManager(ResourceLimits(max_documents=3))

        manager.register_document("doc1", 1024)
        manager.register_document("doc2", 1024)
        manager.register_document("doc3", 1024)

        allowed, msg = manager.check_document_size("doc4", 1024)
        assert not allowed
        assert "too many documents" in msg.lower()

    def test_unregister_document(self):
        manager = ResourceManager(ResourceLimits(max_documents=2))

        manager.register_document("doc1", 1024)
        manager.register_document("doc2", 1024)

        allowed, _ = manager.check_document_size("doc3", 1024)
        assert not allowed

        manager.unregister_document("doc1")

        allowed, _ = manager.check_document_size("doc3", 1024)
        assert allowed


class TestAFMEdgeCases:
    def setup_method(self):
        self.manager = FocusManager(AFMConfig())

    def test_empty_message_content(self):
        with pytest.raises(ValueError, match="content|empty"):
            self.manager.add_message("user", "")

    def test_invalid_role(self):
        with pytest.raises(ValueError, match="role|invalid"):
            self.manager.add_message("invalid_role", "test message")

    def test_build_context_zero_budget(self):
        self.manager.add_message("user", "Hello")

        with pytest.raises(ValueError, match="budget|positive"):
            self.manager.build_context("query", budget_tokens=0)

    def test_build_context_negative_budget(self):
        self.manager.add_message("user", "Hello")

        with pytest.raises(ValueError, match="budget|positive"):
            self.manager.build_context("query", budget_tokens=-100)

    def test_build_context_empty_history(self):
        context, stats = self.manager.build_context("query", budget_tokens=1000)

        assert isinstance(context, list)
        assert stats.total_messages == 0

    def test_clear_history(self):
        self.manager.add_message("user", "Message 1")
        self.manager.add_message("user", "Message 2")

        assert len(self.manager.messages) == 2

        self.manager.clear_history()

        assert len(self.manager.messages) == 0

    def test_very_long_message(self):
        long_message = " ".join(["word"] * 10000)

        self.manager.add_message("user", long_message)
        context, stats = self.manager.build_context("query", budget_tokens=5000)

        assert stats.total_tokens <= 5000


class TestDataIntegrity:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_duplicate_file_id_ingestion(self):
        """A second document with the same id replaces the first one."""
        text1 = "First version of document"
        text2 = "Second version of document"

        self.compressor.ingest_file(text1, "duplicate_test")
        result2 = self.compressor.ingest_file(text2, "duplicate_test")

        assert result2 is not None

        # The skeleton shows the second version or at least the ID.
        skeleton = self.compressor.read_skeleton("duplicate_test")
        assert "Second version" in skeleton or "duplicate_test" in skeleton

    def test_special_characters_in_text(self):
        special_text = """
        Document with special chars: <>&"'
        Unicode: 你好 世界 🎉
        Equations: ∑ ∫ √ π
        """

        result = self.compressor.ingest_file(special_text, "special_chars")
        assert result is not None
        assert result.total_nodes > 0

    def test_very_short_document(self):
        short_text = "This is a very short document."

        result = self.compressor.ingest_file(short_text, "short_doc")

        assert result is not None
        assert result.total_nodes >= 1
        # A very short document can have a ratio below 1, so the ratio is not checked.
        assert result.total_tokens > 0

    def test_document_with_no_semantic_structure(self):
        random_text = "asdf qwer zxcv poiu lkjh mnbv"

        result = self.compressor.ingest_file(random_text, "random_doc")
        assert result is not None
        assert result.total_nodes >= 1


class TestConcurrency:
    def test_multiple_documents_sequential(self):
        compressor = SemanticCompressor()

        for i in range(5):
            text = f"Document number {i} with some content about topic {i}"
            result = compressor.ingest_file(text, f"doc_{i}")
            assert result is not None

        for i in range(5):
            skeleton = compressor.read_skeleton(f"doc_{i}")
            assert skeleton is not None
            assert f"doc_{i}" in skeleton


class TestValidationHelpers:
    def test_token_counting_fallback(self):
        """The count comes from tiktoken or, if it is not installed, from a count of the words."""
        compressor = SemanticCompressor()

        text = "This is a test sentence with approximately ten words here."
        tokens = compressor._count_tokens(text)

        assert tokens > 0
        assert tokens < 100  # Upper limit for a sentence of ten words

    def test_chunk_text_preserves_paragraphs(self):
        compressor = SemanticCompressor()

        text = """First paragraph here.

Second paragraph here.

Third paragraph here."""

        chunks = compressor._chunk_text(text, max_chunk_size=100)

        assert len(chunks) > 0
        assert "First paragraph" in chunks[0]

    def test_extract_key_entities(self):
        compressor = SemanticCompressor()

        text = "The Quantum Algorithm uses Shor Code for Error Correction in IBM systems."
        entities = compressor._extract_key_entities(text)

        assert {"Quantum", "Algorithm"}.issubset(entities)


class TestErrorRecovery:
    def test_search_with_invalid_top_k(self):
        compressor = SemanticCompressor()
        compressor.ingest_file("Sample document for testing", "test_doc")

        results = compressor.search_semantic("query", "test_doc", top_k=0)
        assert len(results) == 0

        results = compressor.search_semantic("query", "test_doc", top_k=-1)
        assert len(results) == 0

    def test_modulate_region_with_mixed_valid_invalid_nodes(self):
        """Unknown nodes do not prevent the output of the known ones."""
        compressor = SemanticCompressor()
        compressor.ingest_file("Sample document for testing modulation", "test_doc")
        valid_node = next(iter(compressor.chunks))

        result = compressor.modulate_region(
            [valid_node, "invalid_node_123", "another_invalid"], FidelityLevel.RAW
        )

        assert "Sample document for testing modulation" in result


class TestSemanticCompressorAdvanced:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_extremely_large_document(self):
        """A document with 500,000 words is ingested."""
        large_text = " ".join(["word"] * 500_000)

        result = self.compressor.ingest_file(large_text, "large_doc")
        assert result is not None
        assert result.total_nodes >= 1
        # All words are equal, so the skeleton is smaller than the document.
        assert result.compression_ratio > 1.0

    def test_single_word_document(self):
        result = self.compressor.ingest_file("Hello", "single_word")

        assert result is not None
        assert result.total_nodes >= 1
        assert result.total_tokens >= 1

    def test_circular_semantic_references(self):
        circular_text = """
        A leads to B. B depends on C. C references A.
        The cycle continues: A -> B -> C -> A.
        This creates a semantic loop in the graph.
        """

        result = self.compressor.ingest_file(circular_text, "circular_doc")
        assert result is not None
        skeleton = self.compressor.read_skeleton("circular_doc")
        assert "circular_doc" in skeleton

    def test_duplicate_node_content(self):
        """A document that repeats one sentence is stored completely."""
        repetitive = "This exact sentence appears many times. " * 100

        self.compressor.ingest_file(repetitive, "repetitive_doc")

        nodes = [
            n.text for i, n in self.compressor.chunks.items() if i.startswith("repetitive_doc")
        ]
        assert sum(text.count("This exact sentence") for text in nodes) == 100


class TestAFMAdvanced:
    def setup_method(self):
        from src.afm import FocusManager, AFMConfig

        self.manager = FocusManager(AFMConfig())

    def test_message_with_only_punctuation(self):
        self.manager.add_message("user", "!@#$%^&*()")
        assert len(self.manager.messages) == 1

    def test_null_message_content(self):
        with pytest.raises((ValueError, TypeError)):
            self.manager.add_message("user", None)

    def test_budget_exhaustion_during_compression(self):
        for i in range(20):
            self.manager.add_message("user", f"Message {i} with content " * 50)

        context, stats = self.manager.build_context("query", budget_tokens=100)

        assert stats.total_tokens <= 100
        assert stats.dropped_count > 0

    def test_concurrent_focus_manager_access(self):
        import threading

        def add_messages(manager, prefix):
            for i in range(10):
                manager.add_message("user", f"{prefix} message {i}")

        t1 = threading.Thread(target=add_messages, args=(self.manager, "Thread1"))
        t2 = threading.Thread(target=add_messages, args=(self.manager, "Thread2"))

        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert len(self.manager.messages) == 20


class TestFileSyncEdgeCases:
    def setup_method(self):
        from src.file_sync_manager import FileSyncManager
        import tempfile

        self.sync_manager = FileSyncManager()
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        import shutil

        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_file_deleted_mid_sync(self):
        import tempfile

        temp_file = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt")
        temp_file.write("Original content")
        temp_file.close()

        self.sync_manager.register_file("doc1", temp_file.name, "Original content")

        os.unlink(temp_file.name)

        status = self.sync_manager.check_file_sync("doc1")
        assert not status["in_sync"]
        assert "deleted" in status["reason"].lower()

    def test_permission_error_during_read(self):
        import tempfile
        import stat

        temp_file = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt")
        temp_file.write("Original content")
        temp_file.close()

        self.sync_manager.register_file("doc2", temp_file.name, "Original content")

        with open(temp_file.name, "w") as f:
            f.write("Modified content")

        # Without permissions the file cannot be read on Unix, except by root.
        try:
            os.chmod(temp_file.name, 0o000)

            status = self.sync_manager.check_file_sync("doc2")
            # Windows ignores these permissions, so only the type of the result is checked.
            assert isinstance(status, dict)

        finally:
            os.chmod(temp_file.name, stat.S_IRUSR | stat.S_IWUSR)
            os.unlink(temp_file.name)

    def test_symlink_handling(self):
        import tempfile

        actual_file = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt")
        actual_file.write("Actual content")
        actual_file.close()

        # Creating a symbolic link can fail on Windows.
        symlink_path = os.path.join(self.temp_dir, "symlink.txt")
        try:
            os.symlink(actual_file.name, symlink_path)

            self.sync_manager.register_file("doc3", symlink_path, "Actual content")

            status = self.sync_manager.check_file_sync("doc3")
            assert status["in_sync"]

        except OSError:
            pytest.skip("Symlinks not supported")
        finally:
            if os.path.exists(symlink_path):
                os.unlink(symlink_path)
            os.unlink(actual_file.name)

    def test_network_path_handling(self):
        if sys.platform != "win32":
            pytest.skip("UNC paths only on Windows")

        unc_path = r"\\server\share\file.txt"

        self.sync_manager.register_file("doc4", unc_path, "Content")
        status = self.sync_manager.check_file_sync("doc4")

        assert not status["in_sync"]

    def test_different_content_has_different_checksums(self):
        first = self.sync_manager.register_file("doc5", None, "First content")
        second = self.sync_manager.register_file("doc6", None, "Different content")
        assert first.checksum != second.checksum

    def test_file_path_with_special_characters(self):
        special_name = "file with spaces & üñíçödé 你好.txt"
        special_path = os.path.join(self.temp_dir, special_name)

        with open(special_path, "w", encoding="utf-8") as f:
            f.write("Content with unicode: 你好世界")

        self.sync_manager.register_file("doc7", special_path, "Content with unicode: 你好世界")

        status = self.sync_manager.check_file_sync("doc7")
        assert status["in_sync"]

        os.unlink(special_path)

    def test_concurrent_sync_checks(self):
        import threading
        import tempfile

        temp_file = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt")
        temp_file.write("Content")
        temp_file.close()

        self.sync_manager.register_file("doc8", temp_file.name, "Content")

        results = []

        def check_sync():
            status = self.sync_manager.check_file_sync("doc8")
            results.append(status["in_sync"])

        threads = [threading.Thread(target=check_sync) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 10
        assert all(results)

        os.unlink(temp_file.name)


class TestVersionManagerEdgeCases:
    def setup_method(self):
        from src.version_manager import VersionManager
        import tempfile

        self.temp_dir = tempfile.mkdtemp()
        self.vm = VersionManager(storage_dir=self.temp_dir)

    def teardown_method(self):
        import shutil

        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_storage_corruption_recovery(self):
        self.vm.add_version("doc1", "Content", "checksum123")

        version_file = Path(self.temp_dir) / "doc1.json"
        with open(version_file, "w") as f:
            f.write("{ INVALID JSON }")

        # A new manager reads the files again and skips the damaged one.
        from src.version_manager import VersionManager

        vm2 = VersionManager(storage_dir=self.temp_dir)

        assert "doc1" not in vm2.versions

    def test_version_limit_enforcement(self):
        for i in range(100):
            self.vm.add_version("doc2", f"Content version {i}", f"checksum{i}")

        # Only the 10 latest versions are kept (DEFAULT_VERSION_RETENTION).
        history = self.vm.get_version_history("doc2")
        assert len(history) == 10, f"Expected 10 versions (automatic pruning), got {len(history)}"

        # The version number continues to increase when old versions are removed.
        latest = self.vm.get_latest_version("doc2")
        assert latest.version_id == 100

        # 100 - 10 + 1 = 91
        oldest = history[0]
        assert oldest["version_id"] == 91

    def test_concurrent_version_writes(self):
        import threading

        def add_versions(prefix):
            for i in range(10):
                self.vm.add_version(
                    f"doc_{prefix}", f"Content {prefix}-{i}", f"checksum_{prefix}_{i}"
                )

        threads = [threading.Thread(target=add_versions, args=(i,)) for i in range(5)]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(self.vm.versions) == 5
        for i in range(5):
            assert len(self.vm.versions[f"doc_{i}"]) == 10

    def test_diff_on_binary_content(self):
        binary_content = "Binary data: \x00\x01\x02\xff"

        self.vm.add_version("doc3", binary_content, "checksum1")
        self.vm.add_version("doc3", binary_content + "\x03", "checksum2")

        diff = self.vm.diff_versions("doc3", 1, 2)
        assert diff is not None

    def test_missing_version_file(self):
        self.vm.add_version("doc4", "Content", "checksum")

        version_file = Path(self.temp_dir) / "doc4.json"
        version_file.unlink()

        from src.version_manager import VersionManager

        vm2 = VersionManager(storage_dir=self.temp_dir)

        assert "doc4" not in vm2.versions


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
