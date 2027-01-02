"""Tests for the MCP handlers of file synchronization."""

import json
import os
import pytest
import tempfile
from unittest.mock import Mock, AsyncMock, patch
from src.identity_scope import compose_scoped_file_id
from src.handlers.file_sync_handlers import (
    handle_check_file_sync,
    handle_diff_cached_file,
    handle_refresh_document,
    handle_get_version_history,
)
from src.types import HandlerContext
from src.file_sync_manager import FileSyncManager, FileMetadata
from src.path_validator import PathValidator
from src.version_manager import VersionManager
from src.semantic_compressor import SemanticCompressor


class TestHandleCheckFileSync:
    @pytest.fixture
    def mock_context(self):
        sync_manager = Mock()
        # The handler uses the `in` operator, which a Mock does not support.
        sync_manager.file_metadata = {
            "test_doc": FileMetadata(
                doc_id="test_doc",
                file_path="/path/to/file.txt",
                checksum="abc123",
                mtime=1234567890.0,
                ingestion_time=1234567890.0,
                size_bytes=1000,
            )
        }
        context: HandlerContext = {
            "sync_manager": sync_manager,
            "validate_file_id": lambda file_id, must_exist=False: None,
            "compressor": Mock(),
            "version_manager": Mock(),
            "persistence": Mock(),
            "save_file_sync_metadata": Mock(),
        }
        return context

    @pytest.mark.asyncio
    async def test_check_file_sync_in_sync(self, mock_context):
        import json

        mock_context["sync_manager"].check_file_sync.return_value = {
            "in_sync": True,
            "reason": "File unchanged (checksum match)",
        }

        result = await handle_check_file_sync(mock_context, {"file_id": "test_doc"})

        data = json.loads(result)
        assert data["file_id"] == "test_doc"
        assert data["in_sync"] is True
        assert "checksum match" in data["reason"]

    @pytest.mark.asyncio
    async def test_check_file_sync_out_of_sync(self, mock_context):
        import json

        mock_context["sync_manager"].check_file_sync.return_value = {
            "in_sync": False,
            "reason": "File modified (checksum mismatch)",
            "file_path": "/path/to/file.txt",
            "cached_checksum": "abc123def456",
            "current_checksum": "xyz789ghi012",
            "cached_mtime": 1234567890.0,
            "current_mtime": 1234567900.0,
        }

        result = await handle_check_file_sync(mock_context, {"file_id": "test_doc"})

        data = json.loads(result)
        assert data["file_id"] == "test_doc"
        assert data["in_sync"] is False
        assert "checksum mismatch" in data["reason"]
        assert data["file_path"] == "/path/to/file.txt"
        assert data["cached_checksum"] == "abc123def456"
        assert data["current_checksum"] == "xyz789ghi012"

    @pytest.mark.asyncio
    async def test_check_file_sync_with_timestamps(self, mock_context):
        """The modification times are also returned as formatted text."""
        import json

        mock_context["sync_manager"].check_file_sync.return_value = {
            "in_sync": False,
            "reason": "File modified",
            "cached_mtime": 1609459200.0,  # 2021-01-01 00:00:00 UTC
            "current_mtime": 1609545600.0,  # 2021-01-02 00:00:00 UTC
        }

        result = await handle_check_file_sync(mock_context, {"file_id": "test_doc"})

        data = json.loads(result)
        assert data["in_sync"] is False
        assert "cached_time" in data
        assert "current_time" in data

    @pytest.mark.asyncio
    async def test_check_file_sync_invalid_file_id(self, mock_context):
        mock_context["sync_manager"].file_metadata = {}

        with pytest.raises(ValueError, match="not found"):
            await handle_check_file_sync(mock_context, {"file_id": "nonexistent"})

    @pytest.mark.asyncio
    async def test_check_file_sync_scoped_file_id(self, mock_context):
        """The lookup uses the scoped ID, and the result contains the ID of the request."""
        import json

        scoped_file_id = compose_scoped_file_id("test_doc", workspace_id="acme")
        mock_context["sync_manager"].file_metadata = {
            scoped_file_id: FileMetadata(
                doc_id=scoped_file_id,
                file_path="/path/to/file.txt",
                checksum="abc123",
                mtime=1234567890.0,
                ingestion_time=1234567890.0,
                size_bytes=1000,
            )
        }
        mock_context["sync_manager"].check_file_sync.return_value = {
            "in_sync": True,
            "reason": "File unchanged",
        }

        result = await handle_check_file_sync(
            mock_context, {"file_id": "test_doc", "workspace_id": "acme"}
        )

        data = json.loads(result)
        assert data["file_id"] == "test_doc"
        mock_context["sync_manager"].check_file_sync.assert_called_once_with(scoped_file_id)


class TestHandleDiffCachedFile:
    @pytest.fixture
    def mock_context(self):
        sync_manager = Mock()
        sync_manager.file_metadata = {}
        version_manager = Mock()
        version_manager.diff_with_current_file_async = AsyncMock()
        context: HandlerContext = {
            "sync_manager": sync_manager,
            "version_manager": version_manager,
            "validate_file_id": lambda file_id, must_exist=False: None,
            "compressor": Mock(),
            "persistence": Mock(),
            "save_file_sync_metadata": Mock(),
        }
        return context

    @pytest.mark.asyncio
    async def test_diff_cached_file_success(self, mock_context):
        file_id = "test_doc"
        mock_context["sync_manager"].file_metadata[file_id] = FileMetadata(
            doc_id=file_id,
            file_path="/path/to/file.txt",
            checksum="abc123",
            mtime=1234567890.0,
            ingestion_time=1234567890.0,
            size_bytes=1000,
        )
        mock_context["version_manager"].diff_with_current_file_async.return_value = """
--- a/file.txt
+++ b/file.txt
@@ -1,3 +1,3 @@
 Line 1
-Line 2 (old)
+Line 2 (new)
 Line 3
"""

        result = await handle_diff_cached_file(mock_context, {"file_id": file_id})

        assert "---" in result
        assert "+++" in result
        assert "Line 2 (old)" in result
        assert "Line 2 (new)" in result
        mock_context["version_manager"].diff_with_current_file_async.assert_called_once_with(
            file_id, context_lines=3
        )

    @pytest.mark.asyncio
    async def test_diff_cached_file_custom_context_lines(self, mock_context):
        file_id = "test_doc"
        mock_context["sync_manager"].file_metadata[file_id] = FileMetadata(
            doc_id=file_id,
            file_path="/path/to/file.txt",
            checksum="abc123",
            mtime=1234567890.0,
            ingestion_time=1234567890.0,
            size_bytes=1000,
        )
        mock_context["version_manager"].diff_with_current_file_async.return_value = "diff output"

        await handle_diff_cached_file(mock_context, {"file_id": file_id, "context_lines": 5})

        mock_context["version_manager"].diff_with_current_file_async.assert_called_once_with(
            file_id, context_lines=5
        )

    @pytest.mark.asyncio
    async def test_diff_cached_file_no_source_file(self, mock_context):
        file_id = "test_doc"

        result = await handle_diff_cached_file(mock_context, {"file_id": file_id})

        assert "[ERROR]" in result
        assert "File sync not enabled" in result
        assert "no source file registered" in result
        assert "Ingest the document again with file_path" in result

    @pytest.mark.asyncio
    async def test_diff_cached_file_no_version_history(self, mock_context):
        file_id = "test_doc"
        mock_context["sync_manager"].file_metadata[file_id] = FileMetadata(
            doc_id=file_id,
            file_path="/path/to/file.txt",
            checksum="abc123",
            mtime=1234567890.0,
            ingestion_time=1234567890.0,
            size_bytes=1000,
        )
        mock_context["version_manager"].diff_with_current_file_async.return_value = None

        result = await handle_diff_cached_file(mock_context, {"file_id": file_id})

        assert "[ERROR]" in result
        assert "Unexpected error generating diff" in result

    @pytest.mark.asyncio
    async def test_diff_cached_file_scoped_file_id(self, mock_context):
        """The version history is looked up by the scoped ID."""
        scoped_file_id = compose_scoped_file_id("test_doc", workspace_id="acme")
        mock_context["sync_manager"].file_metadata[scoped_file_id] = FileMetadata(
            doc_id=scoped_file_id,
            file_path="/path/to/file.txt",
            checksum="abc123",
            mtime=1234567890.0,
            ingestion_time=1234567890.0,
            size_bytes=1000,
        )
        mock_context["version_manager"].diff_with_current_file_async.return_value = "diff output"

        await handle_diff_cached_file(mock_context, {"file_id": "test_doc", "workspace_id": "acme"})

        mock_context["version_manager"].diff_with_current_file_async.assert_called_once_with(
            scoped_file_id, context_lines=3
        )


class TestHandleRefreshDocument:
    @pytest.fixture
    def temp_file(self):
        fd, path = tempfile.mkstemp(suffix=".txt")
        os.write(fd, b"Test content v1\n")
        os.close(fd)
        yield path
        if os.path.exists(path):
            os.unlink(path)

    @pytest.fixture
    def mock_context(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sync_manager = FileSyncManager()
            version_manager = VersionManager(storage_dir=temp_dir + "/versions")
            compressor = Mock()
            persistence = Mock()

            skeleton_mock = Mock()
            skeleton_mock.total_tokens = 100
            skeleton_mock.skeleton_tokens = 20
            skeleton_mock.compression_ratio = 5.0
            compressor.ingest_file.return_value = skeleton_mock
            compressor.graphs = {"test_doc": Mock()}
            compressor.chunks = {}
            compressor.file_metadata = {}

            context: HandlerContext = {
                "sync_manager": sync_manager,
                "version_manager": version_manager,
                "compressor": compressor,
                "persistence": persistence,
                "validate_file_id": lambda file_id, must_exist=False: None,
                "save_file_sync_metadata": Mock(),
            }
            yield context

    @pytest.mark.asyncio
    async def test_refresh_document_success(self, mock_context, temp_file):
        from unittest.mock import AsyncMock

        file_id = "test_doc"
        sync_manager = mock_context["sync_manager"]
        with open(temp_file, encoding="utf-8") as f:
            content = f.read()
        sync_manager.register_file(file_id, temp_file, content)

        skeleton_mock = Mock()
        skeleton_mock.total_tokens = 100
        skeleton_mock.skeleton_tokens = 20
        skeleton_mock.compression_ratio = 5.0
        mock_context["compressor"].ingest_file_async = AsyncMock(return_value=skeleton_mock)

        result = await handle_refresh_document(mock_context, {"file_id": file_id})

        assert result.startswith(f"[OK] Refreshed '{file_id}' from {temp_file}\n")
        assert file_id in result
        assert "100" in result  # tokens of the document
        assert "20" in result  # tokens of the skeleton

        history = mock_context["version_manager"].get_version_history(file_id)
        assert len(history) == 1

    @pytest.mark.asyncio
    async def test_refresh_document_no_source_file(self, mock_context):
        file_id = "test_doc"

        result = await handle_refresh_document(mock_context, {"file_id": file_id})

        assert "[ERROR]" in result
        assert "File sync not enabled" in result

    @pytest.mark.asyncio
    async def test_refresh_document_text_only_ingestion(self, mock_context):
        """A document that was ingested as text has no file to read."""
        file_id = "test_doc"
        sync_manager = mock_context["sync_manager"]
        sync_manager.register_file(file_id, None, "text only content")

        result = await handle_refresh_document(mock_context, {"file_id": file_id})

        assert "[ERROR]" in result
        assert "no source file" in result
        assert "has no source file" in result

    @pytest.mark.asyncio
    async def test_refresh_document_file_read_error(self, mock_context):
        # The file does not exist.
        file_id = "test_doc"
        sync_manager = mock_context["sync_manager"]
        nonexistent_path = (
            os.path.abspath("/tmp/nonexistent/path.txt")
            if os.name != "nt"
            else os.path.abspath("C:\\temp\\nonexistent\\path.txt")
        )
        sync_manager.register_file(file_id, nonexistent_path, "dummy content")

        result = await handle_refresh_document(mock_context, {"file_id": file_id})

        assert "[ERROR]" in result
        assert "Error reading source file" in result
        assert "nonexistent" in result.lower() or "path.txt" in result
        assert "was moved or deleted" in result

    @pytest.mark.asyncio
    async def test_refresh_document_rejects_path_outside_validator(self, tmp_path):
        """The stored path is validated again before the file is read.

        Otherwise a path that is outside the allowed directories could be read after ingestion.
        """
        allowed_dir = tmp_path / "allowed"
        allowed_dir.mkdir()
        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("outside content", encoding="utf-8")

        sync_manager = FileSyncManager()
        file_id = "traversal_doc"
        sync_manager.register_file(file_id, str(outside_file), "outside content")

        compressor = Mock()
        skeleton_mock = Mock()
        skeleton_mock.total_tokens = 10
        skeleton_mock.skeleton_tokens = 2
        skeleton_mock.compression_ratio = 5.0
        compressor.ingest_file_async = Mock(return_value=skeleton_mock)
        compressor.graphs = {file_id: Mock()}
        compressor.chunks = {}
        compressor.file_metadata = {}

        context: HandlerContext = {
            "sync_manager": sync_manager,
            "version_manager": VersionManager(storage_dir=str(tmp_path / "versions")),
            "compressor": compressor,
            "persistence": Mock(),
            "validate_file_id": lambda file_id, must_exist=False: None,
            "path_validator": PathValidator(allowed_base_dirs=[str(allowed_dir.resolve())]),
        }

        result = await handle_refresh_document(context, {"file_id": file_id})

        assert "[ERROR]" in result
        assert "Invalid source file path" in result
        compressor.ingest_file_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_refresh_document_ingestion_error(self, mock_context, temp_file):
        from unittest.mock import AsyncMock

        file_id = "test_doc"
        sync_manager = mock_context["sync_manager"]
        with open(temp_file, encoding="utf-8") as f:
            content = f.read()
        sync_manager.register_file(file_id, temp_file, content)

        mock_context["compressor"].ingest_file_async = AsyncMock(
            side_effect=ValueError("Invalid content")
        )

        result = await handle_refresh_document(mock_context, {"file_id": file_id})

        assert "[ERROR]" in result
        assert "Error re-ingesting document" in result
        assert "Invalid content" in result

    @pytest.mark.asyncio
    async def test_refresh_document_scoped_file_id(self, mock_context, temp_file):
        """The document is read, ingested and versioned under its scoped ID."""
        scoped_file_id = compose_scoped_file_id("test_doc", workspace_id="acme")
        sync_manager = mock_context["sync_manager"]
        with open(temp_file, encoding="utf-8") as f:
            content = f.read()
        sync_manager.register_file(scoped_file_id, temp_file, content)

        skeleton_mock = Mock()
        skeleton_mock.total_tokens = 100
        skeleton_mock.skeleton_tokens = 20
        skeleton_mock.compression_ratio = 5.0
        mock_context["compressor"].ingest_file_async = AsyncMock(return_value=skeleton_mock)
        mock_context["compressor"].graphs = {scoped_file_id: Mock()}
        mock_context["compressor"].chunks = {f"{scoped_file_id}_0": Mock()}

        result = await handle_refresh_document(
            mock_context, {"file_id": "test_doc", "workspace_id": "acme"}
        )

        assert "test_doc" in result
        mock_context["compressor"].ingest_file_async.assert_called_once()
        assert (
            mock_context["compressor"].ingest_file_async.call_args.kwargs["file_id"]
            == scoped_file_id
        )
        history = mock_context["version_manager"].get_version_history(scoped_file_id)
        assert len(history) == 1


class TestHandleGetVersionHistory:
    @pytest.fixture
    def mock_context(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            version_manager = VersionManager(storage_dir=temp_dir + "/versions")
            context: HandlerContext = {
                "version_manager": version_manager,
                "sync_manager": Mock(),
                "compressor": Mock(),
                "persistence": Mock(),
                "validate_file_id": lambda file_id, must_exist=False: None,
                "save_file_sync_metadata": Mock(),
            }
            yield context

    @pytest.mark.asyncio
    async def test_get_version_history_no_history(self, mock_context):
        import json

        result = await handle_get_version_history(mock_context, {"doc_id": "test_doc"})

        data = json.loads(result)
        assert data["doc_id"] == "test_doc"
        assert data["total_versions"] == 0
        assert data["versions"] == []

    @pytest.mark.asyncio
    async def test_get_version_history_single_version(self, mock_context):
        import json

        doc_id = "test_doc"
        version_manager = mock_context["version_manager"]
        test_file_path = (
            os.path.abspath("/tmp/path/to/file.txt")
            if os.name != "nt"
            else os.path.abspath("C:\\temp\\path\\to\\file.txt")
        )
        version_manager.add_version(
            doc_id=doc_id,
            content="Test content",
            checksum="abc123def456",
            file_path=test_file_path,
            compression_stats={
                "total_tokens": 100,
                "skeleton_tokens": 20,
                "compression_ratio": 5.0,
            },
        )

        result = await handle_get_version_history(mock_context, {"doc_id": doc_id})

        data = json.loads(result)
        assert data["doc_id"] == doc_id
        assert data["total_versions"] == 1
        assert len(data["versions"]) == 1
        version = data["versions"][0]
        assert version["version_id"] == 1
        assert version["checksum"] == "abc123def456"
        assert "file.txt" in version["file_path"]
        assert version["compression_stats"]["total_tokens"] == 100
        assert version["compression_stats"]["skeleton_tokens"] == 20
        assert version["compression_stats"]["compression_ratio"] == 5.0

    @pytest.mark.asyncio
    async def test_get_version_history_multiple_versions(self, mock_context):
        import json

        doc_id = "test_doc"
        version_manager = mock_context["version_manager"]

        # The paths must be absolute, because add_version validates them.
        base_path = "/tmp/path" if os.name != "nt" else "C:\\temp\\path"
        for i in range(3):
            test_file_path = os.path.abspath(f"{base_path}/v{i+1}.txt")
            version_manager.add_version(
                doc_id=doc_id,
                content=f"Content v{i+1}",
                checksum=f"checksum_{i+1}",
                file_path=test_file_path,
                compression_stats={
                    "total_tokens": 100 * (i + 1),
                    "skeleton_tokens": 20 * (i + 1),
                    "compression_ratio": 5.0,
                },
            )

        result = await handle_get_version_history(mock_context, {"doc_id": doc_id})

        data = json.loads(result)
        assert data["doc_id"] == doc_id
        assert data["total_versions"] == 3
        assert len(data["versions"]) == 3
        version_ids = [v["version_id"] for v in data["versions"]]
        assert 1 in version_ids
        assert 2 in version_ids
        assert 3 in version_ids

    @pytest.mark.asyncio
    async def test_get_version_history_timestamp_formatting(self, mock_context):
        """Timestamps have no fraction of a second."""
        import json

        doc_id = "test_doc"
        version_manager = mock_context["version_manager"]
        test_file_path = (
            os.path.abspath("/tmp/path/to/file.txt")
            if os.name != "nt"
            else os.path.abspath("C:\\temp\\path\\to\\file.txt")
        )
        version_manager.add_version(
            doc_id=doc_id,
            content="Test content",
            checksum="abc123",
            file_path=test_file_path,
        )

        result = await handle_get_version_history(mock_context, {"doc_id": doc_id})

        data = json.loads(result)
        assert data["total_versions"] == 1
        timestamp = data["versions"][0]["timestamp"]
        assert "-" in timestamp
        assert ":" in timestamp
        assert "." not in timestamp

    @pytest.mark.asyncio
    async def test_get_version_history_scoped_doc_id(self, mock_context):
        """The lookup uses the scoped ID, and the result contains the ID of the request."""
        import json

        scoped_doc_id = compose_scoped_file_id("test_doc", workspace_id="acme")
        test_file_path = (
            os.path.abspath("/tmp/path/to/file.txt")
            if os.name != "nt"
            else os.path.abspath("C:\\temp\\path\\to\\file.txt")
        )
        mock_context["version_manager"].add_version(
            doc_id=scoped_doc_id,
            content="Scoped content",
            checksum="abc123",
            file_path=test_file_path,
        )

        result = await handle_get_version_history(
            mock_context, {"doc_id": "test_doc", "workspace_id": "acme"}
        )

        data = json.loads(result)
        assert data["doc_id"] == "test_doc"
        assert data["total_versions"] == 1


class TestFileSyncHandlersIntegration:
    """Tests with a real FileSyncManager and VersionManager."""

    @pytest.fixture
    def temp_file(self):
        fd, path = tempfile.mkstemp(suffix=".txt")
        os.write(fd, b"Original content\n")
        os.close(fd)
        yield path
        if os.path.exists(path):
            os.unlink(path)

    @pytest.fixture
    def integrated_context(self, temp_file):
        from src.embeddings import EmbeddingManager

        with tempfile.TemporaryDirectory() as temp_dir:
            sync_manager = FileSyncManager()
            version_manager = VersionManager(storage_dir=temp_dir + "/versions")
            compressor = SemanticCompressor()
            persistence = Mock()

            # This replaces the embedding manager of compressors that are created after this point.
            with patch("src.semantic_compressor.EmbeddingManager") as mock_em_class:
                mock_em = Mock(spec=EmbeddingManager)
                mock_em.encode.return_value = [[0.1] * 384]
                mock_em_class.return_value = mock_em

                context: HandlerContext = {
                    "sync_manager": sync_manager,
                    "version_manager": version_manager,
                    "compressor": compressor,
                    "persistence": persistence,
                    "validate_file_id": lambda file_id, must_exist=False: None,
                    "save_file_sync_metadata": Mock(),
                }
                yield context

    @pytest.mark.asyncio
    async def test_full_refresh_workflow(self, integrated_context, temp_file):
        """A changed file is out of sync, and a refresh adds a version."""
        import json
        from unittest.mock import AsyncMock

        file_id = "integration_test"

        with open(temp_file, encoding="utf-8") as f:
            content = f.read()

        await integrated_context["compressor"].ingest_file_async(content, file_id)
        integrated_context["sync_manager"].register_file(file_id, temp_file, content)

        result = await handle_check_file_sync(integrated_context, {"file_id": file_id})
        data = json.loads(result)
        assert data["in_sync"] is True

        with open(temp_file, "w", encoding="utf-8") as f:
            f.write("Modified content\n")

        result = await handle_check_file_sync(integrated_context, {"file_id": file_id})
        data = json.loads(result)
        assert data["in_sync"] is False

        # The refresh receives a fixed result instead of an ingestion.
        skeleton_mock = Mock()
        skeleton_mock.total_tokens = 100
        skeleton_mock.skeleton_tokens = 20
        skeleton_mock.compression_ratio = 5.0
        integrated_context["compressor"].ingest_file_async = AsyncMock(return_value=skeleton_mock)

        result = await handle_refresh_document(integrated_context, {"file_id": file_id})
        assert result.startswith(f"[OK] Refreshed '{file_id}'")

        result = await handle_get_version_history(integrated_context, {"doc_id": file_id})
        data = json.loads(result)
        assert data["total_versions"] == 1


@pytest.mark.asyncio
async def test_rereading_a_file_is_tracked_for_each_account(tmp_path):
    """A user who never read the file must not get the answer that it is unchanged."""
    source = tmp_path / "notes.txt"
    source.write_bytes(b"first line\nsecond \xff line\n")
    manager = FileSyncManager()
    for user in ("anna", "ben"):
        scoped = compose_scoped_file_id("notes", user_id=user)
        manager.register_file(scoped, str(source), "first line")

    async def check(user):
        args = {"file_id": "notes", "user_id": user, "diff_on_reread": True}
        return json.loads(await handle_check_file_sync({"sync_manager": manager}, args))

    modes = [(await check(user))["reread"]["mode"] for user in ("anna", "anna", "ben")]
    assert modes == ["full", "unchanged", "full"]

    source.unlink()
    result = await check("anna")
    assert result["in_sync"] is False and "deleted" in result["reason"]
    assert "reread" not in result
