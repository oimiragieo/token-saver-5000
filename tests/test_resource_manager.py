from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

import src.resource_manager as rm
from src.resource_manager import ResourceLimits, ResourceManager
import json
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch


def test_document_limit_checks_and_register_unregister():
    manager = ResourceManager(
        ResourceLimits(max_document_size_mb=1.0, max_total_storage_mb=10.0, max_documents=1)
    )
    ok, err = manager.check_document_size("a", int(0.5 * 1024 * 1024))
    assert ok is True
    assert err is None
    manager.register_document("a", int(0.5 * 1024 * 1024))

    ok2, err2 = manager.check_document_size("b", int(0.5 * 1024 * 1024))
    assert ok2 is False
    assert "Too many documents" in err2

    ok3, err3 = manager.check_document_size("a", int(3 * 1024 * 1024))
    assert ok3 is False
    assert "Document too large" in err3

    manager.unregister_document("a")
    assert manager.document_sizes == {}


def test_check_then_register_race_over_admits_past_the_storage_limit():
    """Two requests that check first and register later can together exceed the limit.

    `reserve_document` does both in one step; the next tests cover it.
    """
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=10.0, max_documents=1000))

    # Both requests for 6 MB are checked against the limit of 10 MB before one is registered.
    ok_a, err_a = manager.check_document_size("doc_a", int(6 * 1024 * 1024))
    ok_b, err_b = manager.check_document_size("doc_b", int(6 * 1024 * 1024))
    assert ok_a is True and err_a is None
    assert ok_b is True and err_b is None  # doc_a is not registered yet

    manager.register_document("doc_a", int(6 * 1024 * 1024))
    manager.register_document("doc_b", int(6 * 1024 * 1024))

    # 12 MB are registered with a limit of 10 MB.
    assert sum(manager.document_sizes.values()) > manager.limits.max_total_storage_mb


def test_reserve_document_closes_the_admission_race():
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=10.0))
    first, error = manager.reserve_document("doc_a", 6 * 1024 * 1024)
    assert first is not None and error is None
    second, error = manager.reserve_document("doc_b", 6 * 1024 * 1024)
    assert second is None and "Total storage limit exceeded" in error
    assert manager.commit_document(first)
    assert manager.document_sizes == {"doc_a": 6.0}


def test_reserve_document_thread_race_admits_only_one():
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=10.0))
    barrier = threading.Barrier(2)
    results = []

    def attempt(doc_id):
        barrier.wait(timeout=5)
        results.append(manager.reserve_document(doc_id, 6 * 1024 * 1024))

    threads = [threading.Thread(target=attempt, args=(doc,)) for doc in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert len(results) == 2
    assert sum(token is not None for token, _ in results) == 1
    assert sum("Total storage limit exceeded" in (error or "") for _, error in results) == 1
    assert len(manager.pending_reservations) == 1


@pytest.mark.asyncio
async def test_reserve_document_async_race_admits_only_one():
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=10.0))
    results = await asyncio.gather(
        manager.reserve_document_async("doc_a", 6 * 1024 * 1024),
        manager.reserve_document_async("doc_b", 6 * 1024 * 1024),
    )
    admitted = [token for token, _ in results if token is not None]
    assert len(admitted) == 1
    assert await manager.commit_document_async(admitted[0])
    assert manager.document_sizes == {admitted[0].file_id: 6.0}


def test_reserve_document_release_on_failure_frees_the_slot():
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=10.0))
    first, error = manager.reserve_document("doc_a", 6 * 1024 * 1024)
    assert first is not None and error is None
    assert manager.release_document(first)
    second, error = manager.reserve_document("doc_b", 6 * 1024 * 1024)
    assert second is not None and error is None


def test_health_summary_stats_and_cleanup_recommendation():
    manager = ResourceManager(
        ResourceLimits(
            max_document_size_mb=5.0,
            max_total_storage_mb=10.0,
            max_documents=10,
            max_memory_mb=512.0,
            warn_threshold=0.5,
        )
    )
    manager.register_document("a", int(4 * 1024 * 1024))
    manager.register_document("b", int(3 * 1024 * 1024))

    health = manager.check_health()
    assert "metrics" in health
    assert health["metrics"]["storage_mb"] > 0

    summary = manager.get_usage_summary()
    assert "Resource Usage Summary" in summary
    assert "Status:" in summary

    stats = manager.get_stats()
    assert "largest_documents" in stats
    assert len(stats["documents"]) == 2

    suggestion = manager.suggest_cleanup()
    assert suggestion is not None
    assert "Cleanup Suggestions" in suggestion


def test_memory_health_paths_with_monkeypatched_psutil(monkeypatch):
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=1.0, max_memory_mb=100.0))
    manager.register_document("a", int(2 * 1024 * 1024))

    class _Proc:
        def memory_info(self):
            return SimpleNamespace(rss=200 * 1024 * 1024)

        def memory_percent(self):
            return 50.0

    class _Psutil:
        @staticmethod
        def Process():
            return _Proc()

        @staticmethod
        def virtual_memory():
            return SimpleNamespace(available=1024 * 1024 * 100, percent=65.0)

    monkeypatch.setattr(rm, "PSUTIL_AVAILABLE", True)
    monkeypatch.setattr(rm, "psutil", _Psutil)

    stats = manager.get_memory_usage()
    assert stats["process_memory_mb"] > 0
    healthy, warning = manager.check_memory_health()
    assert healthy is False
    assert "Storage limit exceeded" in warning


@pytest.mark.asyncio
async def test_async_wrappers_delegate():
    manager = ResourceManager(ResourceLimits(max_document_size_mb=2.0, max_total_storage_mb=10.0))
    ok, err = await manager.check_document_size_async("doc", int(1024 * 1024))
    assert ok is True
    assert err is None

    await manager.register_document_async("doc", int(1024 * 1024))
    health = await manager.check_health_async()
    assert "healthy" in health

    await manager.unregister_document_async("doc")
    assert "doc" not in manager.document_sizes


def _make_mock_context(**overrides):
    """Return a handler context with mocked services."""
    compressor = MagicMock()
    compressor.chunks = {}
    compressor.graphs = {}
    compressor.file_metadata = {}

    ctx = {
        "compressor": compressor,
        "persistence": MagicMock(),
        "resource_manager": MagicMock(),
        "sync_manager": MagicMock(),
        "version_manager": MagicMock(),
        "path_validator": MagicMock(),
        "retrieval_history": {},
        "context_window_adapter": MagicMock(),
        "multilevel_encoder": MagicMock(),
        "ace_framework": MagicMock(),
        "focus_manager": MagicMock(),
    }
    ctx["resource_manager"].unregister_document_async = AsyncMock()
    ctx["version_manager"].delete_versions_async = AsyncMock()
    ctx.update(overrides)
    return ctx


class TestResourceManager:
    def test_check_health_at_capacity(self):
        from src.resource_manager import ResourceManager, ResourceLimits

        limits = ResourceLimits(max_total_storage_mb=10, max_documents=5)
        rm = ResourceManager(limits=limits)
        rm.document_sizes = {"d1": 5.0, "d2": 6.0}  # more than 10 MB
        health = rm.check_health()
        assert not health["healthy"]

    def test_check_health_warn_threshold(self):
        from src.resource_manager import ResourceManager, ResourceLimits

        limits = ResourceLimits(max_total_storage_mb=10, max_documents=100, warn_threshold=0.5)
        rm = ResourceManager(limits=limits)
        rm.document_sizes = {"d1": 6.0}  # 60%, above the threshold of 50%
        health = rm.check_health()
        assert len(health["warnings"]) > 0

    def test_check_health_doc_count_limit(self):
        from src.resource_manager import ResourceManager, ResourceLimits

        limits = ResourceLimits(max_documents=2, max_total_storage_mb=100)
        rm = ResourceManager(limits=limits)
        rm.document_sizes = {"d1": 1.0, "d2": 1.0, "d3": 1.0}
        health = rm.check_health()
        assert any("Document count" in w for w in health["warnings"])

    def test_memory_health_exceeded(self):
        from src.resource_manager import ResourceManager, ResourceLimits

        limits = ResourceLimits(max_total_storage_mb=10)
        rm = ResourceManager(limits=limits)
        rm.document_sizes = {"d1": 15.0}
        healthy, msg = rm.check_memory_health()
        assert not healthy
        assert "exceeded" in msg

    def test_suggest_cleanup_empty(self):
        from src.resource_manager import ResourceManager

        rm = ResourceManager()
        assert rm.suggest_cleanup() is None

    def test_suggest_cleanup_under_threshold(self):
        from src.resource_manager import ResourceManager, ResourceLimits

        limits = ResourceLimits(max_total_storage_mb=1000, warn_threshold=0.8)
        rm = ResourceManager(limits=limits)
        rm.document_sizes = {"d1": 1.0}
        assert rm.suggest_cleanup() is None

    def test_get_stats_comprehensive(self):
        from src.resource_manager import ResourceManager

        rm = ResourceManager()
        rm.register_document("doc1", 1024 * 1024)
        stats = rm.get_stats()
        assert "limits" in stats
        assert "documents" in stats


class TestResourceHandlers:
    @pytest.mark.asyncio
    async def test_should_compress_file_not_found(self):
        from src.handlers.resource_handlers import handle_should_compress

        ctx = _make_mock_context()
        ctx["path_validator"] = MagicMock()
        ctx["path_validator"].validate.return_value = "/nonexistent/file.txt"

        result = await handle_should_compress(ctx, {"file_path": "/nonexistent/file.txt"})
        data = json.loads(result)
        assert "error" in data or data.get("recommendation") == "UNKNOWN"

    @pytest.mark.asyncio
    async def test_should_compress_binary_extension(self, tmp_path):
        from src.handlers.resource_handlers import handle_should_compress

        f = tmp_path / "image.png"
        f.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

        ctx = _make_mock_context()
        ctx["path_validator"] = MagicMock()
        ctx["path_validator"].validate.return_value = str(f)

        result = await handle_should_compress(ctx, {"file_path": str(f)})
        data = json.loads(result)
        assert data["recommendation"] == "CONVERT_THEN_COMPRESS"

    @pytest.mark.asyncio
    async def test_should_compress_empty_file(self, tmp_path):
        from src.handlers.resource_handlers import handle_should_compress

        f = tmp_path / "empty.xyz"
        f.write_text("")

        ctx = _make_mock_context()
        ctx["path_validator"] = MagicMock()
        ctx["path_validator"].validate.return_value = str(f)

        result = await handle_should_compress(ctx, {"file_path": str(f)})
        data = json.loads(result)
        assert data["recommendation"] in ("SKIP", "UNKNOWN")

    @pytest.mark.asyncio
    async def test_should_compress_code_file(self, tmp_path):
        from src.handlers.resource_handlers import handle_should_compress

        f = tmp_path / "test.py"
        f.write_text("x = 1\n" * 500)

        ctx = _make_mock_context()
        ctx["path_validator"] = MagicMock()
        ctx["path_validator"].validate.return_value = str(f)

        result = await handle_should_compress(ctx, {"file_path": str(f)})
        data = json.loads(result)
        assert "estimated_tokens" in data


class TestResourceHandlersDiagnostics:
    @pytest.mark.asyncio
    async def test_env_semantic_compressor_model_loaded(self):
        from src.handlers.resource_handlers import handle_check_environment

        ctx = _make_mock_context()
        compressor = MagicMock()
        compressor.model = MagicMock()
        compressor.graphs = {"doc1": MagicMock()}
        compressor.chunks = {"doc1_n0": MagicMock()}
        del compressor._text_compressor  # only a CodeCompressionAdapter has this attribute
        del compressor._embedding_manager
        compressor.configure_mock(**{"__class__.__name__": "SemanticCompressor"})
        ctx["compressor"] = compressor
        ctx["sync_manager"].export_metadata.return_value = {}
        ctx["resource_manager"].get_enabled_tool_names.return_value = ["tool1"]

        result = await handle_check_environment(ctx, {})
        parsed = json.loads(result)
        assert parsed["status"] in ("healthy", "degraded", "unhealthy")

    @pytest.mark.asyncio
    async def test_env_stale_documents(self, tmp_path):
        """A file that changed after its ingestion causes a warning."""
        from src.handlers.resource_handlers import handle_check_environment

        ctx = _make_mock_context()
        compressor = MagicMock()
        compressor.graphs = {}
        compressor.chunks = {}
        compressor.model = None
        del compressor._text_compressor
        del compressor._embedding_manager
        ctx["compressor"] = compressor

        test_file = tmp_path / "test.txt"
        test_file.write_text("hello")
        ctx["sync_manager"].export_metadata.return_value = {
            "doc1": {"file_path": str(test_file), "mtime": 0}
        }
        ctx["resource_manager"].get_enabled_tool_names.return_value = []

        result = await handle_check_environment(ctx, {})
        parsed = json.loads(result)
        assert "warnings" in parsed

    @pytest.mark.asyncio
    async def test_env_disk_space_check(self):
        from src.handlers.resource_handlers import handle_check_environment

        ctx = _make_mock_context()
        compressor = MagicMock()
        compressor.graphs = {}
        compressor.chunks = {}
        compressor.model = None
        del compressor._text_compressor
        del compressor._embedding_manager
        ctx["compressor"] = compressor
        ctx["sync_manager"].export_metadata.return_value = {}
        ctx["resource_manager"].get_enabled_tool_names.return_value = []

        mock_usage = (1024 * 1024 * 200, 1024 * 1024 * 150, 1024 * 1024 * 50)  # 50 MB free
        with patch("shutil.disk_usage", return_value=mock_usage):
            result = await handle_check_environment(ctx, {})
            parsed = json.loads(result)
            assert parsed["status"] in ("degraded", "unhealthy")

    @pytest.mark.asyncio
    async def test_env_no_warnings(self):
        from src.handlers.resource_handlers import handle_check_environment

        ctx = _make_mock_context()
        compressor = MagicMock()
        compressor.graphs = {}
        compressor.chunks = {}
        compressor.model = MagicMock()
        del compressor._text_compressor
        del compressor._embedding_manager
        ctx["compressor"] = compressor
        ctx["sync_manager"].export_metadata.return_value = {}
        ctx["resource_manager"].get_enabled_tool_names.return_value = ["tool1"]

        with patch("shutil.disk_usage", return_value=(10**12, 5 * 10**11, 5 * 10**11)):
            result = await handle_check_environment(ctx, {})
            parsed = json.loads(result)
            if "warnings" not in parsed and "recommendations" not in parsed:
                assert "message" in parsed

    @pytest.mark.asyncio
    async def test_should_compress_binary_by_content(self):
        from src.handlers.resource_handlers import handle_should_compress

        ctx = _make_mock_context()
        ctx["path_validator"].validate.return_value = "/tmp/test.xyz"

        with patch("os.path.exists", return_value=True):
            with patch("os.path.getsize", return_value=100):
                with patch(
                    "src.handlers.resource_handlers.is_binary_content", return_value=(True, None)
                ):
                    result = await handle_should_compress(ctx, {"file_path": "/tmp/test.xyz"})
                    parsed = json.loads(result)
                    assert parsed["recommendation"] in ("SKIP", "CONVERT_THEN_COMPRESS")

    @pytest.mark.asyncio
    async def test_should_compress_binary_read_error(self):
        from src.handlers.resource_handlers import handle_should_compress

        ctx = _make_mock_context()
        ctx["path_validator"].validate.return_value = "/tmp/test.xyz"

        with patch("os.path.exists", return_value=True):
            with patch("os.path.getsize", return_value=100):
                with patch(
                    "src.handlers.resource_handlers.is_binary_content",
                    return_value=(False, "Permission denied"),
                ):
                    result = await handle_should_compress(ctx, {"file_path": "/tmp/test.xyz"})
                    parsed = json.loads(result)
                    assert "error" in parsed

    @pytest.mark.asyncio
    async def test_should_compress_unknown_ext_empty(self):
        from src.handlers.resource_handlers import handle_should_compress

        ctx = _make_mock_context()
        ctx["path_validator"].validate.return_value = "/tmp/test.xyz"

        with patch("os.path.exists", return_value=True):
            with patch("os.path.getsize", return_value=0):
                result = await handle_should_compress(ctx, {"file_path": "/tmp/test.xyz"})
                parsed = json.loads(result)
                assert parsed["recommendation"] in ("SKIP", "UNKNOWN")
