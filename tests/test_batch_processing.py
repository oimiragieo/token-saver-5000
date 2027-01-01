"""Tests for BatchCompressionManager and the batch_ingest_documents tool.

They cover progress, retries, limited concurrency and errors of single documents.
"""

import asyncio
from collections import Counter
from unittest.mock import Mock

import pytest
from src.batch_manager import (
    BatchCompressionManager,
    BatchDocument,
    BatchProgressTracker,
    batch_ingest_from_dict,
)
from src.semantic_compressor import SemanticCompressor
from src.handlers import compression_handlers


@pytest.fixture
def compressor():
    return SemanticCompressor()


@pytest.fixture
def sample_documents():
    return [
        BatchDocument(
            file_id="doc1",
            text="Quantum computing uses qubits for parallel computation through superposition.",
            metadata={"topic": "quantum"},
        ),
        BatchDocument(
            file_id="doc2",
            text="Machine learning models learn from training data to make predictions.",
            metadata={"topic": "ml"},
        ),
        BatchDocument(
            file_id="doc3",
            text="Blockchain technology enables decentralized consensus through proof of work.",
            metadata={"topic": "blockchain"},
        ),
    ]


@pytest.fixture
def handler_context(compressor):
    from src.resource_manager import ResourceManager
    from src.file_sync_manager import FileSyncManager
    from src.version_manager import VersionManager
    from src.persistence import PersistenceManager

    return {
        "compressor": compressor,
        "afm": None,
        "sync_manager": FileSyncManager(),
        "version_manager": VersionManager(),
        "ace_contexts": {},
        "resource_manager": ResourceManager(),
        "persistence": PersistenceManager(),
        "retrieval_history": {},
    }


class TestBasicBatchIngestion:
    @pytest.mark.asyncio
    async def test_batch_ingest_three_documents(self, compressor, sample_documents):
        manager = BatchCompressionManager(compressor, max_concurrent=4)

        results = await manager.compress_batch(sample_documents)

        assert len(results) == 3
        assert all(r.success for r in results)
        assert all(r.result is not None for r in results)

        for result in results:
            assert result.file_id in ["doc1", "doc2", "doc3"]
            assert result.processing_time > 0
            assert result.result.compression_ratio > 0

    @pytest.mark.asyncio
    async def test_batch_ingest_empty_list(self, compressor):
        manager = BatchCompressionManager(compressor, max_concurrent=4)

        results = await manager.compress_batch([])

        assert results == []

    @pytest.mark.asyncio
    async def test_batch_ingest_single_document(self, compressor):
        manager = BatchCompressionManager(compressor, max_concurrent=4)

        documents = [
            BatchDocument(
                file_id="single_doc",
                text="Neural networks consist of interconnected layers of artificial neurons.",
                metadata={},
            )
        ]

        results = await manager.compress_batch(documents)

        assert len(results) == 1
        assert results[0].success
        assert results[0].file_id == "single_doc"


class TestConcurrentOperations:
    @pytest.mark.asyncio
    async def test_concurrent_batch_execution(self, compressor):
        import time

        manager = BatchCompressionManager(compressor, max_concurrent=4)

        documents = [
            BatchDocument(
                file_id=f"doc_{i}",
                text=f"Document {i}: This is a test document about topic {i}.",
                metadata={"index": i},
            )
            for i in range(10)
        ]

        start_time = time.time()
        results = await manager.compress_batch(documents)
        elapsed = time.time() - start_time

        assert len(results) == 10
        assert all(r.success for r in results)

        assert elapsed < 30.0

    @pytest.mark.asyncio
    async def test_max_concurrent_respected(self):
        """No more than max_concurrent documents are ingested at the same time."""
        running, peak = 0, 0

        async def ingest(*args, **kwargs):
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1
            return Mock(compression_ratio=2.0, total_nodes=1)

        manager = BatchCompressionManager(Mock(ingest_file_async=ingest), max_concurrent=2)
        documents = [BatchDocument(f"doc_{i}", f"Test document {i}.", {}) for i in range(6)]

        results = await manager.compress_batch(documents)

        assert peak == 2
        assert [r.success for r in results] == [True] * 6

    @pytest.mark.asyncio
    async def test_max_concurrent_8(self, compressor):
        manager = BatchCompressionManager(compressor, max_concurrent=8)

        documents = [BatchDocument(f"doc_{i}", f"High concurrency test {i}.", {}) for i in range(8)]

        results = await manager.compress_batch(documents)

        assert len(results) == 8
        assert all(r.success for r in results)


class TestErrorIsolation:
    @pytest.mark.asyncio
    async def test_mixed_success_failure(self, compressor):
        manager = BatchCompressionManager(compressor, max_concurrent=4)

        documents = [
            BatchDocument("doc1", "Valid document 1", {}),
            BatchDocument("doc2", "", {}),
            BatchDocument("doc3", "Valid document 2", {}),
            BatchDocument("doc4", "x", {}),
            BatchDocument("doc5", "Valid document 3", {}),
        ]

        results = await manager.compress_batch(documents)

        assert len(results) == 5

        successful = [r for r in results if r.success]
        assert len(successful) == 4
        assert {r.file_id for r in successful} == {"doc1", "doc3", "doc4", "doc5"}

        failed = [r for r in results if not r.success]
        assert len(failed) == 1
        assert all(r.error is not None for r in failed)

    @pytest.mark.asyncio
    async def test_all_failures(self, compressor):
        manager = BatchCompressionManager(compressor, max_concurrent=4)

        documents = [
            BatchDocument("doc1", "", {}),
            BatchDocument("doc2", "  ", {}),
            BatchDocument("doc3", "   ", {}),
        ]

        results = await manager.compress_batch(documents)

        assert len(results) == 3
        assert all(not r.success for r in results)
        assert all(r.error is not None for r in results)


class TestProgressTracking:
    @pytest.mark.asyncio
    async def test_progress_tracker_updates(self, compressor):
        progress_updates = []

        def on_progress(progress):
            progress_updates.append(progress.completed)

        manager = BatchCompressionManager(compressor, max_concurrent=4)

        documents = [BatchDocument(f"doc_{i}", f"Test doc {i}.", {}) for i in range(5)]

        results = await manager.compress_batch(documents, on_progress=on_progress)

        assert len(progress_updates) == 5
        assert progress_updates == [1, 2, 3, 4, 5]

        assert len(results) == 5

    @pytest.mark.asyncio
    async def test_progress_percentage_calculation(self, compressor):
        tracker = BatchProgressTracker(total=10)

        assert tracker.progress.progress_percentage == 0.0

        for _ in range(5):
            tracker.update(success=True)

        assert tracker.progress.progress_percentage == 50.0

        for _ in range(5):
            tracker.update(success=True)

        assert tracker.progress.progress_percentage == 100.0

    @pytest.mark.asyncio
    async def test_success_rate_calculation(self, compressor):
        tracker = BatchProgressTracker(total=10)

        for _ in range(7):
            tracker.update(success=True)
        for _ in range(3):
            tracker.update(success=False)

        assert tracker.progress.success_rate == 70.0


class TestRetryFunctionality:
    @pytest.mark.asyncio
    async def test_retry_on_failure(self):
        """A document that fails once succeeds on the retry, one that always fails is returned."""
        attempts = Counter()

        async def ingest(*args, **kwargs):
            file_id = kwargs.get("file_id", args[1] if len(args) > 1 else None)
            attempts[file_id] += 1
            if file_id == "broken" or (file_id == "flaky" and attempts[file_id] == 1):
                raise RuntimeError("temporary error")
            return Mock(compression_ratio=2.0, total_nodes=1)

        manager = BatchCompressionManager(Mock(ingest_file_async=ingest), max_concurrent=4)
        documents = [BatchDocument(name, "Text", {}) for name in ("good", "flaky", "broken")]

        results, failed = await manager.compress_batch_with_retry(documents, max_retries=2)

        assert attempts == {"good": 1, "flaky": 2, "broken": 3}
        assert {r.file_id: r.success for r in results} == {
            "good": True,
            "flaky": True,
            "broken": False,
        }
        assert [doc.file_id for doc in failed] == ["broken"]


class TestUtilityFunctions:
    @pytest.mark.asyncio
    async def test_batch_ingest_from_dict(self, compressor):
        documents_dict = {
            "doc1": "Quantum entanglement enables quantum communication.",
            "doc2": "Deep learning uses neural networks with multiple layers.",
            "doc3": "Distributed systems achieve fault tolerance through replication.",
        }

        results = await batch_ingest_from_dict(compressor, documents_dict)

        assert len(results) == 3
        assert all(r.success for r in results)
        assert {r.file_id for r in results} == {"doc1", "doc2", "doc3"}

    @pytest.mark.asyncio
    async def test_batch_ingest_with_metadata(self, compressor):
        documents_dict = {"doc1": "Test content"}
        metadata_dict = {"doc1": {"author": "Alice", "date": "2025-01-01"}}

        results = await batch_ingest_from_dict(compressor, documents_dict, metadata_dict)

        assert len(results) == 1
        assert results[0].success


class TestMCPToolIntegration:
    @pytest.mark.asyncio
    async def test_handle_batch_ingest_success(self, handler_context):
        args = {
            "documents": [
                {"file_id": "doc1", "text": "Quantum physics document", "metadata": {}},
                {"file_id": "doc2", "text": "Machine learning document", "metadata": {}},
            ],
            "max_concurrent": 4,
        }

        result = await compression_handlers.handle_batch_ingest(handler_context, args)

        import json

        response = json.loads(result)
        assert response["total"] == 2
        assert response["successful"] == 2
        assert response["failed"] == 0

    @pytest.mark.asyncio
    async def test_handle_batch_ingest_validation_error(self, handler_context):
        args = {
            "documents": [],
        }

        with pytest.raises(Exception) as exc_info:
            await compression_handlers.handle_batch_ingest(handler_context, args)

        assert "documents" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_handle_batch_ingest_max_concurrent_validation(self, handler_context):
        args = {
            "documents": [{"file_id": "doc1", "text": "Test"}],
            "max_concurrent": 10,  # The maximum is 8.
        }

        with pytest.raises(ValueError) as exc_info:
            await compression_handlers.handle_batch_ingest(handler_context, args)

        assert "max_concurrent" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_handle_batch_ingest_with_failures(self, handler_context):
        args = {
            "documents": [
                {"file_id": "doc1", "text": "Valid document"},
                {"file_id": "doc2", "text": ""},
            ]
        }

        result = await compression_handlers.handle_batch_ingest(handler_context, args)

        import json

        response = json.loads(result)
        assert response["total"] == 2
        assert response["successful"] == 1
        assert response["failed"] == 1
        assert "failed_file_ids" in response
        assert "doc2" in response["failed_file_ids"]

    @pytest.mark.asyncio
    async def test_directory_failures_are_reported_with_the_ids_of_the_client(
        self, handler_context, tmp_path, monkeypatch
    ):
        import json

        from src.path_validator import PathValidator

        (tmp_path / "empty.py").write_text("")
        handler_context["path_validator"] = PathValidator([str(tmp_path)])

        args = {"directory": str(tmp_path), "patterns": ["*.py"], "workspace_id": "team"}
        response = json.loads(
            await compression_handlers.handle_ingest_directory(handler_context, args)
        )

        assert response["failed_file_ids"] == ["empty.py"]


class TestPerformanceCharacteristics:
    @pytest.mark.asyncio
    async def test_batch_faster_than_sequential(self, compressor):
        """The elapsed time is below the sum of the times of the documents, so the work overlaps."""
        import time

        documents = [
            BatchDocument(f"doc_{i}", f"Performance test document {i}.", {}) for i in range(10)
        ]

        manager_batch = BatchCompressionManager(compressor, max_concurrent=4)
        start_batch = time.time()
        results = await manager_batch.compress_batch(documents)
        batch_time = time.time() - start_batch
        total_reported_work = sum(result.processing_time for result in results)

        assert all(result.success for result in results)
        assert batch_time < 30.0
        assert batch_time < total_reported_work, (
            f"Batch wall-clock time ({batch_time:.2f}s) should be lower than "
            f"the sum of per-document work ({total_reported_work:.2f}s) when "
            f"bounded concurrency overlaps execution"
        )

    @pytest.mark.asyncio
    async def test_processing_time_tracking(self, compressor):
        manager = BatchCompressionManager(compressor, max_concurrent=4)

        documents = [BatchDocument("doc1", "Test document for timing.", {})]

        results = await manager.compress_batch(documents)

        assert len(results) == 1
        assert results[0].processing_time > 0
        assert results[0].processing_time < 10.0
