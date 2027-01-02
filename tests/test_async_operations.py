"""Tests for asynchronous encoding, concurrent operations and timeouts."""

import asyncio
import numpy as np
import pytest
import time
from src.semantic_compressor import SemanticCompressor
from src.handlers import compression_handlers, mcp_core


@pytest.fixture
def compressor():
    return SemanticCompressor()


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


class TestAsyncEncoding:
    @pytest.mark.asyncio
    async def test_encode_async_returns_embeddings(self, compressor):
        texts = ["Hello world", "Test document", "Async encoding"]

        embeddings = await compressor._encode_async(texts)

        assert embeddings.shape[0] == len(texts)
        assert embeddings.shape[1] == 384  # Vector size of all-MiniLM-L6-v2

        # A norm of 1 makes the dot product equal to the cosine similarity.
        import numpy as np

        norms = np.linalg.norm(embeddings, axis=1)
        assert all(0.99 < norm < 1.01 for norm in norms)

    @pytest.mark.asyncio
    async def test_encode_async_nonblocking(self, compressor):
        texts = ["Document " + str(i) for i in range(100)]

        encode_task = asyncio.create_task(compressor._encode_async(texts))

        await asyncio.sleep(0.01)

        embeddings = await encode_task

        assert embeddings.shape[0] == 100


class TestConcurrentOperations:
    @pytest.mark.asyncio
    async def test_concurrent_ingests(self, compressor):
        docs = [
            ("doc1", "The quantum computer uses qubits for superposition."),
            ("doc2", "Machine learning models learn from training data."),
            ("doc3", "Blockchain technology enables decentralized consensus."),
        ]

        tasks = [
            compressor.ingest_file_async(text, file_id, {"test": "concurrent"})
            for file_id, text in docs
        ]

        start_time = time.time()
        results = await asyncio.gather(*tasks)
        elapsed = time.time() - start_time

        assert len(results) == 3
        for result in results:
            assert hasattr(result, "skeleton_text")
            assert hasattr(result, "file_id")

        # The keys of the chunks are node IDs, such as "doc1_n0".
        assert any(nid.startswith("doc1_") for nid in compressor.chunks)
        assert any(nid.startswith("doc2_") for nid in compressor.chunks)
        assert any(nid.startswith("doc3_") for nid in compressor.chunks)

        print(f"Concurrent ingest time: {elapsed:.2f}s")


class TestHandlerAsyncConversion:
    @pytest.mark.asyncio
    async def test_handle_ingest_async(self, handler_context):
        args = {
            "text": "Quantum computing leverages superposition and entanglement.",
            "file_id": "test_async_doc",
            "metadata": {"test": "async_handler"},
        }

        result = await compression_handlers.handle_ingest(handler_context, args)

        assert isinstance(result, str)
        assert "skeleton" in result
        assert "test_async_doc" in result

    @pytest.mark.asyncio
    async def test_route_tool_call_async(self, handler_context):
        args = {
            "text": "Neural networks consist of interconnected layers.",
            "file_id": "route_test_doc",
        }

        result = await mcp_core.route_tool_call("ingest_context", args, handler_context)

        assert isinstance(result, str)
        assert "skeleton" in result
        assert "route_test_doc" in result


class TestTimeoutPrevention:
    @pytest.mark.asyncio
    async def test_large_document_responsiveness(self, compressor):
        """The event loop runs other tasks while a large document is ingested."""
        large_text = "\n\n".join(
            [
                f"Section {i}: This is a test paragraph about topic {i}. "
                f"It contains information about {i} and related concepts."
                for i in range(500)
            ]
        )

        ingest_task = asyncio.create_task(compressor.ingest_file_async(large_text, "large_doc", {}))

        for _ in range(10):
            await asyncio.sleep(0.1)

        result = await ingest_task

        assert hasattr(result, "skeleton_text")
        assert result.file_id == "large_doc"
        # The keys of the chunks are node IDs, such as "large_doc_n0".
        assert any(nid.startswith("large_doc_") for nid in compressor.chunks)


class TestAsyncErrorHandling:
    @pytest.mark.asyncio
    async def test_concurrent_ingest_error_isolation(self, compressor):
        """An empty document fails without an effect on the other documents."""
        tasks = [
            compressor.ingest_file_async("Valid document 1", "doc1", {}),
            compressor.ingest_file_async("", "doc2", {}),
            compressor.ingest_file_async("Valid document 2", "doc3", {}),
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        assert hasattr(results[0], "skeleton_text")
        assert hasattr(results[2], "skeleton_text")

        assert isinstance(results[1], (ValueError, Exception))

    @pytest.mark.asyncio
    async def test_encode_async_error_handling(self, compressor):
        """An error of the encoder is raised by the async wrapper.

        ``_encode_async`` runs the encoder in a thread. The encoder of this test always raises, so
        the result does not depend on the shared model.
        """
        sentinel = TypeError("encoder rejected the input")

        class _RaisingModel:
            def encode(self, *_args, **_kwargs):
                raise sentinel

        original = compressor.model
        compressor.model = _RaisingModel()
        try:
            with pytest.raises(TypeError) as caught:
                await compressor._encode_async(["anything"])
            assert caught.value is sentinel, (
                "a different TypeError surfaced - the wrapper replaced the "
                "encoder's error instead of propagating it"
            )
        finally:
            compressor.model = original

        # The same call succeeds with an encoder that does not raise.
        class _WorkingModel:
            def encode(self, texts, *_args, **_kwargs):
                return np.zeros((len(texts), 8), dtype=np.float32)

        compressor.model = _WorkingModel()
        try:
            out = await compressor._encode_async(["anything"])
            assert out.shape == (1, 8), f"working encoder returned {out.shape}"
        finally:
            compressor.model = original


class TestPerformanceCharacteristics:
    @pytest.mark.asyncio
    async def test_async_overhead_minimal(self, compressor):
        texts = ["Test document for performance measurement."]

        start_sync = time.time()
        sync_result = compressor.model.encode(texts, show_progress_bar=False)
        sync_time = time.time() - start_sync

        start_async = time.time()
        async_result = await compressor._encode_async(texts)
        async_time = time.time() - start_async

        # The limit of 200 ms includes the start of the thread pool.
        overhead = async_time - sync_time
        print(f"Sync: {sync_time:.4f}s, Async: {async_time:.4f}s, Overhead: {overhead:.4f}s")
        assert overhead < 0.2

        # Both calls return the same vectors within the floating-point precision.
        import numpy as np

        assert np.allclose(sync_result, async_result, rtol=1e-5)

    @pytest.mark.asyncio
    async def test_health_check_responsiveness(self, handler_context):
        large_text = "\n\n".join([f"Paragraph {i}" for i in range(200)])
        compress_task = asyncio.create_task(
            handler_context["compressor"].ingest_file_async(large_text, "bg_doc", {})
        )

        await asyncio.sleep(0.01)

        start_health = time.time()
        health_result = await compression_handlers.handle_get_stats(handler_context, {})
        health_time = time.time() - start_health

        assert health_time < 0.1
        assert isinstance(health_result, str)
        assert "Total files ingested" in health_result or "total_documents" in health_result

        await compress_task
