"""Behavior when disks, models or the network fail or data is corrupt."""

import asyncio
import errno
import json
import os
import pytest
from unittest.mock import patch
import numpy as np

from src.error_types import (
    CircuitBreakerOpenError,
)
from src.reliability import CircuitBreaker, RetryPolicy
from src.handlers import compression_handlers


def _failing_disk(code):
    """Make the creation of every file for a save fail with an operating system error."""
    return patch("src.atomic_io.tempfile.mkstemp", side_effect=OSError(code, os.strerror(code)))


class TestDiskFailures:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "code", [errno.ENOSPC, errno.EACCES], ids=["disk-full", "no-permission"]
    )
    async def test_failed_save_is_reported_and_the_document_stays_readable(
        self, handler_context, sample_text_short, code
    ):
        args = {"text": sample_text_short, "file_id": "unsaved"}
        with _failing_disk(code) as create_file:
            result = json.loads(await compression_handlers.handle_ingest(handler_context, args))
            create_file.assert_called()

        assert result["persisted"] is False
        assert "may be lost on restart" in result["persistence_warning"]
        assert handler_context["persistence"].load_document("unsaved") is None
        skeleton = await compression_handlers.handle_read_skeleton(
            handler_context, {"file_id": "unsaved"}
        )
        assert "neural networks" in skeleton

    @pytest.mark.asyncio
    async def test_corrupt_document_does_not_affect_other_documents(
        self, handler_context, sample_text_short
    ):
        persistence = handler_context["persistence"]
        for file_id in ("damaged", "intact"):
            args = {"text": sample_text_short, "file_id": file_id}
            result = json.loads(await compression_handlers.handle_ingest(handler_context, args))
            assert result["persisted"] is True

        persistence._json_document_path("damaged").write_text("{invalid json", encoding="utf-8")

        assert persistence.load_document("damaged") is None
        assert persistence.load_document("intact")["chunks"]

    @pytest.mark.asyncio
    async def test_disk_slow_io(self, handler_context, sample_text_short):
        """The result of a slow save is awaited and reported."""

        async def slow_save(*args, **kwargs):
            await asyncio.sleep(0.2)
            return True

        with patch.object(handler_context["persistence"], "save_document", side_effect=slow_save):
            args = {"text": sample_text_short, "file_id": "test_slow_io"}
            result = json.loads(await compression_handlers.handle_ingest(handler_context, args))

        assert result["persisted"] is True

    @pytest.mark.asyncio
    async def test_disk_recovery_after_failure(self, handler_context, sample_text_short):
        """A second ingest stores a document whose first save failed."""
        args = {"text": sample_text_short, "file_id": "recovered"}
        with _failing_disk(errno.ENOSPC):
            failed = json.loads(await compression_handlers.handle_ingest(handler_context, args))
        stored = json.loads(await compression_handlers.handle_ingest(handler_context, args))

        assert (failed["persisted"], stored["persisted"]) == (False, True)
        assert handler_context["persistence"].load_document("recovered")["chunks"]


class TestModelCrashes:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure",
        [
            RuntimeError("CUDA out of memory"),
            ValueError("Error loading model weights: corrupted file"),
            RuntimeError("All embedding tiers unavailable"),
        ],
        ids=["cuda-oom", "corrupted-weights", "tiers-unavailable"],
    )
    async def test_embedding_failure_and_retry(self, handler_context, sample_text_short, failure):
        """The error of the encoder is the cause of the raised error, and a second call succeeds."""
        compressor = handler_context["compressor"]
        args = {"text": sample_text_short, "file_id": "retry_doc"}
        with patch.object(compressor.model, "encode", side_effect=failure) as encode:
            with pytest.raises(RuntimeError, match="Failed to ingest document") as raised:
                await compression_handlers.handle_ingest(handler_context, args)
            encode.assert_called_once()
            assert raised.value.__cause__ is failure
            assert "retry_doc" not in compressor.graphs

        result = await compression_handlers.handle_ingest(handler_context, args)
        assert json.loads(result)["file_id"] == "retry_doc"
        assert "retry_doc" in compressor.graphs

    @pytest.mark.asyncio
    async def test_embedding_model_timeout(self, compressor):
        """After a timeout during encoding the same file ID can be ingested."""
        started = asyncio.Event()

        async def slow_encode(texts):
            started.set()
            await asyncio.Event().wait()

        with patch.object(compressor, "_encode_async", side_effect=slow_encode):
            task = asyncio.create_task(compressor.ingest_file_async("Test text", "timeout_doc"))
            await asyncio.wait_for(started.wait(), timeout=5)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(task, timeout=0.01)
            assert task.cancelled()
            assert "timeout_doc" not in compressor.graphs

        result = await compressor.ingest_file_async("Test text", "timeout_doc")
        assert result.total_nodes == 1

    @pytest.mark.asyncio
    async def test_embedding_model_retry_on_transient_error(self, handler_context):
        """``RetryPolicy`` repeats an encoder call that fails once with OSError."""
        call_count = 0

        async def flaky_encode(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OSError("Temporary failure")
            return np.random.randn(len(args[0]), 384)

        retry_policy = RetryPolicy(max_retries=3, base_delay=0.1)

        async def encode_with_retry(texts):
            return await retry_policy.execute(flaky_encode, texts)

        with patch.object(
            handler_context["compressor"], "_encode_async", side_effect=encode_with_retry
        ):
            ingest_args = {
                "text": "Test transient error handling",
                "file_id": "test_retry",
            }

            result = await compression_handlers.handle_ingest(handler_context, ingest_args)
            assert isinstance(result, str)
            assert call_count == 2


class TestNetworkIssues:
    @pytest.mark.asyncio
    async def test_network_timeout_external_api(self):
        """The circuit breaker opens after three timeouts and rejects the next call."""
        circuit_breaker = CircuitBreaker(failure_threshold=3, timeout=1.0)

        async def failing_api_call():
            raise asyncio.TimeoutError("API request timed out")

        for _ in range(3):
            with pytest.raises(asyncio.TimeoutError):
                await circuit_breaker.call(failing_api_call)

        assert circuit_breaker.state == "OPEN"

        with pytest.raises(CircuitBreakerOpenError):
            await circuit_breaker.call(failing_api_call)

    @pytest.mark.asyncio
    async def test_network_connection_refused(self):
        """``RetryPolicy`` repeats a refused connection until the third attempt succeeds."""
        call_count = 0

        async def flaky_connection():
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise ConnectionRefusedError("Connection refused")
            return "success"

        retry_policy = RetryPolicy(max_retries=3, base_delay=0.1)
        result = await retry_policy.execute(flaky_connection)

        assert result == "success"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_network_intermittent_failures(self):
        """Every odd call fails, so the second attempt succeeds."""
        call_count = 0

        async def intermittent_operation():
            nonlocal call_count
            call_count += 1
            if call_count % 2 == 1:
                raise ConnectionError("Network glitch")
            return "success"

        retry_policy = RetryPolicy(max_retries=5, base_delay=0.05)
        result = await retry_policy.execute(intermittent_operation)

        assert result == "success"
        assert call_count >= 2

    @pytest.mark.asyncio
    async def test_network_circuit_breaker_half_open_recovery(self):
        """A successful call after the waiting time closes the circuit breaker again."""
        circuit_breaker = CircuitBreaker(failure_threshold=2, timeout=0.5, half_open_max_calls=1)

        async def api_call(should_fail=True):
            if should_fail:
                raise ConnectionError("API unavailable")
            return "success"

        for _ in range(2):
            with pytest.raises(ConnectionError):
                await circuit_breaker.call(api_call, should_fail=True)

        assert circuit_breaker.state == "OPEN"

        await asyncio.sleep(0.6)

        result = await circuit_breaker.call(api_call, should_fail=False)

        assert result == "success"
        assert circuit_breaker.state == "CLOSED"


class TestDataCorruption:
    @pytest.mark.asyncio
    async def test_corrupted_embeddings_nan_values(self, handler_context, sample_text_short):
        """An embedding with NaN is rejected."""

        async def corrupt_encode(*args, **kwargs):
            embeddings = np.random.randn(len(args[0]), 384)
            embeddings[0, 0] = np.nan
            return embeddings

        with patch.object(
            handler_context["compressor"], "_encode_async", side_effect=corrupt_encode
        ):
            ingest_args = {
                "text": sample_text_short,
                "file_id": "test_nan_embeddings",
            }

            with pytest.raises(RuntimeError, match="non-finite embedding"):
                await compression_handlers.handle_ingest(handler_context, ingest_args)

    @pytest.mark.asyncio
    async def test_corrupted_embeddings_inf_values(self, handler_context, sample_text_short):
        """An embedding with an infinite value is rejected."""

        async def corrupt_encode(*args, **kwargs):
            embeddings = np.random.randn(len(args[0]), 384)
            embeddings[0, 0] = np.inf
            return embeddings

        with patch.object(
            handler_context["compressor"], "_encode_async", side_effect=corrupt_encode
        ):
            ingest_args = {
                "text": sample_text_short,
                "file_id": "test_inf_embeddings",
            }

            with pytest.raises(RuntimeError, match="non-finite embedding"):
                await compression_handlers.handle_ingest(handler_context, ingest_args)

    @pytest.mark.asyncio
    async def test_corrupted_version_history(self, handler_context, sample_text_short):
        """The version manager stores content with an invalid checksum."""
        import uuid

        unique_doc_id = f"test_corrupted_version_{uuid.uuid4().hex[:8]}"

        corrupted_content = "<<<CORRUPTED DIFF DATA>>>"
        checksum = "invalid_checksum_12345"

        version = handler_context["version_manager"].add_version(
            unique_doc_id, corrupted_content, checksum
        )

        assert version is not None
        assert version.version_id is not None

    @pytest.mark.asyncio
    async def test_corrupted_cache_file(self, temp_dir):
        """An unreadable cache file leads to an empty cache."""
        cache_file = temp_dir / "embedding_cache.msgpack"
        cache_file.write_bytes(b"corrupted binary data!!!")

        try:
            from src.embedding_cache import LRUEmbeddingCache

            cache = LRUEmbeddingCache(max_entries=100, persist_path=str(cache_file))
            stats = cache.get_stats()
            assert stats["entries"] == 0
        except ImportError:
            pytest.skip("embedding_cache not available")
