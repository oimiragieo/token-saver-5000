"""Throughput, latency, memory use, cache effectiveness and bursts of requests."""

import asyncio
import time
import numpy as np
import pytest
import psutil
import statistics

from src.batch_manager import BatchCompressionManager
from src.embedding_cache import LRUEmbeddingCache


class TestThroughputPerformance:
    @pytest.mark.asyncio
    async def test_throughput_single_document_ingestion(self, compressor, large_document):
        """Ingest the same large text with different ids, including embeddings and the graph."""
        start = time.perf_counter()
        num_docs = 10

        for i in range(num_docs):
            doc_id = f"throughput_test_{i}"
            await compressor.ingest_file_async(large_document, doc_id)

        elapsed = time.perf_counter() - start
        throughput = num_docs / elapsed

        assert throughput > 1.0, f"Throughput {throughput:.2f} docs/sec too slow (expected > 1.0)"
        assert len(compressor.graphs) == num_docs

    @pytest.mark.asyncio
    async def test_throughput_batch_ingestion(self, compressor, performance_documents):
        """Ingest the same 20 documents one after the other and as a batch."""
        sequential_start = time.perf_counter()
        for i, doc in enumerate(performance_documents[:20]):
            await compressor.ingest_file_async(doc.text, f"seq_{i}")
        sequential_elapsed = time.perf_counter() - sequential_start

        compressor.graphs.clear()
        compressor.chunks.clear()
        compressor.file_metadata.clear()

        # Both runs start with an empty cache.
        compressor._embedding_manager._lru_cache.clear()
        batch_start = time.perf_counter()
        manager = BatchCompressionManager(compressor)
        batch_docs = performance_documents[:20]
        results = await manager.compress_batch(batch_docs)
        batch_elapsed = time.perf_counter() - batch_start

        speedup = sequential_elapsed / batch_elapsed
        batch_throughput = 20 / batch_elapsed

        # A batch is not always faster, because Python threads share one interpreter lock.
        assert speedup > 0.5, f"Speedup {speedup:.2f}× too slow (expected > 0.5×)"
        assert batch_throughput > 0.5, f"Batch throughput {batch_throughput:.2f} docs/sec too slow"
        assert len(results) == 20
        assert all(r.success for r in results)

    @pytest.mark.asyncio
    async def test_throughput_compression_speed(self, compressor, large_document):
        doc_id = "compression_speed_test"
        await compressor.ingest_file_async(large_document, doc_id)

        # The measured time includes only the creation of the skeleton.
        start = time.perf_counter()
        skeleton = compressor.read_skeleton(doc_id)
        elapsed = time.perf_counter() - start

        input_tokens = compressor._count_tokens(large_document)
        tokens_per_second = input_tokens / elapsed

        assert (
            tokens_per_second > 500.0
        ), f"Compression speed {tokens_per_second:.0f} tokens/sec too slow (expected > 500)"
        assert len(skeleton) > 0


class TestLatencyPerformance:
    @pytest.mark.asyncio
    async def test_latency_p50_ingestion(self, compressor):
        latencies = []

        for i in range(50):
            doc = f"Test document {i} with some content to analyze. " * 10
            start = time.perf_counter()
            await compressor.ingest_file_async(doc, f"latency_p50_{i}")
            elapsed = time.perf_counter() - start
            latencies.append(elapsed)

        p50 = statistics.median(latencies)

        assert p50 < 1.5, f"Median latency {p50:.3f}s exceeds 1.5s threshold"
        assert len(compressor.graphs) == 50

    @pytest.mark.asyncio
    async def test_latency_p95_compression(self, compressor, large_document):
        """Measure the time to read a skeleton after its document was ingested."""
        latencies = []

        for i in range(50):
            doc_id = f"latency_p95_{i}"
            await compressor.ingest_file_async(large_document, doc_id)

            start = time.perf_counter()
            skeleton = compressor.read_skeleton(doc_id)
            elapsed = time.perf_counter() - start
            assert skeleton
            latencies.append(elapsed)

        latencies.sort()
        p95 = latencies[int(len(latencies) * 0.95)]

        assert p95 < 0.5, f"95th percentile latency {p95:.3f}s exceeds 0.5s threshold"

    @pytest.mark.asyncio
    async def test_latency_p99_expansion(self, compressor, large_document):
        latencies = []

        node_ids = []
        for i in range(50):
            doc_id = f"latency_p99_{i}"
            result = await compressor.ingest_file_async(large_document, doc_id)
            node_ids.append(next(iter(result.node_map)))

        for node_id in node_ids:
            start = time.perf_counter()
            expanded = compressor.modulate_region([node_id])
            latencies.append(time.perf_counter() - start)
            assert compressor.chunks[node_id].text in expanded

        assert len(latencies) == 50
        latencies.sort()
        p99 = latencies[int(len(latencies) * 0.99)]

        assert p99 < 0.5, f"99th percentile expansion latency {p99:.3f}s exceeds 0.5s threshold"


class TestMemoryUsagePerformance:
    @pytest.mark.asyncio
    async def test_memory_usage_baseline(self, compressor):
        """After 100 small documents, the process uses less than 150 MB of additional memory."""
        process = psutil.Process()
        baseline_rss = process.memory_info().rss / 1024 / 1024

        for i in range(100):
            doc = f"Small test document {i}. " * 5
            await compressor.ingest_file_async(doc, f"baseline_{i}")

        after_rss = process.memory_info().rss / 1024 / 1024
        growth = after_rss - baseline_rss

        assert growth < 150.0, f"Memory growth {growth:.1f}MB excessive for 100 small docs"
        assert len(compressor.graphs) == 100

    @pytest.mark.asyncio
    async def test_memory_usage_large_document(self, compressor, large_document):
        """A document of 1,000 sentences needs less than 500 MB of additional memory."""
        process = psutil.Process()
        baseline_rss = process.memory_info().rss / 1024 / 1024

        doc_id = "large_doc_memory_test"
        await compressor.ingest_file_async(large_document, doc_id)
        skeleton = compressor.read_skeleton(doc_id)

        after_rss = process.memory_info().rss / 1024 / 1024
        growth = after_rss - baseline_rss

        assert growth < 500.0, f"Memory growth {growth:.1f}MB excessive for single large document"
        assert len(skeleton) > 0

    @pytest.mark.asyncio
    async def test_memory_usage_batch_processing(self, compressor, performance_documents):
        """A second batch needs less than half of the additional memory of the first batch."""
        process = psutil.Process()
        baseline_rss = process.memory_info().rss / 1024 / 1024

        from src.batch_manager import BatchDocument

        manager = BatchCompressionManager(compressor)
        batch1_docs = [
            BatchDocument(f"batch1_{i}", doc.text, doc.metadata)
            for i, doc in enumerate(performance_documents[:50])
        ]
        await manager.compress_batch(batch1_docs)

        after_batch1_rss = process.memory_info().rss / 1024 / 1024
        batch1_growth = after_batch1_rss - baseline_rss

        compressor.graphs.clear()
        compressor.chunks.clear()
        compressor.file_metadata.clear()

        # These documents have other texts, so they are encoded again.
        batch2_docs = [
            BatchDocument(f"batch2_{i}", doc.text, doc.metadata)
            for i, doc in enumerate(performance_documents[50:100])
        ]
        await manager.compress_batch(batch2_docs)

        after_batch2_rss = process.memory_info().rss / 1024 / 1024
        batch2_growth = after_batch2_rss - after_batch1_rss

        # More growth would mean that memory is not reused.
        leak_ratio = batch2_growth / batch1_growth if batch1_growth > 0 else 0

        assert leak_ratio < 0.5, (
            f"Memory leak detected: Batch 2 growth {batch2_growth:.1f}MB is "
            f"{leak_ratio:.1%} of Batch 1 growth {batch1_growth:.1f}MB (expected < 50%)"
        )


class TestCacheEffectiveness:
    def test_cache_hit_rate_repeated_documents(self, monkeypatch):
        from src.embeddings import EmbeddingManager

        monkeypatch.setattr(EmbeddingManager, "_instance", None)
        manager = EmbeddingManager()
        doc = "Cache hit test for the same document."
        expected = manager.encode(doc)
        for _ in range(100):
            np.testing.assert_array_equal(manager.encode(doc), expected)
        stats = manager.get_cache_stats()["lru_cache"]
        assert stats["entries"] == 1
        assert stats["misses"] == 1
        assert stats["hits"] == 100

    def test_cache_memory_overhead(self):
        cache = LRUEmbeddingCache(max_entries=10_000)
        process = psutil.Process()
        before = process.memory_info().rss
        for i in range(cache.max_entries):
            cache.put(str(i), np.full(384, i, dtype=np.float32))
        growth = process.memory_info().rss - before
        stats = cache.get_stats()
        assert stats["entries"] == 10_000
        assert stats["evictions"] == 0
        assert stats["memory_mb"] >= 10_000 * 384 * 4 / 1024**2
        assert growth < 50 * 1024**2

    def test_cache_eviction_performance(self):
        cache = LRUEmbeddingCache(max_entries=10_000)
        vector = np.ones(384, dtype=np.float32)
        for i in range(cache.max_entries):
            cache.put(str(i), vector)
        assert cache.get("0") is not None  # "0" becomes the most recently used entry.
        elapsed = []
        for i in range(200):
            start = time.perf_counter()
            cache.put(f"new-{i}", vector)
            elapsed.append(time.perf_counter() - start)
        stats = cache.get_stats()
        assert stats["entries"] == cache.max_entries
        assert stats["evictions"] == 200
        assert cache.get("0") is not None
        assert cache.get("1") is None
        assert statistics.mean(elapsed) * 1000 < 50.0


class TestBurstCapacity:
    @pytest.mark.asyncio
    async def test_concurrent_10_documents(self, compressor, performance_documents):
        """Ten documents are ingested concurrently in less than 15 seconds and without errors."""
        start = time.perf_counter()

        tasks = [
            compressor.ingest_file_async(doc.text, f"concurrent_10_{i}")
            for i, doc in enumerate(performance_documents[:10])
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        elapsed = time.perf_counter() - start

        errors = [r for r in results if isinstance(r, Exception)]

        assert len(errors) == 0, f"Encountered {len(errors)} errors in 10 concurrent ingestions"
        assert elapsed < 15.0, f"10 concurrent documents took {elapsed:.1f}s (expected < 15s)"

    @pytest.mark.asyncio
    async def test_concurrent_50_documents(self, compressor, performance_documents):
        """Less than 5% of 50 concurrent ingestions fail, and all end within 90 seconds."""
        start = time.perf_counter()

        tasks = [
            compressor.ingest_file_async(doc.text, f"concurrent_50_{i}")
            for i, doc in enumerate(performance_documents[:50])
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        elapsed = time.perf_counter() - start

        errors = [r for r in results if isinstance(r, Exception)]
        error_rate = len(errors) / len(results)

        assert error_rate < 0.05, f"Error rate {error_rate:.1%} exceeds 5% threshold"
        assert elapsed < 90.0, f"50 concurrent documents took {elapsed:.1f}s (expected < 90s)"

    @pytest.mark.asyncio
    async def test_concurrent_100_documents_with_rate_limiting(
        self, compressor, performance_documents
    ):
        """The batch manager ingests 100 documents, at most four at a time.

        Less than 10% of them fail, and all end within 180 seconds.
        """
        start = time.perf_counter()

        from src.batch_manager import BatchDocument

        manager = BatchCompressionManager(compressor, max_concurrent=4)
        batch_docs = [
            BatchDocument(f"concurrent_100_{i}", doc.text, doc.metadata)
            for i, doc in enumerate(performance_documents[:100])
        ]
        results = await manager.compress_batch(batch_docs)

        elapsed = time.perf_counter() - start

        successes = sum(1 for r in results if r.success)
        failures = sum(1 for r in results if not r.success)
        error_rate = failures / len(results)

        assert error_rate < 0.10, f"Error rate {error_rate:.1%} exceeds 10% threshold under load"
        assert successes >= 90, f"Only {successes}/100 documents succeeded (expected >= 90)"
        assert elapsed < 180.0, f"100 concurrent documents took {elapsed:.1f}s (expected < 180s)"
