"""Tests for the embedding cache: expiry, eviction, errors on disk, edge cases and the singleton."""

import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.embedding_cache import LRUEmbeddingCache, get_embedding_cache


@pytest.fixture
def temp_cache_file():
    with tempfile.NamedTemporaryFile(suffix=".msgpack", delete=False) as f:
        temp_path = f.name
    yield temp_path
    if Path(temp_path).exists():
        Path(temp_path).unlink()


@pytest.fixture
def sample_embeddings():
    return {
        "text1": np.random.rand(384),
        "text2": np.random.rand(384),
        "text3": np.random.rand(384),
    }


class TestTTLExpiration:
    def test_get_with_expired_entry(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, ttl_seconds=1)

        cache.put("test_text", sample_embeddings["text1"])

        assert cache.get("test_text") is not None

        time.sleep(1.1)

        result = cache.get("test_text")
        assert result is None

        stats = cache.get_stats()
        assert stats["misses"] == 1

    def test_get_with_non_expired_entry(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, ttl_seconds=10)

        cache.put("test_text", sample_embeddings["text1"])

        result = cache.get("test_text")
        assert result is not None
        np.testing.assert_array_equal(result, sample_embeddings["text1"])

    def test_ttl_disabled_entries_never_expire(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, ttl_seconds=None)

        cache.put("test_text", sample_embeddings["text1"])

        time.sleep(0.1)

        result = cache.get("test_text")
        assert result is not None

    def test_ttl_expiration_boundary(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, ttl_seconds=0.5)

        cache.put("test_text", sample_embeddings["text1"])

        time.sleep(0.4)
        assert cache.get("test_text") is not None

        time.sleep(0.2)
        assert cache.get("test_text") is None

    def test_ttl_with_multiple_entries(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, ttl_seconds=0.5)

        cache.put("text1", sample_embeddings["text1"])

        time.sleep(0.3)

        cache.put("text2", sample_embeddings["text2"])

        time.sleep(0.3)

        assert cache.get("text1") is None

        assert cache.get("text2") is not None

    def test_ttl_updates_on_put(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, ttl_seconds=0.5)

        cache.put("test_text", sample_embeddings["text1"])

        time.sleep(0.4)

        cache.put("test_text", sample_embeddings["text2"])

        time.sleep(0.4)

        result = cache.get("test_text")
        assert result is not None


class TestPersistenceErrorHandling:
    def test_save_to_disk_with_no_persist_path(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, persist_path=None)

        cache.put("test_text", sample_embeddings["text1"])

        cache._save_to_disk()

    def test_save_to_disk_with_write_error(self, temp_cache_file, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, persist_path=temp_cache_file)

        cache.put("test_text", sample_embeddings["text1"])

        with patch("builtins.open", side_effect=PermissionError("Permission denied")):
            cache._save_to_disk()

    def test_save_to_disk_with_msgpack_error(self, temp_cache_file, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, persist_path=temp_cache_file)

        cache.put("test_text", sample_embeddings["text1"])

        with patch("msgpack.pack", side_effect=Exception("Msgpack error")):
            cache._save_to_disk()

    def test_load_from_disk_with_no_file(self, temp_cache_file):
        if Path(temp_cache_file).exists():
            Path(temp_cache_file).unlink()

        cache = LRUEmbeddingCache(max_entries=10, persist_path=temp_cache_file)

        assert len(cache._cache) == 0

    def test_load_from_disk_with_corrupted_file(self, temp_cache_file):
        with open(temp_cache_file, "wb") as f:
            f.write(b"CORRUPTED DATA")

        cache = LRUEmbeddingCache(max_entries=10, persist_path=temp_cache_file)

        assert len(cache._cache) == 0

    def test_load_from_disk_with_msgpack_error(self, temp_cache_file):
        import msgpack

        with open(temp_cache_file, "wb") as f:
            msgpack.pack({"invalid": "structure"}, f)

        with patch("msgpack.unpack", side_effect=Exception("Unpack error")):
            cache = LRUEmbeddingCache(max_entries=10, persist_path=temp_cache_file)
            assert len(cache._cache) == 0


class TestEdgeCasesAndBoundaries:
    def test_put_updates_existing_key(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10)

        cache.put("test_text", sample_embeddings["text1"])

        result1 = cache.get("test_text")
        np.testing.assert_array_equal(result1, sample_embeddings["text1"])

        cache.put("test_text", sample_embeddings["text2"])

        result2 = cache.get("test_text")
        np.testing.assert_array_equal(result2, sample_embeddings["text2"])

        stats = cache.get_stats()
        assert stats["entries"] == 1

    def test_clear_method_with_logging(self, sample_embeddings, caplog):
        import logging

        caplog.set_level(logging.INFO)

        cache = LRUEmbeddingCache(max_entries=10)

        for i in range(3):
            cache.put(f"text{i}", sample_embeddings["text1"])

        cache.clear()

        stats = cache.get_stats()
        assert stats["entries"] == 0

        assert "Embedding cache cleared" in caplog.text

    def test_get_stats_with_zero_requests(self):
        """Without requests the hit rate is 0 and no division by zero occurs."""
        cache = LRUEmbeddingCache(max_entries=10)

        stats = cache.get_stats()

        assert stats["hit_rate"] == 0.0
        assert stats["hits"] == 0
        assert stats["misses"] == 0

    def test_cache_with_max_entries_zero(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=0)

        cache.put("test_text", sample_embeddings["text1"])

        assert cache.get_stats()["utilization"] == 0

        assert cache._evictions > 0

    def test_persist_on_destructor(self, temp_cache_file, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, persist_path=temp_cache_file)

        cache.put("test_text", sample_embeddings["text1"])

        cache.__del__()

        assert Path(temp_cache_file).exists()

        cache2 = LRUEmbeddingCache(max_entries=10, persist_path=temp_cache_file)

        assert cache2.get("test_text") is not None

    def test_destructor_swallows_shutdown_errors(self, temp_cache_file, sample_embeddings):
        """The destructor does not raise an error while saving.

        It also runs at interpreter exit.
        """
        cache = LRUEmbeddingCache(max_entries=10, persist_path=temp_cache_file)
        cache.put("test_text", sample_embeddings["text1"])

        with patch.object(cache, "_save_to_disk", side_effect=NameError("open missing")):
            cache.__del__()


class TestSingletonAndMemory:
    def test_get_embedding_cache_singleton(self):
        import src.embedding_cache

        src.embedding_cache._cache_instance = None

        cache1 = get_embedding_cache(max_entries=100)

        cache2 = get_embedding_cache(max_entries=200)  # Ignored, because the cache exists.

        assert cache1 is cache2

        assert cache1.max_entries == 100

    def test_get_embedding_cache_with_persist_path(self, temp_cache_file):
        import src.embedding_cache

        src.embedding_cache._cache_instance = None

        cache = get_embedding_cache(persist_path=temp_cache_file, ttl_seconds=60)

        assert cache.persist_path == Path(temp_cache_file)
        assert cache.ttl_seconds == 60

    def test_memory_usage_calculation(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10)

        for i in range(5):
            cache.put(f"text{i}", sample_embeddings["text1"], {"metadata": f"value{i}"})

        stats = cache.get_stats()

        assert stats["memory_mb"] > 0

        assert stats["utilization"] == 0.5  # 5 of 10 entries


class TestStatisticsAndFiles:
    def test_get_with_default_value(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10)

        default_embedding = np.zeros(384)

        result = cache.get("nonexistent", default=default_embedding)

        np.testing.assert_array_equal(result, default_embedding)

    def test_batch_operations_with_ttl(self, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, ttl_seconds=0.5)

        texts = ["text1", "text2", "text3"]
        embeddings = [sample_embeddings["text1"] for _ in range(3)]
        cache.put_batch(texts, embeddings)

        results1, miss_indices1 = cache.get_batch(texts)
        assert len(miss_indices1) == 0

        time.sleep(0.6)

        results2, miss_indices2 = cache.get_batch(texts)
        assert len(miss_indices2) == 3

    def test_concurrent_access_simulation(self, sample_embeddings):
        import threading

        cache = LRUEmbeddingCache(max_entries=100)

        results = []

        def add_entries(start_idx):
            for i in range(start_idx, start_idx + 10):
                cache.put(f"text{i}", sample_embeddings["text1"])
                results.append(i)

        threads = []
        for i in range(3):
            t = threading.Thread(target=add_entries, args=(i * 10,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert len(results) == 30

        stats = cache.get_stats()
        assert stats["entries"] <= 100

    def test_persist_method_calls_save_to_disk(self, temp_cache_file, sample_embeddings):
        cache = LRUEmbeddingCache(max_entries=10, persist_path=temp_cache_file)

        cache.put("test_text", sample_embeddings["text1"])

        cache.persist()

        assert Path(temp_cache_file).exists()
        assert Path(temp_cache_file).stat().st_size > 0

    def test_cache_key_generation_consistency(self):
        cache = LRUEmbeddingCache(max_entries=10)

        key1 = cache._make_key("hello world")
        key2 = cache._make_key("hello world")

        assert key1 == key2

        key3 = cache._make_key("different text")

        assert key1 != key3
