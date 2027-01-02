"""Tests for the ONNX and TF-IDF embeddings, the embedding cache and the choice of a tier."""

import numpy as np
import pytest
import tempfile
import os

# These imports need optional packages. Tests are skipped if a package is missing.
try:
    from src.embeddings_onnx import ONNXEmbeddingManager

    from tests.test_onnx_torch_free_path import _model_is_cached

    import onnxruntime  # noqa: F401
    import tokenizers  # noqa: F401

    ONNX_AVAILABLE = _model_is_cached()
except (ImportError, ModuleNotFoundError):
    ONNX_AVAILABLE = False

try:
    from src.embeddings_tfidf import TFIDFEmbeddingManager

    TFIDF_AVAILABLE = True
except ImportError:
    TFIDF_AVAILABLE = False

try:
    from src.embedding_cache import LRUEmbeddingCache

    CACHE_AVAILABLE = True
except ImportError:
    CACHE_AVAILABLE = False

try:
    from src.embeddings import EmbeddingManager, EmbeddingTier

    TIER_SWITCHING_AVAILABLE = True
except ImportError:
    TIER_SWITCHING_AVAILABLE = False


@pytest.mark.skipif(not ONNX_AVAILABLE, reason="ONNX dependencies or cached model missing")
class TestONNXEmbeddings:
    def test_onnx_manager_initialization(self):
        manager = ONNXEmbeddingManager(model_name="sentence-transformers/all-MiniLM-L6-v2")

        assert manager.model_name == "sentence-transformers/all-MiniLM-L6-v2"
        assert manager.quantized is True
        assert manager._initialized is False  # the model is loaded on first use

    def test_onnx_encode_single_text(self):
        manager = ONNXEmbeddingManager()

        embedding = manager.encode("hello world")

        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (1, 384)  # dimension of the default model
        assert np.linalg.norm(embedding) > 0

    def test_onnx_encode_multiple_texts(self):
        manager = ONNXEmbeddingManager()

        texts = ["hello world", "foo bar", "test document"]
        embeddings = manager.encode(texts)

        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (3, 384)
        assert not np.array_equal(embeddings[0], embeddings[1])

    def test_onnx_normalization(self):
        manager = ONNXEmbeddingManager()

        embedding_normalized = manager.encode("hello world", normalize=True)
        norm = np.linalg.norm(embedding_normalized)
        assert np.isclose(norm, 1.0, atol=1e-5)

        embedding_raw = manager.encode("hello world", normalize=False)
        norm_raw = np.linalg.norm(embedding_raw)
        assert not np.isclose(norm_raw, 1.0, atol=1e-5)

    def test_onnx_get_embedding_dim(self):
        manager = ONNXEmbeddingManager()

        dim = manager.get_embedding_dim()
        assert dim == 384  # dimension of the default model

    def test_onnx_memory_usage(self):
        manager = ONNXEmbeddingManager()
        manager.encode("test")

        memory_stats = manager.get_memory_usage()

        assert "rss_mb" in memory_stats
        assert "vms_mb" in memory_stats
        assert "percent" in memory_stats
        assert memory_stats["rss_mb"] > 0


@pytest.mark.skipif(not TFIDF_AVAILABLE, reason="sklearn not installed")
class TestTFIDFEmbeddings:
    def test_tfidf_manager_initialization(self):
        manager = TFIDFEmbeddingManager(max_features=5000, ngram_range=(1, 2))

        assert manager.max_features == 5000
        assert manager.ngram_range == (1, 2)
        assert manager._fitted is False

    def test_tfidf_fit_and_encode(self):
        manager = TFIDFEmbeddingManager(max_features=100)

        corpus = ["hello world", "foo bar", "hello foo"]
        manager.fit(corpus)

        assert manager._fitted is True
        assert manager.get_vocabulary_size() > 0

        embeddings = manager.encode(["hello world", "foo bar"])
        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape[0] == 2
        assert embeddings.shape[1] <= 100  # the value of max_features

    def test_tfidf_fit_transform_with_one_text(self):
        from src.embeddings_tfidf import TFIDFEmbeddingManager

        manager = TFIDFEmbeddingManager()
        assert manager.fit_transform(["hello world"]).shape == (1, manager.get_embedding_dim())

    def test_tfidf_fit_transform(self):
        manager = TFIDFEmbeddingManager(max_features=100)

        corpus = ["hello world", "foo bar", "hello foo"]
        embeddings = manager.fit_transform(corpus)

        assert manager._fitted is True
        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (3, manager.get_embedding_dim())

    def test_tfidf_auto_fit(self):
        """The first call of encode fits the vectorizer if fit was not called."""
        manager = TFIDFEmbeddingManager(max_features=100)

        embeddings = manager.encode(["hello world", "foo bar"])

        assert manager._fitted is True
        assert isinstance(embeddings, np.ndarray)

    def test_tfidf_get_vocabulary_size(self):
        manager = TFIDFEmbeddingManager(max_features=100)

        assert manager.get_vocabulary_size() == 0

        manager.fit(["hello world", "foo bar", "hello foo"])
        assert manager.get_vocabulary_size() > 0

    def test_tfidf_memory_usage(self):
        manager = TFIDFEmbeddingManager(max_features=100)
        manager.fit(["hello world", "foo bar"])

        memory_stats = manager.get_memory_usage()

        assert "vocabulary_mb" in memory_stats
        assert "idf_weights_mb" in memory_stats
        assert "total_mb" in memory_stats
        assert memory_stats["fitted"] is True


@pytest.mark.skipif(not CACHE_AVAILABLE, reason="msgpack not installed")
class TestLRUEmbeddingCache:
    def test_cache_initialization(self):
        cache = LRUEmbeddingCache(max_entries=100, ttl_seconds=3600)

        assert cache.max_entries == 100
        assert cache.ttl_seconds == 3600
        assert cache._hits == 0
        assert cache._misses == 0

    def test_cache_put_and_get(self):
        cache = LRUEmbeddingCache(max_entries=100)

        embedding = np.random.rand(384)
        cache.put("hello world", embedding)

        retrieved = cache.get("hello world")
        assert retrieved is not None
        assert np.array_equal(retrieved, embedding)

        stats = cache.get_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 0

    def test_cache_miss(self):
        cache = LRUEmbeddingCache(max_entries=100)

        retrieved = cache.get("nonexistent")
        assert retrieved is None

        stats = cache.get_stats()
        assert stats["misses"] == 1

    def test_cache_eviction(self):
        cache = LRUEmbeddingCache(max_entries=3)

        for i in range(4):
            embedding = np.random.rand(384)
            cache.put(f"text_{i}", embedding)

        stats = cache.get_stats()
        assert stats["entries"] == 3
        assert stats["evictions"] == 1

        assert cache.get("text_0") is None
        assert cache.get("text_3") is not None

    def test_cache_batch_operations(self):
        cache = LRUEmbeddingCache(max_entries=100)

        texts = ["hello", "world", "foo"]
        embeddings = [np.random.rand(384) for _ in range(3)]
        cache.put_batch(texts, embeddings)

        retrieved_embeddings, miss_indices = cache.get_batch(texts)

        assert len(miss_indices) == 0
        assert len(retrieved_embeddings) == 3

    def test_cache_persistence(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".msgpack", delete=False) as f:
            persist_path = f.name

        try:
            cache = LRUEmbeddingCache(max_entries=100, persist_path=persist_path)

            embedding = np.random.rand(384)
            cache.put("test_text", embedding)

            cache.persist()

            assert os.path.exists(persist_path)

            cache2 = LRUEmbeddingCache(max_entries=100, persist_path=persist_path)
            retrieved = cache2.get("test_text")

            assert retrieved is not None

        finally:
            if os.path.exists(persist_path):
                os.unlink(persist_path)


@pytest.mark.skipif(not TIER_SWITCHING_AVAILABLE, reason="Tier switching not available")
class TestEmbeddingTierSwitching:
    @pytest.fixture(autouse=True)
    def _isolate_embedding_manager_singleton(self):
        """Remove the shared EmbeddingManager before each test and restore it afterwards.

        The first instance decides the tier for the whole process. The tests of this class
        create a manager with a given tier, so no other instance may exist.
        """
        orig = EmbeddingManager._instance
        EmbeddingManager.reset_for_testing()
        yield
        EmbeddingManager._instance = orig

    def test_tier_initialization(self):
        # The packages of the other tiers may be missing in CI, so this test uses STANDARD.
        manager = EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=True)

        assert manager.get_tier() == EmbeddingTier.STANDARD

    def test_tier_switching(self):
        manager = EmbeddingManager()

        manager.set_tier(EmbeddingTier.ONNX)
        assert manager.get_tier() == EmbeddingTier.ONNX

        manager.set_tier(EmbeddingTier.TFIDF)
        assert manager.get_tier() == EmbeddingTier.TFIDF

    def test_standard_tier_encoding(self):
        manager = EmbeddingManager(tier=EmbeddingTier.STANDARD)

        embeddings = manager.encode(["hello world", "foo bar"])

        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape[0] == 2
        assert embeddings.shape[1] > 0

    @pytest.mark.skipif(not ONNX_AVAILABLE, reason="ONNX not available")
    def test_onnx_tier_encoding(self):
        manager = EmbeddingManager(tier=EmbeddingTier.ONNX)

        embeddings = manager.encode(["hello world", "foo bar"])

        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (2, 384)

    @pytest.mark.skipif(not TFIDF_AVAILABLE, reason="TF-IDF not available")
    def test_tfidf_tier_encoding(self):
        manager = EmbeddingManager(tier=EmbeddingTier.TFIDF)

        texts = ["hello world", "foo bar", "test document"]
        manager._tfidf_manager = TFIDFEmbeddingManager()
        manager._tfidf_manager.fit(texts)

        embeddings = manager.encode(["hello world", "foo bar"])

        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape[0] == 2

    def test_cache_stats_with_tier(self):
        manager = EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=True)

        # The manager may already exist with another tier.
        manager.set_tier(EmbeddingTier.STANDARD)

        stats = manager.get_cache_stats()

        assert "tier" in stats
        assert stats["tier"] == "standard"
        assert "cache_enabled" in stats
        assert stats["cache_enabled"] is True
