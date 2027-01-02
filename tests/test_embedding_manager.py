"""Additional tests for the embedding manager."""

import re
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
import threading


class TestEmbeddingManager:
    def _reset_singleton(self):
        from src.embeddings import EmbeddingManager

        EmbeddingManager._instance = None

    def test_encode_tier_routing_standard(self):
        self._reset_singleton()
        with patch("src.embeddings.SentenceTransformer") as MockST:
            mock_model = MockST.return_value
            mock_model.encode.return_value = np.array([[0.1, 0.2]])
            from src.embeddings import EmbeddingManager, EmbeddingTier

            mgr = EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=False)
            result = mgr.encode(["hello"])
            assert result.shape == (1, 2)
        self._reset_singleton()

    def test_encode_tier_routing_onnx(self):
        self._reset_singleton()
        with patch("src.embeddings.SentenceTransformer"):
            from src.embeddings import EmbeddingManager, EmbeddingTier

            mgr = EmbeddingManager(tier=EmbeddingTier.ONNX, enable_cache=False)
            mock_onnx = MagicMock()
            mock_onnx.encode.return_value = np.array([[0.3, 0.4]])
            mgr._onnx_manager = mock_onnx
            with patch("src.embeddings.ONNX_AVAILABLE", True):
                result = mgr.encode(["hello"])
            assert result.shape == (1, 2)
        self._reset_singleton()

    def test_encode_tier_routing_tfidf(self):
        self._reset_singleton()
        with patch("src.embeddings.SentenceTransformer"):
            from src.embeddings import EmbeddingManager, EmbeddingTier

            mgr = EmbeddingManager(tier=EmbeddingTier.TFIDF, enable_cache=False)
            mock_tfidf = MagicMock()
            mock_tfidf.encode.return_value = np.array([[0.5, 0.6]])
            mgr._tfidf_manager = mock_tfidf
            with patch("src.embeddings.TFIDF_AVAILABLE", True):
                result = mgr.encode(["hello"])
            assert result.shape == (1, 2)
        self._reset_singleton()

    def test_encode_with_fallback_neural_request_refuses_silent_tfidf(self):
        """If no neural backend works, an ONNX request raises instead of using TF-IDF."""
        self._reset_singleton()
        with patch("src.embeddings.SentenceTransformer"):
            from src.embeddings import EmbeddingManager, EmbeddingTier

            mgr = EmbeddingManager(tier=EmbeddingTier.ONNX, enable_cache=False)

            mock_tfidf = MagicMock()
            mock_tfidf.encode.return_value = np.array([[0.1, 0.2]])

            # TF-IDF is available but must not replace the requested tier.
            with patch.object(mgr, "_encode_standard", side_effect=Exception("fail")):
                with patch("src.embeddings.ONNX_AVAILABLE", False):
                    with patch("src.embeddings.TFIDF_AVAILABLE", True):
                        mgr._tfidf_manager = mock_tfidf
                        with pytest.raises(RuntimeError):
                            mgr._encode_with_fallback(["hello"], EmbeddingTier.ONNX, True)
        self._reset_singleton()

    def test_encode_all_tiers_fail(self):
        self._reset_singleton()
        with patch("src.embeddings.SentenceTransformer"):
            from src.embeddings import EmbeddingManager, EmbeddingTier

            mgr = EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=False)
            with patch.object(mgr, "_encode_standard", side_effect=Exception("fail")):
                with patch("src.embeddings.ONNX_AVAILABLE", False):
                    with patch("src.embeddings.TFIDF_AVAILABLE", False):
                        with pytest.raises(RuntimeError, match="All embedding tiers failed"):
                            mgr._encode_with_fallback(["hello"], EmbeddingTier.STANDARD, True)
        self._reset_singleton()

    def test_encode_single_text_string(self):
        self._reset_singleton()
        with patch("src.embeddings.SentenceTransformer") as MockST:
            mock_model = MockST.return_value
            mock_model.encode.return_value = np.array([[0.1, 0.2]])
            from src.embeddings import EmbeddingManager, EmbeddingTier

            mgr = EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=False)
            result = mgr.encode("single string")
            assert result.shape[0] == 1
        self._reset_singleton()

    def test_encode_fallback_on_tier_failure(self):
        self._reset_singleton()
        with patch("src.embeddings.SentenceTransformer") as MockST:
            mock_model = MockST.return_value
            mock_model.encode.return_value = np.array([[0.9, 0.8]])
            from src.embeddings import EmbeddingManager, EmbeddingTier

            mgr = EmbeddingManager(tier=EmbeddingTier.ONNX, enable_cache=False)
            # Without ONNX the STANDARD tier is used.
            with patch("src.embeddings.ONNX_AVAILABLE", False):
                result = mgr.encode(["hello"], tier=EmbeddingTier.ONNX)
            assert result.shape == (1, 2)
        self._reset_singleton()


class TestONNXEmbeddingManager:
    def test_init_defaults(self, tmp_path):
        from src.embeddings_onnx import ONNXEmbeddingManager

        # The default model of the ONNX tier is the default text model.
        from src.constants import DEFAULT_TEXT_MODEL

        mgr = ONNXEmbeddingManager(cache_dir=str(tmp_path / "cache"))
        assert mgr.model_name == DEFAULT_TEXT_MODEL
        assert mgr.quantized is True
        assert mgr._initialized is False

    def test_initialize_loads_an_exported_model(self, tmp_path):
        """A model with its tokenizer file is loaded once and without optimum."""
        from src.embeddings_onnx import ONNXEmbeddingManager

        runtime, tokenizers = MagicMock(), MagicMock()
        mgr = ONNXEmbeddingManager(cache_dir=str(tmp_path))
        with patch.dict(
            "sys.modules", {"onnxruntime": runtime, "tokenizers": tokenizers, "optimum": None}
        ):
            with (
                patch.object(mgr, "_find_onnx_file", return_value=tmp_path / "model.onnx"),
                patch.object(mgr, "_find_tokenizer_file", return_value=tmp_path / "tokenizer.json"),
                patch.object(mgr, "_read_config_hidden_size", return_value=384),
            ):
                mgr._initialize()
                mgr._initialize()

        runtime.InferenceSession.assert_called_once()
        assert mgr._initialized is True
        assert mgr._raw_ort is True

    def test_initialize_import_error(self, tmp_path):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager(cache_dir=str(tmp_path / "cache"))
        with patch.dict("sys.modules", {"onnxruntime": None}):
            with pytest.raises(ImportError):
                mgr._initialize()

        assert mgr._initialized is False

    def test_initialize_already_initialized(self, tmp_path):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager(cache_dir=str(tmp_path / "cache"))
        mgr._initialized = True
        mgr._initialize()
        assert mgr._initialized is True

    def test_encode_calls_initialize(self, tmp_path):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager(cache_dir=str(tmp_path / "cache"))

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": MagicMock(),
            "attention_mask": MagicMock(),
        }
        mock_session = MagicMock()
        mock_output = MagicMock()
        mock_output.last_hidden_state = MagicMock()
        mock_session.return_value = mock_output

        mgr._tokenizer = mock_tokenizer
        mgr._session = mock_session

        with patch.object(mgr, "_initialize"):
            with patch.object(mgr, "_cls_pooling") as mock_pool:
                mock_tensor = MagicMock()
                mock_tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array(
                    [[0.1, 0.2]]
                )
                mock_pool.return_value = mock_tensor
                result = mgr.encode(["hello"])
                assert result.shape == (1, 2)

    def test_encode_single_string(self, tmp_path):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager(cache_dir=str(tmp_path / "cache"))
        mgr._tokenizer = MagicMock()
        mgr._session = MagicMock()

        with patch.object(mgr, "_initialize"):
            with patch.object(mgr, "_cls_pooling") as mock_pool:
                mock_tensor = MagicMock()
                mock_tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array(
                    [[0.5]]
                )
                mock_pool.return_value = mock_tensor
                result = mgr.encode("single", normalize=False)
                assert result.shape == (1, 1)

    def test_encode_with_normalization(self, tmp_path):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager(cache_dir=str(tmp_path / "cache"))
        mgr._tokenizer = MagicMock()
        mgr._session = MagicMock()

        with patch.object(mgr, "_initialize"):
            with patch.object(mgr, "_cls_pooling") as mock_pool:
                mock_tensor = MagicMock()
                mock_tensor.detach.return_value.cpu.return_value.numpy.return_value = np.array(
                    [[3.0, 4.0]]
                )
                mock_pool.return_value = mock_tensor
                result = mgr.encode(["test"], normalize=True)
                np.testing.assert_allclose(np.linalg.norm(result[0]), 1.0, atol=1e-5)

    def test_encode_inference_error(self, tmp_path):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager(cache_dir=str(tmp_path / "cache"))
        mgr._tokenizer = MagicMock()
        mgr._session = MagicMock(side_effect=Exception("ONNX failure"))

        with patch.object(mgr, "_initialize"):
            with pytest.raises(Exception, match="ONNX failure"):
                mgr.encode(["hello"])

    def test_get_embedding_dim(self, tmp_path):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager(cache_dir=str(tmp_path / "cache"))
        mgr._initialized = True
        mgr._tokenizer = MagicMock()
        mgr._tokenizer.model_max_length = 512
        dim = mgr.get_embedding_dim()
        assert dim == 384

    def test_get_memory_usage(self, tmp_path):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager(cache_dir=str(tmp_path / "cache"))
        mgr._session = MagicMock()
        mock_psutil = MagicMock()
        mock_proc = MagicMock()
        mock_proc.memory_info.return_value = MagicMock(rss=100 * 1024 * 1024, vms=200 * 1024 * 1024)
        mock_proc.memory_percent.return_value = 5.0
        mock_psutil.Process.return_value = mock_proc
        with patch.dict("sys.modules", {"psutil": mock_psutil}):
            stats = mgr.get_memory_usage()
        assert "rss_mb" in stats
        assert stats["rss_mb"] == pytest.approx(100.0)


class TestEmbeddingManager_boost3:
    def _reset_singleton(self):
        from src.embeddings import EmbeddingManager

        EmbeddingManager._instance = None

    def test_encode_unknown_tier_raises(self):
        self._reset_singleton()
        import src.embeddings as emb_mod
        from src.embeddings import EmbeddingManager, EmbeddingTier

        # Build a manager with no model available.
        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr._model_cache = {}
        mgr._cache_lock = threading.Lock()
        mgr._lru_cache = None
        mgr._onnx_manager = None
        mgr._tfidf_manager = None
        mgr._tier = EmbeddingTier.STANDARD
        mgr._enable_cache = False

        # Only ONNX can replace the STANDARD tier. TF-IDF is used only on request, so the request
        # fails although TF-IDF is marked as available.
        err = RuntimeError("no model")
        with (
            patch.object(mgr, "_encode_standard", side_effect=err),
            patch.object(mgr, "_encode_onnx", side_effect=err),
            patch.object(mgr, "_encode_tfidf", side_effect=err),
            patch.object(emb_mod, "ONNX_AVAILABLE", True),
            patch.object(emb_mod, "TFIDF_AVAILABLE", True),
        ):
            with pytest.raises(RuntimeError):
                mgr._encode_with_fallback(["test"], EmbeddingTier.STANDARD, True)

    def test_code_embedder_fallback(self):
        self._reset_singleton()
        from src.embeddings import EmbeddingManager

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr._model_cache = {}
        mgr._cache_lock = threading.Lock()

        mock_model = MagicMock()
        with patch.object(
            mgr, "_get_or_create_model", side_effect=[Exception("code fail"), mock_model]
        ):
            result = mgr.get_code_embedder("bad-model")
            assert result is mock_model

    def test_clear_cache(self):
        self._reset_singleton()
        from src.embeddings import EmbeddingManager

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr._model_cache = {"model1": MagicMock()}
        mgr._cache_lock = threading.Lock()

        mgr.clear_cache()
        assert len(mgr._model_cache) == 0

    def test_get_stats_with_onnx_and_tfidf(self):
        self._reset_singleton()
        from src.embeddings import EmbeddingManager, EmbeddingTier

        mgr = EmbeddingManager.__new__(EmbeddingManager)
        mgr._model_cache = {"clip-ViT-B-32": MagicMock()}
        mgr._cache_lock = threading.Lock()
        mgr._tier = EmbeddingTier.STANDARD
        mgr._enable_cache = False
        mgr._lru_cache = None
        mgr._onnx_manager = MagicMock()
        mgr._onnx_manager.get_memory_usage.return_value = {"rss_mb": 10}
        mgr._tfidf_manager = MagicMock()
        mgr._tfidf_manager.get_memory_usage.return_value = {"size_mb": 5}

        stats = mgr.get_cache_stats()
        assert "onnx_manager" in stats
        assert "tfidf_manager" in stats
        assert stats["estimated_memory_mb"] == 150  # Estimate for a CLIP model


class TestONNXEmbeddings:
    def test_onnx_init_import_error(self):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager()
        with patch.dict("sys.modules", {"onnxruntime": None}):
            with pytest.raises(ImportError):
                mgr._initialize()

    def test_onnx_singleton_creation(self):
        import src.embeddings_onnx as onnx_mod

        onnx_mod._onnx_manager_instance = None

        with patch.object(onnx_mod, "ONNXEmbeddingManager") as MockMgr:
            mock_instance = MagicMock()
            MockMgr.return_value = mock_instance

            result = onnx_mod.get_onnx_embedding_manager()
            assert result is mock_instance

        onnx_mod._onnx_manager_instance = None

    def test_onnx_mean_pooling(self):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager()
        import torch

        token_emb = torch.randn(1, 5, 384)
        attn_mask = torch.ones(1, 5, dtype=torch.long)
        result = mgr._mean_pooling(token_emb, attn_mask)
        assert result.shape == (1, 384)

    def test_onnx_get_embedding_dim(self):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager()
        mgr._initialized = True
        mgr._tokenizer = MagicMock()
        mgr._tokenizer.model_max_length = 512
        assert mgr.get_embedding_dim() == 384


class TestEmbeddingsImports:
    def test_cache_warning_when_unavailable(self):
        from src.embeddings import EmbeddingManager

        original = EmbeddingManager._instance
        EmbeddingManager._instance = None
        try:
            with patch("src.embeddings.CACHE_AVAILABLE", False):
                with patch("src.embeddings.SentenceTransformer"):
                    mgr = EmbeddingManager(enable_cache=True)
                    assert mgr._lru_cache is None
        finally:
            EmbeddingManager._instance = original

    def test_encode_unknown_tier(self):
        from src.embeddings import EmbeddingManager

        original = EmbeddingManager._instance
        EmbeddingManager._instance = None
        try:
            with patch("src.embeddings.SentenceTransformer"):
                mgr = EmbeddingManager()
                fake_tier = MagicMock()
                fake_tier.value = "fake"
                with patch.object(
                    mgr, "_encode_with_fallback", return_value=np.random.rand(1, 384)
                ):
                    result = mgr.encode(["hello"], tier=fake_tier)
                    assert result.shape[0] == 1
        finally:
            EmbeddingManager._instance = original

    def test_encode_with_cache_partial_hit(self):
        from src.embeddings import EmbeddingManager

        original = EmbeddingManager._instance
        EmbeddingManager._instance = None
        try:
            with patch("src.embeddings.SentenceTransformer") as mock_st:
                mock_model = MagicMock()
                mock_model.encode.return_value = np.random.rand(1, 384)
                mock_st.return_value = mock_model

                mock_cache = MagicMock()
                cached = [np.random.rand(384), None]
                mock_cache.get_batch.return_value = (
                    cached,
                    [1],
                )  # The text with index 1 is not in the cache.

                mgr = EmbeddingManager()
                mgr._lru_cache = mock_cache

                from src.embeddings import EmbeddingTier

                result = mgr.encode(["cached_text", "uncached_text"], tier=EmbeddingTier.STANDARD)
                assert result.shape[0] == 2
                mock_cache.put_batch.assert_called_once()
        finally:
            EmbeddingManager._instance = original

    def test_get_image_embedder(self):
        from src.embeddings import EmbeddingManager

        original = EmbeddingManager._instance
        EmbeddingManager._instance = None
        try:
            with patch("src.embeddings.SentenceTransformer"):
                mgr = EmbeddingManager()
                mgr.get_image_embedder()
        finally:
            EmbeddingManager._instance = original

    def test_encode_tfidf_fallback(self):
        from src.embeddings import EmbeddingManager

        original = EmbeddingManager._instance
        EmbeddingManager._instance = None
        try:
            with patch("src.embeddings.SentenceTransformer"):
                with patch("src.embeddings.TFIDF_AVAILABLE", False):
                    mgr = EmbeddingManager()
                    with pytest.raises(ImportError, match="TF-IDF"):
                        mgr._encode_tfidf(["test"], True)
        finally:
            EmbeddingManager._instance = original

    def test_stats_with_lru_cache(self):
        from src.embeddings import EmbeddingManager

        original = EmbeddingManager._instance
        EmbeddingManager._instance = None
        try:
            with patch("src.embeddings.SentenceTransformer"):
                mgr = EmbeddingManager()
                mock_cache = MagicMock()
                mock_cache.get_stats.return_value = {"hits": 10, "misses": 5}
                mgr._lru_cache = mock_cache
                stats = mgr.get_cache_stats()
                assert "lru_cache" in stats
        finally:
            EmbeddingManager._instance = original


class TestONNXEmbeddings_boost4b:
    def test_init_first_time_download(self, tmp_path):
        """The first start exports the model and saves it with its tokenizer for later starts."""
        from src.embeddings_onnx import ONNXEmbeddingManager

        transformers, optimum = MagicMock(), MagicMock()
        modules = {
            "onnxruntime": MagicMock(),
            "transformers": transformers,
            "optimum": MagicMock(),
            "optimum.onnxruntime": optimum,
        }
        mgr = ONNXEmbeddingManager(model_name="org/test-model", cache_dir=str(tmp_path))
        with patch.dict("sys.modules", modules):
            mgr._initialize()

        load = optimum.ORTModelForFeatureExtraction.from_pretrained
        load.assert_called_once_with(
            "org/test-model", revision=None, export=True, cache_dir=str(tmp_path)
        )
        target = str(tmp_path / "org_test-model")
        load.return_value.save_pretrained.assert_called_once_with(target)
        tokenizer = transformers.AutoTokenizer.from_pretrained.return_value
        tokenizer.save_pretrained.assert_called_once_with(target)
        assert mgr._session is load.return_value

    def test_init_import_error(self):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager.__new__(ONNXEmbeddingManager)
        mgr.model_name = "test-model"
        mgr.cache_dir = Path("/tmp/onnx_cache")
        mgr._initialized = False
        mgr._init_lock = threading.Lock()
        mgr._tokenizer = None
        mgr._session = None

        original_import = (
            __builtins__.__import__ if hasattr(__builtins__, "__import__") else __import__
        )

        def fake_import(name, *args, **kwargs):
            if name == "onnxruntime":
                raise ImportError("no onnxruntime")
            return original_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=fake_import),
            pytest.raises(ImportError, match="onnxruntime"),
        ):
            mgr._initialize()
        assert mgr._initialized is False

    def test_double_checked_locking(self):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager.__new__(ONNXEmbeddingManager)
        mgr._initialized = True
        mgr._init_lock = threading.Lock()
        mgr._initialize()  # Returns at once, because nothing has to be loaded

    def test_get_embedding_dim_fallback(self):
        from src.embeddings_onnx import ONNXEmbeddingManager

        mgr = ONNXEmbeddingManager.__new__(ONNXEmbeddingManager)
        mgr._initialized = True
        mgr._init_lock = threading.Lock()
        mgr._tokenizer = MagicMock(
            spec=[]
        )  # Without model_max_length the dimension is read from an embedding.
        del mgr._tokenizer.model_max_length
        mgr._session = MagicMock()

        with patch.object(mgr, "encode", return_value=np.random.rand(1, 384)):
            dim = mgr.get_embedding_dim()
            assert dim == 384


def test_same_text_respects_tier_normalization_and_cache_order(monkeypatch):
    from src.embeddings import EmbeddingManager, EmbeddingTier

    monkeypatch.setattr(EmbeddingManager, "_instance", None)
    manager = EmbeddingManager(tier=EmbeddingTier.STANDARD)

    def encode(texts, normalize):
        return np.array([[len(t), 1 if normalize else 3] for t in texts])

    monkeypatch.setattr(manager, "_encode_standard", encode)
    monkeypatch.setattr(
        manager, "_encode_onnx", lambda texts, normalize: encode(texts, normalize) * 10
    )
    np.testing.assert_array_equal(manager.encode("a"), [[1, 1]])
    np.testing.assert_array_equal(manager.encode("a", normalize=False), [[1, 3]])
    np.testing.assert_array_equal(manager.encode("a", tier=EmbeddingTier.ONNX), [[10, 10]])
    np.testing.assert_array_equal(
        manager.encode(["bb", "a", "ccc", "a"]), [[2, 1], [1, 1], [3, 1], [1, 1]]
    )
    assert manager.get_cache_stats()["lru_cache"]["hits"] == 2


def test_partial_cache_fallback_does_not_mix_backends_or_persist_fallback(monkeypatch):
    from src.embeddings import EmbeddingManager, EmbeddingTier

    monkeypatch.setattr(EmbeddingManager, "_instance", None)
    manager = EmbeddingManager(tier=EmbeddingTier.STANDARD)

    def encode(texts, normalize):
        return np.array([[len(t)] for t in texts])

    monkeypatch.setattr(manager, "_encode_standard", encode)
    manager.encode("a")
    with monkeypatch.context() as failed:
        failed.setattr(manager, "_encode_standard", MagicMock(side_effect=OSError("offline")))
        failed.setattr("src.embeddings.ONNX_AVAILABLE", True)
        failed.setattr(manager, "_encode_onnx", lambda texts, normalize: -encode(texts, normalize))
        np.testing.assert_array_equal(manager.encode(["a", "bb"]), [[-1], [-2]])
    np.testing.assert_array_equal(manager.encode(["a", "bb"]), [[1], [2]])


def test_tfidf_refit_does_not_reuse_vectors_from_an_old_vocabulary(monkeypatch):
    from src.embeddings import EmbeddingManager, EmbeddingTier
    from src.embeddings_tfidf import TFIDFEmbeddingManager

    monkeypatch.setattr(EmbeddingManager, "_instance", None)
    manager = EmbeddingManager(tier=EmbeddingTier.TFIDF)
    tfidf = TFIDFEmbeddingManager()
    manager._tfidf_manager = tfidf
    tfidf.fit(["apples", "berries"])
    first = manager.encode("apples")
    tfidf.fit(["lemons", "pears"])
    second = manager.encode("apples")
    assert first.any()
    assert not second.any()


def test_incomplete_embedding_batch_does_not_populate_cache(monkeypatch):
    from src.embeddings import EmbeddingManager, EmbeddingTier

    monkeypatch.setattr(EmbeddingManager, "_instance", None)
    manager = EmbeddingManager(tier=EmbeddingTier.STANDARD)
    monkeypatch.setattr(manager, "_encode_standard", lambda texts, normalize: np.ones((1, 2)))
    with pytest.raises(ValueError, match="Embedding count"):
        manager.encode(["a", "b"])
    assert manager.get_cache_stats()["lru_cache"]["entries"] == 0


def test_tfidf_encodes_a_single_text():
    from src.embeddings_tfidf import TFIDFEmbeddingManager

    vectors = TFIDFEmbeddingManager().encode(["ships enter the harbour"])

    assert vectors.shape[0] == 1 and vectors.any()


COMMIT = re.compile(r"[0-9a-f]{40}")


@pytest.mark.parametrize("load", ["get_text_embedder", "get_code_embedder", "get_image_embedder"])
def test_default_models_are_loaded_in_a_fixed_version(monkeypatch, load):
    from src.embeddings import EmbeddingManager, EmbeddingTier

    monkeypatch.setattr(EmbeddingManager, "_instance", None)
    with patch("src.embeddings.SentenceTransformer") as model_class:
        getattr(EmbeddingManager(tier=EmbeddingTier.STANDARD), load)()

    assert COMMIT.fullmatch(model_class.call_args.kwargs["revision"])


def test_the_default_onnx_model_is_exported_from_a_fixed_version(tmp_path):
    from src.embeddings_onnx import ONNXEmbeddingManager

    transformers, optimum = MagicMock(), MagicMock()
    modules = {
        "onnxruntime": MagicMock(),
        "transformers": transformers,
        "optimum": MagicMock(),
        "optimum.onnxruntime": optimum,
    }
    with patch.dict("sys.modules", modules):
        ONNXEmbeddingManager(cache_dir=str(tmp_path))._initialize()

    for loader in (transformers.AutoTokenizer, optimum.ORTModelForFeatureExtraction):
        assert COMMIT.fullmatch(loader.from_pretrained.call_args.kwargs["revision"])
