"""
Shared access to the embedding models.

EmbeddingManager is a singleton that loads each model once and caches embeddings. It has three
tiers: SentenceTransformer models (STANDARD), quantized ONNX models (ONNX) and scikit-learn TF-IDF
vectors (TFIDF).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import numpy as np

if TYPE_CHECKING:
    # For type checkers only. _sentence_transformer_cls() imports the package when it is needed.
    from sentence_transformers import SentenceTransformer


from .constants import (
    DEFAULT_TEXT_MODEL,
    DEFAULT_CODE_MODEL,
    DEFAULT_IMAGE_MODEL,
)

# Each tier needs optional packages.
try:
    from .embeddings_onnx import ONNXEmbeddingManager

    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    from .embeddings_tfidf import TFIDFEmbeddingManager

    TFIDF_AVAILABLE = importlib.util.find_spec("sklearn") is not None
except (ImportError, ValueError):
    TFIDF_AVAILABLE = False

try:
    from .embedding_cache import LRUEmbeddingCache

    CACHE_AVAILABLE = True
except ImportError:
    CACHE_AVAILABLE = False

# Show the progress of model downloads.
try:
    from huggingface_hub.utils.tqdm import enable_progress_bars

    enable_progress_bars()
except ImportError:
    pass

logger = logging.getLogger("embeddings")


def _sentence_transformer_cls() -> Any:
    """Return the SentenceTransformer class, or None if the package is not installed.

    The package loads torch, which takes several seconds. It is therefore imported on first use
    and not when this module is imported.

    The result is stored in the module attribute ``SentenceTransformer``. Setting that attribute
    to None simulates an installation without the package.
    """
    g = globals()
    if "SentenceTransformer" not in g:
        try:
            from sentence_transformers import SentenceTransformer as _ST

            g["SentenceTransformer"] = _ST
        except ImportError:
            g["SentenceTransformer"] = None
    return g["SentenceTransformer"]


def __getattr__(name: str) -> Any:
    """Load ``SentenceTransformer`` when a caller reads the attribute for the first time."""
    if name == "SentenceTransformer":
        return _sentence_transformer_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _EmbeddingManagerAdapter:
    """Gives EmbeddingManager the ``encode`` interface of a SentenceTransformer.

    It replaces the model when sentence-transformers is not installed, and always uses the ONNX
    tier.
    """

    def __init__(self, manager: "EmbeddingManager"):
        self._manager = manager
        self._cached_dim: Optional[int] = None

    def get_sentence_embedding_dimension(self) -> int:
        """Return the width of the vectors. It is measured once by encoding a short text."""
        if self._cached_dim is None:
            import numpy as np

            vec = np.asarray(self.encode(["x"], normalize_embeddings=False))
            self._cached_dim = int(vec.shape[-1])
        return self._cached_dim

    def encode(self, texts, **kwargs):
        normalize = kwargs.get("normalize_embeddings", kwargs.get("normalize", True))
        # The STANDARD tier would call this adapter again. The error below prevents an endless
        # change between the two tiers when ONNX is not installed either.
        if not ONNX_AVAILABLE:
            raise RuntimeError(
                "No usable embedding backend: neither sentence-transformers nor ONNX Runtime is "
                "installed. Install sentence-transformers or gotcontext-server[onnx], or select "
                "the TF-IDF tier with EMBEDDING_TIER=tfidf."
            )
        return self._manager.encode(texts, tier=EmbeddingTier.ONNX, normalize=normalize)


class EmbeddingTier(Enum):
    """
    Embedding backends, ordered by quality and memory use.

    When a tier fails, STANDARD or ONNX takes its place. TF-IDF vectors depend on the encoded
    texts, so TFIDF is used only when it is selected.
    """

    STANDARD = "standard"  # SentenceTransformer
    ONNX = "onnx"  # Quantized model in ONNX Runtime
    TFIDF = "tfidf"  # scikit-learn TF-IDF


def _tier_from_env(default: EmbeddingTier = EmbeddingTier.STANDARD) -> EmbeddingTier:
    """Read ``EMBEDDING_TIER`` (standard|onnx). Anything else selects ``default``.

    ``tfidf`` is refused: its vectors depend on the texts seen so far, so they cannot be
    compared between documents. Python code can still request the tier explicitly.
    """
    raw = os.environ.get("EMBEDDING_TIER", "").strip().lower()
    if raw in ("", EmbeddingTier.STANDARD.value, EmbeddingTier.ONNX.value):
        return EmbeddingTier(raw) if raw else default
    logger.warning(
        "Invalid EMBEDDING_TIER=%r (expected standard or onnx); using %s", raw, default.value
    )
    return default


class EmbeddingManager:
    """
    Singleton that loads and caches the embedding models.

    All components share one instance, so each model is in memory only once. Loading is
    thread-safe.

    Example usage:
        >>> manager = EmbeddingManager(tier=EmbeddingTier.ONNX)
        >>> embeddings = manager.encode(["hello world"])  # Uses ONNX tier
        >>> embeddings2 = manager.encode(["hello world"])  # Cache hit
    """

    _instance: Optional["EmbeddingManager"] = None
    _lock: threading.Lock = threading.Lock()
    _model_cache: Dict[str, SentenceTransformer]
    _cache_lock: threading.Lock
    _tier: EmbeddingTier
    _enable_cache: bool
    _onnx_manager: Optional[ONNXEmbeddingManager]
    _tfidf_manager: Optional[TFIDFEmbeddingManager]
    _lru_cache: Optional[LRUEmbeddingCache]

    def __new__(cls, tier: EmbeddingTier | None = None, enable_cache: bool = True):
        """
        Return the shared instance and create it on the first call.

        Args:
            tier: Embedding tier to use. When omitted, reads ``EMBEDDING_TIER``
                (standard|onnx) then defaults to STANDARD.
            enable_cache: Enable LRU caching (default: True)

        Returns:
            The single EmbeddingManager instance

        Note:
            The first call fixes the tier for the whole process. A later call with a different
            tier logs an error and returns the existing instance. Set ``EMBEDDING_TIER`` before
            the server starts to select the tier.
        """
        if tier is None:
            tier = _tier_from_env(EmbeddingTier.STANDARD)
        if cls._instance is None:
            with cls._lock:
                # Another thread may have created the instance while this one waited.
                if cls._instance is None:
                    logger.info(
                        f"Initializing EmbeddingManager (tier={tier.value}, cache={enable_cache})"
                    )
                    instance = super().__new__(cls)
                    instance._model_cache = {}
                    instance._cache_lock = threading.Lock()
                    instance._tier = tier
                    instance._enable_cache = enable_cache

                    # These managers are created on first use.
                    instance._onnx_manager = None
                    instance._tfidf_manager = None
                    instance._lru_cache = None

                    if enable_cache and CACHE_AVAILABLE:
                        instance._lru_cache = LRUEmbeddingCache(max_entries=10000)
                        logger.info("LRU embedding cache enabled (10k entries)")
                    elif enable_cache and not CACHE_AVAILABLE:
                        logger.warning("LRU cache requested but embedding_cache module unavailable")

                    cls._instance = instance
                    return cls._instance

        # Vectors of different tiers cannot be compared, so a conflict must be visible.
        existing = cls._instance
        locked_tier = getattr(existing, "_tier", None)
        if locked_tier is not None and locked_tier != tier:
            logger.critical(
                "EmbeddingManager already uses tier=%s, so the requested tier=%s is ignored. "
                "Set EMBEDDING_TIER before the server starts to select the tier.",
                locked_tier.value,
                tier.value,
            )
        return existing

    @classmethod
    def reset_for_testing(cls) -> None:
        """Remove the shared instance so that the next call creates a new one.

        For tests only. Components that hold the previous instance keep its models in memory.
        """
        with cls._lock:
            cls._instance = None

    def encode(
        self,
        texts: Union[str, List[str]],
        tier: Optional[EmbeddingTier] = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode one or more texts.

        Args:
            texts: Single text or list of texts to encode
            tier: Override tier for this call (default: use manager's tier)
            normalize: L2 normalize embeddings (default: True)

        Returns:
            NumPy array of embeddings (shape: [num_texts, embedding_dim])

        Example:
            >>> manager = EmbeddingManager(tier=EmbeddingTier.ONNX)
            >>> embeddings = manager.encode(["hello world", "foo bar"])
            >>> embeddings.shape  # (2, 384)

        A fallback encodes the entire batch on one backend. TF-IDF must be
        requested explicitly because its vectors depend on a fitted vocabulary.
        """
        return self._encode_batch(
            [texts] if isinstance(texts, str) else texts, tier or self._tier, normalize
        )

    def encode_for_ingest(self, texts: List[str], model_name: str, model) -> np.ndarray:
        """Use the compressor's exact model, preserving its output and error semantics."""
        return self._encode_batch(texts, EmbeddingTier.STANDARD, False, model_name, model)

    def _encode_batch(
        self,
        texts: List[str],
        tier: EmbeddingTier,
        normalize: bool,
        model_name: str = "",
        model=None,
    ) -> np.ndarray:
        # A TF-IDF refit can change the meaning of every column.
        cache = None if tier == EmbeddingTier.TFIDF else self._lru_cache
        if model is not None:
            # Custom encoders and the ONNX adapter manage their own caching.
            if self._model_cache.get(model_name) is not model:
                return model.encode(texts, show_progress_bar=False)
            namespace = f"ingest:{len(model_name)}:{model_name}"
        else:
            namespace = f"{tier.value}:{int(normalize)}"
        if cache is not None:
            keys = [f"{namespace}:{text}" for text in texts]
            cached, misses = cache.get_batch(keys)
            if not misses:
                return np.asarray(cached)
            missing_texts = [texts[i] for i in misses]
        else:
            missing_texts = texts

        try:
            if model is not None:
                missing_embeddings = model.encode(missing_texts, show_progress_bar=False)
            elif tier == EmbeddingTier.STANDARD:
                missing_embeddings = self._encode_standard(missing_texts, normalize)
            elif tier == EmbeddingTier.ONNX:
                missing_embeddings = self._encode_onnx(missing_texts, normalize)
            elif tier == EmbeddingTier.TFIDF:
                missing_embeddings = self._encode_tfidf(missing_texts, normalize)
            else:
                raise ValueError(f"Unknown embedding tier: {tier}")

        except Exception as e:
            if model is not None:
                raise
            # Mixing backends within a batch can make even same-size vectors incomparable.
            logger.warning(f"Tier {tier.value} failed: {e}. Attempting fallback...")
            return self._encode_with_fallback(texts, tier, normalize)

        if cache is None:
            return np.asarray(missing_embeddings)

        if len(missing_embeddings) != len(misses):
            raise ValueError("Embedding count does not match the number of uncached inputs")
        if np.isfinite(missing_embeddings).all():
            # Each entry must be evictable without retaining its whole inference batch.
            cache.put_batch([keys[i] for i in misses], [row.copy() for row in missing_embeddings])
        for i, vector in zip(misses, missing_embeddings):
            cached[i] = vector
        return np.asarray(cached)

    def _encode_standard(self, texts: List[str], normalize: bool) -> np.ndarray:
        """Encode with the SentenceTransformer model."""
        model = self._get_or_create_model(DEFAULT_TEXT_MODEL, "text")
        return model.encode(texts, normalize_embeddings=normalize)

    def _encode_onnx(self, texts: List[str], normalize: bool) -> np.ndarray:
        """Encode with the ONNX model."""
        if not ONNX_AVAILABLE:
            raise ImportError("ONNX tier unavailable. Install gotcontext-server[onnx]")

        if not self._onnx_manager:
            self._onnx_manager = ONNXEmbeddingManager()

        return self._onnx_manager.encode(texts, normalize=normalize)

    def _encode_tfidf(self, texts: List[str], normalize: bool) -> np.ndarray:
        """Encode with TF-IDF."""
        if not TFIDF_AVAILABLE:
            raise ImportError("TF-IDF tier unavailable (missing sklearn)")

        if not self._tfidf_manager:
            try:
                self._tfidf_manager = TFIDFEmbeddingManager()
            except (ImportError, OSError) as exc:
                self._tfidf_manager = None
                raise ImportError(
                    f"TF-IDF tier unavailable (failed to load sklearn): {exc}"
                ) from exc

        return self._tfidf_manager.encode(texts, normalize=normalize)

    def _encode_with_fallback(
        self, texts: List[str], tier: EmbeddingTier, normalize: bool
    ) -> np.ndarray:
        """
        Encode with another tier after the requested one failed.

        STANDARD and ONNX are tried first. TF-IDF is used only when it was requested, because its
        vectors cannot be compared with those of a neural model.

        Raises:
            RuntimeError: If no suitable tier can encode the texts
        """
        last_exc: Optional[Exception] = None

        # Without sentence-transformers, _encode_standard would return to the ONNX tier through
        # _EmbeddingManagerAdapter and never end.
        if tier != EmbeddingTier.STANDARD and _sentence_transformer_cls() is not None:
            try:
                logger.info("Falling back to STANDARD tier...")
                return self._encode_standard(texts, normalize)
            except Exception as e:
                last_exc = e
                logger.warning(f"STANDARD tier fallback failed: {e}")

        if tier != EmbeddingTier.ONNX and ONNX_AVAILABLE:
            try:
                logger.info("Falling back to ONNX tier...")
                return self._encode_onnx(texts, normalize)
            except Exception as e:
                last_exc = e
                logger.warning(f"ONNX tier fallback failed: {e}")

        if tier == EmbeddingTier.TFIDF and TFIDF_AVAILABLE:
            try:
                logger.info("Using TF-IDF tier (explicitly requested)...")
                return self._encode_tfidf(texts, normalize)
            except (ImportError, OSError) as e:
                last_exc = e
                logger.warning(f"TF-IDF tier fallback failed: {e}")

        if last_exc is not None:
            logger.error(
                "Embedding tier %s and its replacement failed. TF-IDF is not used instead, because "
                "its vectors cannot be compared with neural embeddings. Original error: %s",
                tier.value,
                last_exc,
                exc_info=last_exc,
            )
            raise RuntimeError(
                f"Embedding tier {tier.value} failed and TF-IDF fallback is not "
                f"a valid substitute for neural embeddings. Original error: {last_exc}"
            ) from last_exc

        raise RuntimeError("All embedding tiers failed. Cannot encode texts.")

    def get_text_embedder(self, model_name: str = DEFAULT_TEXT_MODEL):
        """
        Return the text embedding model and load it if necessary.

        With the ONNX tier, or without sentence-transformers, returns an adapter that
        encodes with ONNX Runtime and the default model.

        Args:
            model_name: Name of the SentenceTransformer model

        Returns:
            SentenceTransformer model, or _EmbeddingManagerAdapter if sentence-transformers is
            not installed
        """
        if self._tier == EmbeddingTier.ONNX and ONNX_AVAILABLE:
            return _EmbeddingManagerAdapter(self)
        try:
            return self._get_or_create_model(model_name, "text")
        except (ImportError, TypeError):
            logger.info("sentence-transformers is not installed, using the ONNX tier")
            return _EmbeddingManagerAdapter(self)

    def get_code_embedder(self, model_name: str = DEFAULT_CODE_MODEL) -> SentenceTransformer:
        """
        Return the code embedding model and load it if necessary.

        Args:
            model_name: Name of the SentenceTransformer model

        Returns:
            The model, or the default text model if the code model cannot be loaded
        """
        try:
            return self._get_or_create_model(model_name, "code")
        except Exception as e:
            logger.warning(
                f"Failed to load code model {model_name}: {e}\n"
                f"Falling back to text model: {DEFAULT_TEXT_MODEL}"
            )
            return self.get_text_embedder(DEFAULT_TEXT_MODEL)

    def get_image_embedder(self, model_name: str = DEFAULT_IMAGE_MODEL) -> SentenceTransformer:
        """
        Return the CLIP model, which embeds texts and images, and load it if necessary.

        Args:
            model_name: Name of the CLIP model

        Returns:
            The loaded model
        """
        return self._get_or_create_model(model_name, "image")

    def _get_or_create_model(self, model_name: str, model_type: str) -> SentenceTransformer:
        """
        Return a cached model or load it.

        Args:
            model_name: Name of the SentenceTransformer model
            model_type: Type hint for logging ("text", "code", "image")

        Returns:
            Cached or newly loaded SentenceTransformer model
        """
        if model_name in self._model_cache:
            logger.debug(f"Using cached {model_type} embedder: {model_name}")
            return self._model_cache[model_name]

        with self._cache_lock:
            # Another thread may have loaded the model while this one waited.
            if model_name in self._model_cache:
                logger.debug(f"Using cached {model_type} embedder: {model_name}")
                return self._model_cache[model_name]

            _st_cls = _sentence_transformer_cls()
            if _st_cls is None:
                raise ImportError(
                    "sentence-transformers is not installed, so the model "
                    f"'{model_name}' cannot be loaded. "
                    "Set EMBEDDING_TIER to onnx or tfidf."
                )
            logger.info(
                f"Loading {model_type} embedding model: {model_name} "
                f"(downloaded if it is not in the local cache)"
            )
            model = _st_cls(model_name)

            self._model_cache[model_name] = model
            logger.info(
                f"Cached {model_type} embedder: {model_name} "
                f"(total cached: {len(self._model_cache)})"
            )

            return model

    def clear_cache(self) -> None:
        """
        Release all loaded models and cached embeddings.

        The next request loads its model again. Threads that still use a model keep it until they
        finish.
        """
        with self._cache_lock:
            num_models = len(self._model_cache)
            self._model_cache.clear()
            if self._lru_cache is not None:
                # In-flight encodes can finish writing to the old cache after a reload.
                self._lru_cache = LRUEmbeddingCache(max_entries=self._lru_cache.max_entries)
            logger.info(f"Cleared embedding cache ({num_models} models released)")

    def set_tier(self, tier: EmbeddingTier):
        """
        Switch embedding tier.

        Args:
            tier: New tier to use

        Example:
            >>> manager = EmbeddingManager()
            >>> manager.set_tier(EmbeddingTier.ONNX)  # Switch to ONNX tier
        """
        logger.info(f"Switching embedding tier: {self._tier.value} → {tier.value}")
        self._tier = tier

    def get_tier(self) -> EmbeddingTier:
        """Get current embedding tier."""
        return self._tier

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Return statistics about the loaded models and the caches.

        Returns:
            Dictionary with cache statistics:
            - tier: Current embedding tier
            - num_models: Number of cached models (STANDARD tier only)
            - model_names: List of cached model names (STANDARD tier only)
            - estimated_memory_mb: Rough estimate of memory usage
            - lru_cache: LRU cache statistics (if enabled)
            - onnx_manager: ONNX manager stats (if initialized)
            - tfidf_manager: TF-IDF manager stats (if initialized)
        """
        stats: Dict[str, Any] = {
            "tier": self._tier.value,
            "cache_enabled": self._enable_cache,
        }

        with self._cache_lock:
            model_names = list(self._model_cache.keys())
            num_models = len(model_names)

            # Rough estimate per model, because the library does not report its memory use.
            estimated_memory_mb = 0
            for name in model_names:
                if "clip" in name.lower():
                    estimated_memory_mb += 150
                else:
                    estimated_memory_mb += 80

            stats.update(
                {
                    "num_models": num_models,
                    "model_names": model_names,
                    "estimated_memory_mb": estimated_memory_mb,
                }
            )

        if self._lru_cache:
            stats["lru_cache"] = self._lru_cache.get_stats()

        if self._onnx_manager:
            stats["onnx_manager"] = self._onnx_manager.get_memory_usage()

        if self._tfidf_manager:
            stats["tfidf_manager"] = self._tfidf_manager.get_memory_usage()

        return stats

    def __repr__(self) -> str:
        stats = self.get_cache_stats()
        return (
            f"EmbeddingManager(tier={stats['tier']}, "
            f"cached_models={stats['num_models']}, "
            f"estimated_memory={stats['estimated_memory_mb']}MB, "
            f"cache_enabled={stats['cache_enabled']})"
        )


def get_embedding_manager() -> EmbeddingManager:
    """
    Get the singleton EmbeddingManager instance.

    Returns:
        The singleton EmbeddingManager instance
    """
    return EmbeddingManager()


def embedding_dimension(model: Any) -> int:
    """Read the encoder width from current or legacy SentenceTransformer APIs."""
    get_dimension = getattr(model, "get_embedding_dimension", None)
    if get_dimension is None:
        get_dimension = model.get_sentence_embedding_dimension
    return get_dimension()
