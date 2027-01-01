"""Encoding without any neural backend raises one clear error.

If sentence-transformers is missing and the ONNX model is not cached, the STANDARD and ONNX
tiers must not fall back to each other repeatedly. ``encode`` raises a ``RuntimeError`` after a
few calls.
"""

import sys
import time

import pytest

import src.embeddings as emb
from src.embeddings import EmbeddingManager, EmbeddingTier


@pytest.fixture(autouse=True)
def _isolated_singleton():
    """Reset the shared EmbeddingManager before and after each test.

    Its tier is fixed when the first instance is created.
    """
    EmbeddingManager.reset_for_testing()
    yield
    EmbeddingManager.reset_for_testing()


def _force_no_sentence_transformers(monkeypatch):
    """Run as if sentence-transformers were not installed, like in the Docker image."""
    monkeypatch.setattr(emb, "SentenceTransformer", None)


def test_offline_no_onnx_raises_clean_runtime_error_without_recursion(monkeypatch):
    """Without sentence-transformers and ONNX Runtime, encode raises one RuntimeError."""
    _force_no_sentence_transformers(monkeypatch)
    # ONNX runtime not importable at all.
    monkeypatch.setattr(emb, "ONNX_AVAILABLE", False)

    manager = EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=False)

    # A low limit turns repeated fallbacks into a RecursionError.
    original_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(200)
    start = time.perf_counter()
    try:
        with pytest.raises(RuntimeError) as exc_info:
            manager.encode(["hello world"], tier=EmbeddingTier.STANDARD)
    finally:
        sys.setrecursionlimit(original_limit)
    elapsed = time.perf_counter() - start

    # Repeated fallbacks would take many seconds.
    assert elapsed < 1.0, f"encode took {elapsed:.2f}s — recursion/timeout not bounded"

    # RecursionError is a subclass of RuntimeError and would mean repeated fallbacks.
    assert not isinstance(exc_info.value, RecursionError), (
        "got RecursionError — the offline path is still recursing instead of "
        "raising one clean RuntimeError"
    )

    # The message must not contain a chain of nested original errors.
    message = str(exc_info.value)
    assert len(message) < 4000, (
        f"error message is {len(message)} chars — looks like the O(n^2) "
        "nested-recursion error string, not a single clean raise"
    )
    assert message.count("Original error:") <= 1, (
        "error message chains multiple 'Original error:' fragments — "
        "the recursion is still happening"
    )


def test_offline_onnx_model_unloadable_does_not_recurse(monkeypatch):
    """If ONNX Runtime is installed but the model cannot be loaded, encode raises as well."""
    _force_no_sentence_transformers(monkeypatch)
    # ONNX runtime "available" so the adapter delegates to encode(ONNX)...
    monkeypatch.setattr(emb, "ONNX_AVAILABLE", True)

    # The ONNX model cannot be loaded, so _encode_onnx raises an error.
    def _boom(*_args, **_kwargs):
        raise RuntimeError("ONNX model unreachable (simulated offline / corrupt cache)")

    monkeypatch.setattr(EmbeddingManager, "_encode_onnx", _boom)

    manager = EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=False)

    original_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(200)
    start = time.perf_counter()
    try:
        with pytest.raises(RuntimeError) as exc_info:
            manager.encode(["hello world"], tier=EmbeddingTier.STANDARD)
    finally:
        sys.setrecursionlimit(original_limit)
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0, f"encode took {elapsed:.2f}s — recursion/timeout not bounded"

    message = str(exc_info.value)
    assert (
        len(message) < 4000
    ), f"error message is {len(message)} chars — recursion error string, not a clean raise"
    assert (
        message.count("Original error:") <= 1
    ), "error message chains multiple 'Original error:' fragments — recursion still happening"


def test_offline_no_onnx_request_onnx_tier_also_bounded(monkeypatch):
    """A manager created with the ONNX tier raises the same error."""
    _force_no_sentence_transformers(monkeypatch)
    monkeypatch.setattr(emb, "ONNX_AVAILABLE", False)

    manager = EmbeddingManager(tier=EmbeddingTier.ONNX, enable_cache=False)

    original_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(200)
    start = time.perf_counter()
    try:
        with pytest.raises(RuntimeError):
            manager.encode(["hello world"], tier=EmbeddingTier.ONNX)
    finally:
        sys.setrecursionlimit(original_limit)
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0, f"encode took {elapsed:.2f}s — recursion/timeout not bounded"


def test_adapter_raises_immediately_when_onnx_unavailable(monkeypatch):
    """The adapter raises without calling encode again."""
    _force_no_sentence_transformers(monkeypatch)
    monkeypatch.setattr(emb, "ONNX_AVAILABLE", False)

    manager = EmbeddingManager(tier=EmbeddingTier.STANDARD, enable_cache=False)
    adapter = emb._EmbeddingManagerAdapter(manager)

    with pytest.raises(RuntimeError) as exc_info:
        adapter.encode(["hello world"])

    # It raises itself and does not call manager.encode.
    assert "no usable embedding backend" in str(exc_info.value).lower()


def test_adapter_exposes_get_sentence_embedding_dimension(monkeypatch):
    """The adapter reports the embedding dimension like a SentenceTransformer.

    ``MultiModalCompressor`` and ``SCAREnhancedCompressor`` call this method on their text
    encoder. The adapter encodes a short text once and caches the result.
    """
    import numpy as np

    manager = EmbeddingManager(tier=EmbeddingTier.ONNX, enable_cache=False)
    adapter = emb._EmbeddingManagerAdapter(manager)

    calls = {"n": 0}

    def _fake_encode(texts, **_kwargs):
        calls["n"] += 1
        return np.zeros((len(texts), 384), dtype=np.float32)

    monkeypatch.setattr(adapter, "encode", _fake_encode)

    assert adapter.get_sentence_embedding_dimension() == 384
    # The second call uses the cached value.
    assert adapter.get_sentence_embedding_dimension() == 384
    assert calls["n"] == 1, "dimension probe should run once and cache"
