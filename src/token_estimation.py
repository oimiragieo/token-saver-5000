"""Number of tokens in a text, counted with tiktoken or estimated from the number of characters."""

from __future__ import annotations

import hashlib
import logging
import sys
import threading
from collections import OrderedDict
from typing import Any
from weakref import WeakKeyDictionary

logger = logging.getLogger(__name__)

_TOKEN_CACHE_MAX_CHARS = 65_536
_TOKEN_CACHE_MAX_SIZE = 256

_SHARED_ENCODER: Any = None
_SHARED_ENCODER_LOADED = False
_SHARED_ENCODER_TIKTOKEN_MOD: Any = None
_SHARED_ENCODER_LOCK = threading.Lock()
_ENCODER_CACHE_LOCK = threading.Lock()
_ENCODER_COUNT_CACHES: WeakKeyDictionary[Any, OrderedDict[tuple[bytes, int], int]] = (
    WeakKeyDictionary()
)


def _load_tiktoken_encoder():
    """Return the cl100k_base encoder of tiktoken, or None if it cannot be loaded."""
    try:
        import tiktoken

        if tiktoken is None:
            return None
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


_DEFAULT_LOAD_TIKTOKEN_ENCODER = _load_tiktoken_encoder


def _get_shared_tiktoken_encoder():
    """Return the encoder that all estimators share, and load it on the first call.

    The encoder is loaded again when a test replaces ``_load_tiktoken_encoder`` or the tiktoken
    module.
    """
    global _SHARED_ENCODER, _SHARED_ENCODER_LOADED, _SHARED_ENCODER_TIKTOKEN_MOD

    if _load_tiktoken_encoder is not _DEFAULT_LOAD_TIKTOKEN_ENCODER:
        return _load_tiktoken_encoder()

    if "tiktoken" in sys.modules and sys.modules["tiktoken"] is None:
        return None

    with _SHARED_ENCODER_LOCK:
        current_mod = sys.modules.get("tiktoken")
        if _SHARED_ENCODER_LOADED and current_mod is _SHARED_ENCODER_TIKTOKEN_MOD:
            return _SHARED_ENCODER
        enc = _load_tiktoken_encoder()
        _SHARED_ENCODER = enc
        _SHARED_ENCODER_LOADED = True
        _SHARED_ENCODER_TIKTOKEN_MOD = sys.modules.get("tiktoken")
        return enc


def encode_document_text(encoder: Any, text: str) -> list[int]:
    """Return the tokens of a text. Special tokens such as ``<|endoftext|>`` are encoded as text."""
    if hasattr(type(encoder), "encode_ordinary"):
        return encoder.encode_ordinary(text)
    return encoder.encode(text)


def _text_cache_key(text: str) -> tuple[bytes, int]:
    digest = hashlib.blake2b(text.encode("utf-8", errors="surrogatepass"), digest_size=32).digest()
    return (digest, len(text))


def _count_tokens_with_encoder(
    enc: Any,
    text: str,
    fallback_cache: OrderedDict[tuple[bytes, int], int] | None = None,
) -> int:
    """Return the number of tokens and store it in the cache of the encoder.

    ``fallback_cache`` is used for an encoder that does not support weak references. Texts above
    ``_TOKEN_CACHE_MAX_CHARS`` are not stored.
    """
    if len(text) > _TOKEN_CACHE_MAX_CHARS:
        return len(encode_document_text(enc, text))

    key = _text_cache_key(text)
    with _ENCODER_CACHE_LOCK:
        try:
            cache = _ENCODER_COUNT_CACHES.get(enc)
            if cache is None:
                cache = OrderedDict()
                _ENCODER_COUNT_CACHES[enc] = cache
        except TypeError:
            cache = fallback_cache
        if cache is not None:
            cached = cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                return cached

    count = len(encode_document_text(enc, text))
    with _ENCODER_CACHE_LOCK:
        try:
            cache = _ENCODER_COUNT_CACHES.get(enc)
            if cache is None:
                cache = OrderedDict()
                _ENCODER_COUNT_CACHES[enc] = cache
        except TypeError:
            cache = fallback_cache
        if cache is not None:
            if key in cache:
                cache.move_to_end(key)
            else:
                cache[key] = count
                while len(cache) > _TOKEN_CACHE_MAX_SIZE:
                    cache.popitem(last=False)
    return count


class TokenEstimator:
    """Count tokens with tiktoken, or estimate their number from the characters."""

    def __init__(self) -> None:
        self._encoder = _get_shared_tiktoken_encoder()
        self._nonweakref_cache: OrderedDict[tuple[bytes, int], int] = OrderedDict()
        self._nonweakref_encoder_ref: Any = self._encoder

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in the encoding cl100k_base.

        The encoding is an approximation for models that use another one. Without tiktoken, the
        result is that of ``estimate_fast``.
        """
        if not text:
            return 0
        enc = self._encoder
        if enc is not None:
            try:
                if enc is not self._nonweakref_encoder_ref:
                    with _ENCODER_CACHE_LOCK:
                        self._nonweakref_cache.clear()
                        self._nonweakref_encoder_ref = enc
                return _count_tokens_with_encoder(enc, text, fallback_cache=self._nonweakref_cache)
            except Exception as error:
                logger.warning("Cannot count the tokens, so they are estimated: %s", error)
        return len(text) // 4

    def estimate_fast(self, text: str) -> int:
        """Return an estimate of one token per four characters."""
        return len(text) // 4

    def estimate_json(self, text: str) -> int:
        """Return an estimate of one token per two characters, for JSON with many short values."""
        return len(text) // 2

    def count_bytes(self, text: str) -> int:
        """Return the number of bytes in the UTF-8 encoding."""
        return len(text.encode("utf-8"))

    def estimate_gemini(self, text: str) -> int:
        """Return an estimate for Gemini models.

        An ASCII character counts as 0.25 tokens and any other character as 1.3 tokens. Above
        100,000 characters, every character counts as 0.25 tokens.
        """
        if not text:
            return 0
        if len(text) > 100_000:
            return len(text) // 4
        if text.isascii():
            return len(text) // 4
        n_ascii = len(text.encode("ascii", "ignore"))
        n_non_ascii = len(text) - n_ascii
        est = n_ascii * 0.25 + n_non_ascii * 1.3
        # The product and a sum over the characters can differ by a rounding error below 1.5e-6.
        # Close to an integer, the difference could change the result, so use the sum there.
        if abs(est - round(est)) > 1e-5:
            return int(est)
        tokens = 0.0
        for ch in text:
            tokens += 0.25 if ord(ch) <= 127 else 1.3
        return int(tokens)

    def estimate_all(self, text: str) -> dict:
        """Return the results of all methods.

        The keys are ``accurate``, ``estimated``, ``json_estimated``, ``bytes`` and
        ``gemini_estimated``.
        """
        return {
            "accurate": self.count_tokens(text),
            "estimated": self.estimate_fast(text),
            "json_estimated": self.estimate_json(text),
            "bytes": self.count_bytes(text),
            "gemini_estimated": self.estimate_gemini(text),
        }
