"""In-memory cache for embeddings that can be saved to disk.

The least recently used entry is removed when the cache is full. Entries can also expire. All
operations can be used from several threads.
"""

import atexit
import hashlib
import logging
import time
from collections import OrderedDict
from contextlib import suppress
from pathlib import Path
from threading import Lock
from typing import Any
import weakref

import msgpack
import numpy as np

logger = logging.getLogger(__name__)
_OPEN = open


def _persist_cache_at_exit(cache_ref: "weakref.ReferenceType[LRUEmbeddingCache]") -> None:
    """Save the cache when the interpreter exits. Logging may no longer work then."""
    cache = cache_ref()
    if cache is None:
        return
    cache._save_to_disk(silent=True)


class LRUEmbeddingCache:
    """Cache that removes the least recently used embedding when it is full."""

    def __init__(
        self,
        max_entries: int = 10000,
        persist_path: str | None = None,
        ttl_seconds: int | None = None,
    ):
        """Create the cache and load the entries of ``persist_path``.

        Args:
            max_entries: Maximum number of entries
            persist_path: File to save the cache in (default: not saved)
            ttl_seconds: Lifetime of an entry in seconds (default: unlimited)
        """
        self.max_entries = max_entries
        self.persist_path = Path(persist_path) if persist_path else None
        self.ttl_seconds = ttl_seconds

        # key -> (embedding, metadata, timestamp)
        self._cache: OrderedDict[str, tuple[np.ndarray, dict[str, Any], float]] = OrderedDict()

        self._lock = Lock()

        self._hits = 0
        self._misses = 0
        self._evictions = 0

        if self.persist_path and self.persist_path.exists():
            self._load_from_disk()

        self._atexit_registered = False
        if self.persist_path:
            atexit.register(_persist_cache_at_exit, weakref.ref(self))
            self._atexit_registered = True

    def _make_key(self, text: str) -> str:
        """Return the SHA-256 hash of the text."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(
        self,
        text: str,
        default: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Return the cached embedding of a text, or ``default``.

        Args:
            text: Text to look up
            default: Value to return if the text is not cached or its entry has expired
        """
        key = self._make_key(text)

        with self._lock:
            if key in self._cache:
                embedding, metadata, timestamp = self._cache[key]

                if self.ttl_seconds is not None:
                    age_seconds = time.time() - timestamp
                    if age_seconds > self.ttl_seconds:
                        del self._cache[key]
                        self._misses += 1
                        return default

                self._cache.move_to_end(key)

                self._hits += 1
                return embedding
            else:
                self._misses += 1
                return default

    def put(
        self,
        text: str,
        embedding: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ):
        """Store an embedding.

        Args:
            text: Text that the embedding belongs to
            embedding: Embedding vector
            metadata: Metadata to store with the embedding
        """
        key = self._make_key(text)
        metadata = metadata or {}

        with self._lock:
            if key in self._cache:
                del self._cache[key]

            self._cache[key] = (embedding, metadata, time.time())

            if len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)
                self._evictions += 1

    def get_batch(
        self,
        texts: list[str],
    ) -> tuple[list[np.ndarray | None], list[int]]:
        """Look up several texts.

        Args:
            texts: Texts to look up

        Returns:
            (embeddings, miss_indices). The embedding of a missing text is None, and miss_indices
            contains its index.
        """
        embeddings = []
        miss_indices = []

        for i, text in enumerate(texts):
            embedding = self.get(text)
            embeddings.append(embedding)

            if embedding is None:
                miss_indices.append(i)

        return embeddings, miss_indices

    def put_batch(
        self,
        texts: list[str],
        embeddings: list[np.ndarray],
        metadata: list[dict[str, Any]] | None = None,
    ):
        """Store several embeddings.

        Args:
            texts: Texts that the embeddings belong to
            embeddings: Embedding vectors
            metadata: Metadata for each embedding
        """
        metadata = metadata or [{} for _ in texts]

        for text, embedding, meta in zip(texts, embeddings, metadata, strict=True):
            self.put(text, embedding, meta)

    def clear(self):
        """Remove all entries."""
        with self._lock:
            self._cache.clear()
            logger.info("Embedding cache cleared")

    def get_stats(self) -> dict:
        """Return the size, memory use, hits, misses and evictions of the cache."""
        with self._lock:
            total_requests = self._hits + self._misses
            hit_rate = self._hits / total_requests if total_requests > 0 else 0.0

            total_bytes = sum(
                embedding.nbytes + len(str(metadata))
                for embedding, metadata, _ in self._cache.values()
            )

            return {
                "entries": len(self._cache),
                "max_entries": self.max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": hit_rate,
                "memory_mb": total_bytes / 1024 / 1024,
                "utilization": len(self._cache) / self.max_entries if self.max_entries else 0.0,
            }

    def _save_to_disk(self, silent: bool = False):
        """Write all entries to the file."""
        if not self.persist_path:
            return

        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)

            entries = []
            with self._lock:
                for key, (embedding, metadata, timestamp) in self._cache.items():
                    entries.append(
                        {
                            "key": key,
                            "embedding": embedding.tolist(),
                            "dtype": str(embedding.dtype),
                            "metadata": metadata,
                            "timestamp": timestamp,
                        }
                    )

            with _OPEN(self.persist_path, "wb") as f:
                msgpack.pack(entries, f, use_bin_type=True)

            if not silent:
                logger.info(f"Saved {len(entries)} cache entries to {self.persist_path}")

        except Exception as e:
            if not silent:
                logger.error(f"Cannot save the embedding cache: {e}")

    def _load_from_disk(self):
        """Read the entries from the file."""
        if not self.persist_path or not self.persist_path.exists():
            return

        try:
            with _OPEN(self.persist_path, "rb") as f:
                entries = msgpack.unpack(f, raw=False)

            with self._lock:
                # The newest entries are the last ones.
                for entry in entries[-self.max_entries :]:
                    key = entry["key"]
                    embedding = np.array(entry["embedding"], dtype=entry.get("dtype", "float32"))
                    metadata = entry["metadata"]
                    timestamp = entry["timestamp"]

                    self._cache[key] = (embedding, metadata, timestamp)

            logger.info(f"Loaded {len(self._cache)} cache entries from {self.persist_path}")

        except Exception as e:
            logger.error(f"Cannot load the embedding cache: {e}")

    def persist(self):
        """Save the cache to its file."""
        self._save_to_disk()

    def __del__(self):
        """Save the cache when the object is deleted, if it has a file."""
        if self.persist_path:
            # A destructor must not raise, also while the interpreter shuts down.
            with suppress(Exception):
                self._save_to_disk(silent=True)


_cache_instance: LRUEmbeddingCache | None = None


def get_embedding_cache(
    max_entries: int = 10000,
    persist_path: str | None = None,
    ttl_seconds: int | None = None,
) -> LRUEmbeddingCache:
    """Return the shared cache. The arguments apply only to the first call, which creates it.

    Args:
        max_entries: Maximum number of entries
        persist_path: File to save the cache in (default: not saved)
        ttl_seconds: Lifetime of an entry in seconds (default: unlimited)
    """
    global _cache_instance

    if _cache_instance is None:
        _cache_instance = LRUEmbeddingCache(
            max_entries=max_entries,
            persist_path=persist_path,
            ttl_seconds=ttl_seconds,
        )

    return _cache_instance
