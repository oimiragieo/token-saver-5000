"""Types, constants and helpers shared by the parts of the semantic compressor."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import threading
from weakref import WeakValueDictionary
import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol
from collections.abc import Callable
from enum import Enum

import numpy as np
import networkx as nx

from .bm25_utils import (
    query_has_lexical_shape as _gate_query_has_lexical_shape,
)
from .env_settings import env_int
from .node_identity import extract_file_id_from_node

if TYPE_CHECKING:
    from .embeddings import EmbeddingManager

logger = logging.getLogger(__name__)

# Number of rows per block when the similarity graph is built. Memory use grows with the block
# size times the number of chunks, not with the square of the number of chunks.
_SIMILARITY_BLOCK_SIZE: int = env_int("SIMILARITY_BLOCK_SIZE", 256)

# Maximum number of chunks that get similarity edges. Later chunks of a very large document are
# still stored as nodes, but without edges, which limits the time and memory for the graph.
_MAX_GRAPH_CHUNKS: int = env_int("MAX_GRAPH_CHUNKS", 2500)


def _node_belongs_to_file(node_id: str, file_id: str) -> bool:
    """Return whether a node belongs to a document.

    The function compares the complete document identifier, because the identifier of one
    document can be a prefix of another one, as with "foo" and "foobar".
    """
    return extract_file_id_from_node(node_id) == file_id


def _query_needs_keywords(query: str) -> bool:
    """Return whether the ranking "auto" combines embeddings with BM25 for this query.

    It does so only when the query contains a token with a digit, an identifier or a quoted
    phrase. For other queries, BM25 matches on common words can push the right passage down,
    so the ranking uses the embeddings alone.
    """
    return _gate_query_has_lexical_shape(query)


def _strip_admonition_markers(text: str) -> str:
    """Remove the markers of MkDocs and Python-Markdown admonitions.

    For ``!!! note "Title"``, ``??? tip`` and ``???+ warning``, the function removes the marker,
    the type and the quoted title. The sentence splitter would otherwise return ``!!!`` as a
    sentence.
    """
    return re.sub(
        r'(?m)^[ \t]*[!?]{3}\+?[ \t]+[\w-]+(?:[ \t]+"[^"]*")?[ \t]*',
        "",
        text,
    )


# Sentence boundaries. An ASCII mark counts only when a space follows, so that "Fly.io" stays
# whole. The full-width marks of Chinese and Japanese need no space.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


class FidelityLevel(Enum):
    """Levels of detail at which a node can be returned."""

    ABSTRACT = 1  # Summary of one sentence
    OUTLINE = 2  # Summary, position and two key terms
    STRUCTURE = 3  # Summary, entities, token count and importance
    DETAILED = 4  # Summary, entities and the first sentences
    RAW = 5  # Original text


@dataclass
class SemanticNode:
    """A chunk of a document in the semantic graph."""

    node_id: str
    text: str
    embedding: np.ndarray | None
    importance: float = 0.0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    @property
    def search_text(self) -> str:
        """The text that is compared with queries: the heading of the section and the node.

        A later part of a long section does not contain the heading, so it is stored separately.
        """
        heading = self.metadata.get("section_heading")
        return f"{heading}\n\n{self.text}" if heading else self.text


class _TextEncoder(Protocol):
    def encode(self, texts: list[str], **kwargs) -> np.ndarray: ...


class CompressorState:
    """Shared document storage for the ingestion and retrieval mixins."""

    model: _TextEncoder
    model_name: str
    embedding_model: str
    _embedding_manager: "EmbeddingManager"
    similarity_threshold: float
    skeleton_ratio: float | str
    _file_skeleton_ratio_overrides: dict[str, float | str]

    def __init__(self) -> None:
        # Each synchronous call has its own event loop, so an asyncio lock cannot protect it.
        # Asynchronous callers share one loop and use the lock of their document.
        self._sync_lock = threading.Lock()
        self._doc_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self.graphs: dict[str, nx.Graph] = {}
        self.chunks: dict[str, SemanticNode] = {}
        self.file_metadata: dict[str, dict] = {}
        self._baseline_skeleton_cache: dict[str, str] = {}
        # Token count and ratio of each baseline skeleton, so that get_stats() does not have to
        # generate the skeleton again.
        self._baseline_skeleton_stats: dict[str, dict[str, float]] = {}
        # Documents whose stored vectors came from another embedding model.
        self.outdated_vectors: set[str] = set()
        # Documents with replaced vectors that the caller has yet to save.
        self._refreshed_documents: set[str] = set()
        self._refresh_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 4))

    if TYPE_CHECKING:
        # Methods of SemanticCompressor and its mixins that the other parts call.
        def _build_similarity_edges(
            self,
            embeddings: np.ndarray,
            node_ids: list[str],
            similarity_threshold: float,
            block_size: int = ...,
            max_chunks: int = ...,
        ) -> list[tuple[str, str, float]]: ...
        def _clear_cache_for_doc(self, file_id: str) -> int: ...
        def _count_tokens(self, text: str) -> int: ...
        def _extract_heading_metadata(self, text: str) -> dict: ...
        def _extract_key_entities(self, text: str, max_entities: int = 5) -> list[str]: ...
        def _generate_skeleton(
            self, file_id: str, query: str | None = None, *args: Any, **kwargs: Any
        ) -> "SkeletonResponse": ...
        def _generate_summary(self, text: str, max_length: int = 100) -> str: ...
        def _get_cached_pagerank(self, graph: nx.Graph, doc_id: str) -> dict[str, float]: ...
        def _prepare_raw_chunks(
            self, text: str, structured_kind: Any, strategy: str = "auto", *, max_chunk_size: int
        ) -> list[str]: ...
        def _skeleton_budget(
            self,
            file_id: str,
            file_nodes: list[tuple[str, "SemanticNode"]],
            requested_ratio: float | str | None = None,
        ) -> tuple[float, int]: ...

    def model_for_file(self, file_id: str) -> _TextEncoder:
        """Return the encoder for the vectors of a document. All text documents share one encoder."""
        return self.model

    def note_vector_model(self, file_id: str) -> None:
        """Mark a restored document when another embedding model made its vectors.

        Vectors of two models cannot be compared, and equal dimensions hide the
        mismatch. Files written before the model was recorded count as outdated.
        """
        if self.graphs[file_id].graph.get("embedding_model") == self.embedding_model:
            self.outdated_vectors.discard(file_id)
        else:
            self.outdated_vectors.add(file_id)

    def refresh_vectors(
        self,
        file_id: str | None = None,
        file_filter: Callable[[str], bool] | None = None,
    ) -> None:
        """Embed outdated documents again before a query is compared with them."""
        if not self.outdated_vectors:
            return
        with self._refresh_lock:
            wanted = {
                candidate
                for candidate in list(self.outdated_vectors)
                if (file_id is None or candidate == file_id)
                and (file_filter is None or file_filter(candidate))
            }
            if not wanted:
                return
            nodes: dict[str, list[SemanticNode]] = {candidate: [] for candidate in wanted}
            for node_id, node in list(self.chunks.items()):
                owner = extract_file_id_from_node(node_id)
                if owner in wanted:
                    nodes[owner].append(node)
            logger.info(
                "Embedding %d stored document(s) again with %s", len(wanted), self.embedding_model
            )
            for candidate, document in nodes.items():
                graph = self.graphs.get(candidate)
                if document:
                    vectors = self.model.encode([node.search_text for node in document])
                    for node, vector in zip(document, vectors, strict=True):
                        node.embedding = np.asarray(vector)
                if graph is not None:
                    graph.graph["embedding_model"] = self.embedding_model
                    self._refreshed_documents.add(candidate)
                self.outdated_vectors.discard(candidate)

    def take_refreshed_documents(self) -> list[str]:
        """Return the documents whose new vectors still have to be saved."""
        with self._refresh_lock:
            refreshed = sorted(self._refreshed_documents & set(self.graphs))
            self._refreshed_documents.clear()
        return refreshed

    async def _encode_async(self, texts: list[str]) -> np.ndarray:
        """Encode texts in the thread pool of the compressor, so that the event loop is not blocked."""
        return await asyncio.get_running_loop().run_in_executor(
            self._executor,
            self._embedding_manager.encode_for_ingest,
            texts,
            self.model_name,
            self.model,
        )


@dataclass
class SkeletonResponse:
    """The skeleton of a document and its token counts."""

    file_id: str
    total_nodes: int
    total_tokens: int
    skeleton_tokens: int
    compression_ratio: float
    skeleton_text: str
    node_map: dict[str, str]  # node_id -> short description


@dataclass
class EvidenceResult:
    """The nodes that match a query, and whether they are relevant enough."""

    node_ids: list[str]
    scores: list[tuple[str, float]]
    sufficient: bool
    best_score: float
    threshold: float
    used_expanded_search: bool
    message: str
    # Method behind ``scores``: "cosine" for embeddings or "rrf" for the combination with BM25.
    score_type: str = "cosine"


@dataclass
class DiffReingestionResult:
    """Number of chunks that an update of a document kept, replaced, added and removed."""

    file_id: str
    chunks_unchanged: int
    chunks_updated: int
    chunks_added: int
    chunks_removed: int
    skeleton: SkeletonResponse  # Skeleton of the new version


def compute_adaptive_ratio(total_tokens: int) -> float:
    """Return the skeleton ratio for a document of the given size.

    The ratio is lower for larger documents.

    Args:
        total_tokens: Number of tokens in the document

    Returns:
        Fraction of the nodes that become anchors

    Raises:
        ValueError: If total_tokens is negative
    """
    if total_tokens < 0:
        raise ValueError(f"total_tokens must be non-negative, got {total_tokens}")
    if total_tokens < 8000:
        return 0.8
    elif total_tokens < 32000:
        return 0.5
    elif total_tokens < 100000:
        return 0.2
    else:
        return 0.1
