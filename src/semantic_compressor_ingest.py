"""Document ingestion and skeleton generation for SemanticCompressor."""

import asyncio
import re
from collections import Counter
from contextlib import AsyncExitStack
from typing import Literal

import numpy as np
import networkx as nx

from .constants import DEFAULT_CHUNK_SIZE
from .identity_scope import display_file_id
from .intra_doc_dedup import pick_diverse
from .node_identity import drop_document_chunks, extract_file_id_from_node
from .semantic_compressor_types import (
    CompressorState,
    DiffReingestionResult,
    SemanticNode,
    SkeletonResponse,
    compute_adaptive_ratio,
    _MAX_GRAPH_CHUNKS,
    _SIMILARITY_BLOCK_SIZE,
    _node_belongs_to_file,
    logger,
)

# Patterns of chunks that matter more than their connections to other chunks show
_IMPORTANCE_BOOSTS = (
    (re.compile(r"^# ", re.MULTILINE), 0.5),
    (re.compile(r"^## ", re.MULTILINE), 0.3),
    (re.compile(r"\b(CRITICAL|HIGH|P0|BLOCKER)\b", re.IGNORECASE), 0.4),
    (re.compile(r"\b(verdict|conclusion|summary|finding|result|status)s?\b", re.IGNORECASE), 0.3),
    (re.compile(r"^\d+\.", re.MULTILINE), 0.2),
)

_SECTION_HEADING_RE = re.compile(r"(?<![^\r\n])#{2,3} [^\r\n]*")


class SemanticCompressorIngestMixin(CompressorState):
    """Ingestion and skeleton methods of ``SemanticCompressor``."""

    async def ingest_file_async(
        self,
        text: str,
        file_id: str,
        metadata: dict | None = None,
        chunking_strategy: str = "stored",
        skeleton_ratio: float | str | None = "stored",
    ) -> SkeletonResponse:
        """Ingest a document from asynchronous code, such as the MCP server.

        ``_ingest_file_impl`` describes the arguments. See ``ingest_file`` for the rest.
        """
        skeleton, _ = await self._ingest_file_impl(
            text,
            file_id,
            metadata,
            chunking_strategy=chunking_strategy,
            skeleton_ratio=skeleton_ratio,
        )
        return skeleton

    def ingest_file(
        self,
        text: str,
        file_id: str,
        metadata: dict | None = None,
        *,
        max_chunk_size: int | None = None,
    ) -> SkeletonResponse:
        """Ingest a document from synchronous code and return its skeleton.

        Asynchronous callers use ``ingest_file_async`` instead. ``max_chunk_size`` sets a
        positive token target for grouping text or records. The default uses the standard
        chunk size. A lock lets one synchronous ingestion run at a time.

        Raises:
            RuntimeError: If an event loop is running in the calling thread.
        """
        loop = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            pass

        if loop is not None and loop.is_running():
            raise RuntimeError(
                "ingest_file() cannot run in a thread with an active event loop. "
                "Use await ingest_file_async() instead."
            )

        # asyncio.run() creates an event loop per call, so an asyncio lock would not protect this.
        with self._sync_lock:
            skeleton, _ = asyncio.run(
                self._ingest_file_impl(
                    text, file_id, metadata, use_async_lock=False, max_chunk_size=max_chunk_size
                )
            )
            return skeleton

    async def _ingest_file_impl(
        self,
        text: str,
        file_id: str,
        metadata: dict | None = None,
        use_async_lock: bool = True,
        chunking_strategy: str = "stored",
        skeleton_ratio: float | str | None = "stored",
        *,
        max_chunk_size: int | None = None,
        incremental: bool = False,
    ) -> tuple[SkeletonResponse, dict[str, int]]:
        """Split a document into chunks, embed them and build the graph and the skeleton.

        The nodes of the graph are the chunks. An edge connects two similar chunks, and PageRank
        gives each node its importance. The new version replaces the previous one only when
        every step has succeeded.

        Args:
            text: Raw document text
            file_id: Unique identifier for this document
            metadata: Optional metadata (author, date, etc.)
            use_async_lock: Hold the lock of the document during the ingestion. ``ingest_file``
                passes False because it already holds its own lock.
            chunking_strategy: See ``_chunk_text``. "stored" uses the strategy of the previous
                version, or "auto" for a new document.
            skeleton_ratio: See ``set_file_skeleton_ratio``. "stored" keeps the ratio that is set
                for the document.
            max_chunk_size: Token target for a chunk, or None for the standard size
            incremental: Update an existing document and keep the vectors of unchanged chunks

        Returns:
            The skeleton and, for incremental updates, the chunk change counts.
        """
        if not text or not text.strip():
            raise ValueError("Cannot ingest empty or whitespace-only text")
        if not file_id or not file_id.strip():
            raise ValueError("file_id cannot be empty or whitespace-only")
        if max_chunk_size is not None and max_chunk_size < 1:
            raise ValueError("max_chunk_size must be positive")

        # The stack holds the document lock only when the caller asks for it.
        async with AsyncExitStack() as stack:
            if use_async_lock:
                # No await during lookup. Owners and waiters keep the lock alive until the last exit.
                doc_lock = self._doc_locks.setdefault(file_id, asyncio.Lock())
                await stack.enter_async_context(doc_lock)

            if incremental:
                if file_id not in self.graphs:
                    raise ValueError(
                        f"Document '{display_file_id(file_id)}' not found. "
                        "Ingest the document before you update it."
                    )
                metadata = self.file_metadata.get(file_id)
            if chunking_strategy == "stored":
                previous = self.graphs.get(file_id, nx.Graph())
                chunking_strategy = previous.graph.get("chunking_strategy", "auto")
            if skeleton_ratio == "stored":
                skeleton_ratio = self._file_skeleton_ratio_overrides.get(file_id)
            logger.info(f"Ingesting file: {file_id}")

            # Remove the PageRank scores of the previous version.
            self._clear_cache_for_doc(file_id)

            total_tokens = self._count_tokens(text)
            logger.info(f"  Original tokens: {total_tokens}")

            # Chunking can run the embedding model, so it must not block the event loop.
            raw_chunks = await asyncio.to_thread(
                self._chunk_for_ingest,
                text,
                strategy=chunking_strategy,
                max_chunk_size=DEFAULT_CHUNK_SIZE if max_chunk_size is None else max_chunk_size,
            )
            logger.info(f"  Created {len(raw_chunks)} semantic chunks")

            logger.info("  Generating embeddings...")
            counts = {}
            vectors: dict[str, np.ndarray] = {}
            if incremental:
                diff = self._compute_diff_stats(file_id, text, raw_chunks)
                counts = diff["counts"]
                vectors = diff["preserved"]
            staged = self._create_nodes(file_id, raw_chunks)
            # Encode each exact text once, then restore every occurrence in document order.
            search_texts = [node.search_text for node in staged.values()]
            missing = list(dict.fromkeys(item for item in search_texts if item not in vectors))
            embeddings = await self._encode_async(missing) if missing else np.empty((0, 0))
            if len(embeddings) != len(missing):
                raise ValueError("Embedding count does not match the number of requested chunks")
            if len(missing) != len(raw_chunks):
                vectors.update(zip(missing, embeddings, strict=True))
                embeddings = np.asarray([vectors[item] for item in search_texts])

            # A NaN or infinite value would corrupt the similarities and the importance scores.
            if len(embeddings) and not np.isfinite(np.asarray(embeddings)).all():
                raise ValueError(
                    "The embedding model returned a non-finite embedding (NaN or Inf). The document was not ingested."
                )

            # Near-duplicate passages stay in the document, because invoices, clauses and log lines
            # can differ only in the value that matters. _select_skeleton_nodes_ordered handles
            # repetition when it picks the anchors.

            # _build_similarity_edges compares the chunks in blocks, so that the full similarity
            # matrix is never in memory. Only the first _MAX_GRAPH_CHUNKS chunks get edges.
            logger.info("  Building semantic graph...")
            n_chunks = len(raw_chunks)
            if n_chunks > _MAX_GRAPH_CHUNKS:
                logger.warning(
                    f"  Document '{file_id}' has {n_chunks} chunks. Only the first "
                    f"{_MAX_GRAPH_CHUNKS} get similarity edges, to limit memory use. "
                    f"The MAX_GRAPH_CHUNKS environment variable changes the limit."
                )
            edge_chunk_count = min(n_chunks, _MAX_GRAPH_CHUNKS)

            graph = nx.Graph(
                source_bytes=len(text.encode("utf-8")),
                embedding_model=self.embedding_model,
                chunking_strategy=chunking_strategy,
            )

            for node, embedding in zip(staged.values(), embeddings, strict=True):
                node.embedding = embedding
                graph.add_node(node.node_id, **node.metadata)

            node_ids = list(staged)
            for src, dst, weight in self._build_similarity_edges(
                embeddings=embeddings,
                node_ids=node_ids,
                similarity_threshold=self.similarity_threshold,
                block_size=_SIMILARITY_BLOCK_SIZE,
                max_chunks=edge_chunk_count,
            ):
                graph.add_edge(src, dst, weight=weight)

            logger.info("  Calculating importance scores (PageRank)...")
            if len(graph.nodes) > 0:
                pagerank = self._get_cached_pagerank(graph, file_id)

                for node_id, score in pagerank.items():
                    if node_id in staged:
                        staged[node_id].importance = score

                self._boost_importance(staged)

            # Build the complete replacement before publishing anything to readers.
            skeleton_response = self._generate_skeleton(
                file_id,
                staged_chunks=staged,
                skeleton_ratio=self.skeleton_ratio if skeleton_ratio is None else skeleton_ratio,
            )
            drop_document_chunks(self.chunks, file_id)
            self.chunks.update(staged)
            self.graphs[file_id] = graph
            self.set_file_skeleton_ratio(file_id, skeleton_ratio)
            self.outdated_vectors.discard(file_id)
            self.file_metadata[file_id] = metadata or {}
            self._baseline_skeleton_cache[file_id] = skeleton_response.skeleton_text
            self._baseline_skeleton_stats[file_id] = {
                "skeleton_tokens": skeleton_response.skeleton_tokens,
                "ratio": skeleton_response.compression_ratio,
            }

            logger.info(
                f"  Compression: {total_tokens} -> {skeleton_response.skeleton_tokens} tokens"
            )
            logger.info(f"  Ratio: {skeleton_response.compression_ratio:.1f}x")

            return skeleton_response, counts

    def _create_nodes(self, file_id: str, chunks: list[str]) -> dict[str, SemanticNode]:
        """Return the nodes of a document in their order, without vectors."""
        nodes = {}
        section = ""
        for i, chunk in enumerate(chunks):
            metadata = {
                "position": i,
                "tokens": self._count_tokens(chunk),
                "entities": self._extract_key_entities(chunk),
                **self._extract_heading_metadata(chunk),
            }
            if section and metadata.get("heading_level", 6) > 3:
                metadata["section_heading"] = section
            if headings := _SECTION_HEADING_RE.findall(chunk):
                section = headings[-1].rstrip()
            node_id = f"{file_id}_n{i}"
            nodes[node_id] = SemanticNode(node_id, chunk, embedding=None, metadata=metadata)
        return nodes

    def _boost_importance(self, nodes: dict[str, SemanticNode]) -> None:
        """Increase the importance of headings, severity markers and conclusions.

        PageRank measures how well a chunk is connected, and these chunks are often poorly
        connected. Afterwards the scores of all nodes are in the range 0 to 1 again.
        """
        scores = {}
        for node_id, node in nodes.items():
            boost = 0.0
            for pattern, value in _IMPORTANCE_BOOSTS:
                if pattern.search(node.text):
                    boost += value
            scores[node_id] = node.importance + boost
        if all(scores[node_id] == node.importance for node_id, node in nodes.items()):
            return
        for node_id, score in self._normalize_scores(scores).items():
            nodes[node_id].importance = score

    def diff_reingest(self, file_id: str, new_text: str) -> "DiffReingestionResult":
        """Replace a document with a new version and keep the vectors of unchanged chunks.

        Args:
            file_id: Identifier of an ingested document
            new_text: Text of the new version

        Returns:
            The number of unchanged, updated, added and removed chunks
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "diff_reingest() cannot run in a thread with an active event loop. "
                "Use await diff_reingest_async() instead."
            )
        with self._sync_lock:
            skeleton, counts = asyncio.run(
                self._ingest_file_impl(new_text, file_id, use_async_lock=False, incremental=True)
            )
        return DiffReingestionResult(file_id=file_id, skeleton=skeleton, **counts)

    async def diff_reingest_async(self, file_id: str, new_text: str) -> "DiffReingestionResult":
        """Do the same as ``diff_reingest`` from asynchronous code, under the document lock."""
        skeleton, counts = await self._ingest_file_impl(new_text, file_id, incremental=True)
        return DiffReingestionResult(file_id=file_id, skeleton=skeleton, **counts)

    def _chunk_for_ingest(
        self, text: str, *, strategy: str = "auto", max_chunk_size: int = DEFAULT_CHUNK_SIZE
    ) -> list[str]:
        """Split a document in the same way for the first ingestion and for updates."""
        from .constants import STRUCTURED_CHUNKING_ENABLED
        from .structured_content import detect_structured_content

        kind = detect_structured_content(text) if STRUCTURED_CHUNKING_ENABLED else None
        return self._prepare_raw_chunks(
            text, kind, strategy=strategy, max_chunk_size=max_chunk_size
        )

    def _compute_diff_stats(
        self, file_id: str, new_text: str, new_chunk_texts: list[str] | None = None
    ) -> dict:
        """Return the chunk change counts and the vectors that can be reused."""
        if new_chunk_texts is None:
            new_chunk_texts = self._chunk_for_ingest(new_text)
        old_chunks = {
            nid: node for nid, node in self.chunks.items() if _node_belongs_to_file(nid, file_id)
        }
        old_counts = Counter(node.text for node in old_chunks.values())
        new_counts = Counter(new_chunk_texts)
        unchanged = sum((old_counts & new_counts).values())
        added = len(new_chunk_texts) - unchanged
        removed = len(old_chunks) - unchanged
        updated = min(added, removed)
        # Vectors of another embedding model cannot be combined with new ones.
        reusable = {} if file_id in self.outdated_vectors else old_chunks
        return {
            "preserved": {
                node.search_text: node.embedding
                for node in reusable.values()
                if node.text in new_counts and node.embedding is not None
            },
            "counts": {
                "chunks_unchanged": unchanged,
                "chunks_updated": updated,
                "chunks_added": added - updated,
                "chunks_removed": removed - updated,
            },
        }

    def set_lambda_redundancy(self, lambda_redundancy: float) -> None:
        """Set the weight of the redundancy penalty for selections with a query (COMI).

        A higher value leaves out more nodes that resemble a selected node. ``0.0`` turns the
        penalty off. Compression presets set this value.

        Args:
            lambda_redundancy: Redundancy weight in ``[0.0, 1.0]``.

        Raises:
            ValueError: If ``lambda_redundancy`` is outside ``[0.0, 1.0]``.
        """
        if not 0.0 <= lambda_redundancy <= 1.0:
            raise ValueError(f"lambda_redundancy must be in [0.0, 1.0], got {lambda_redundancy}")
        self.lambda_redundancy = float(lambda_redundancy)

    def _normalize_scores(self, values: dict[str, float]) -> dict[str, float]:
        """Scale the scores to the range 0 to 1. Equal scores all become 1."""
        if not values:
            return {}
        min_value = min(values.values())
        max_value = max(values.values())
        if max_value <= min_value:
            return {key: 1.0 for key in values}
        span = max_value - min_value
        return {key: (value - min_value) / span for key, value in values.items()}

    def _select_skeleton_nodes(
        self,
        file_nodes: list[tuple[str, SemanticNode]],
        num_skeleton: int,
        query: str | None = None,
        redundancy_penalty: float = 0.2,
        priority_scores: dict[str, float] | None = None,
        importance_override: dict[str, float] | None = None,
    ) -> set[str]:
        """Return the nodes that become anchors in the skeleton.

        Without a query, the most important nodes are selected, and near-duplicates only when
        no other nodes are left. With a query, the score combines
        importance with relevance to the query, and a penalty lowers the score of nodes that
        resemble a selected node.

        Args:
            importance_override: Scores that replace ``node.importance`` in this call. Queries
                share the nodes, so scores for one query must not be written to them.
        """
        return set(
            self._select_skeleton_nodes_ordered(
                file_nodes,
                num_skeleton,
                query=query,
                redundancy_penalty=redundancy_penalty,
                priority_scores=priority_scores,
                importance_override=importance_override,
            )
        )

    def _select_skeleton_nodes_ordered(
        self,
        file_nodes: list[tuple[str, SemanticNode]],
        num_skeleton: int,
        query: str | None = None,
        redundancy_penalty: float = 0.2,
        priority_scores: dict[str, float] | None = None,
        importance_override: dict[str, float] | None = None,
    ) -> list[str]:
        """Return the selected node ids in the order in which they were picked.

        With a query, each step picks the node with the best score (maximal marginal relevance).
        When two nodes have the same score, the one that comes first in ``file_nodes`` wins.
        ``_select_skeleton_nodes`` describes the arguments.
        """
        if num_skeleton <= 0 or not file_nodes:
            return []

        override = importance_override or {}

        def _imp(node_id: str, node: "SemanticNode") -> float:
            return override.get(node_id, node.importance)

        if not query or not query.strip():
            ranked = sorted(file_nodes, key=lambda item: _imp(item[0], item[1]), reverse=True)
            return pick_diverse(
                [(node_id, node.embedding) for node_id, node in ranked], num_skeleton
            )

        node_ids = [node_id for node_id, _ in file_nodes]

        self.refresh_vectors(extract_file_id_from_node(node_ids[0]))
        query_embedding = self.model.encode([query])[0]
        # A query vector with NaN or infinite values gives no usable ranking. Use importance alone.
        if not np.isfinite(query_embedding).all():
            ranked = sorted(file_nodes, key=lambda item: _imp(item[0], item[1]), reverse=True)
            return [node_id for node_id, _ in ranked[:num_skeleton]]

        # With unit vectors, the cosine similarity is a dot product.
        embeddings = np.ascontiguousarray(
            np.stack(
                [
                    (
                        np.asarray(node.embedding, dtype=np.float64)
                        if node.embedding is not None
                        else np.zeros_like(query_embedding, dtype=np.float64)
                    )
                    for _, node in file_nodes
                ]
            )
        )
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Rows of zeros stay zero, so that their similarity is 0.
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        e_norm = embeddings / safe_norms  # (N, dim), unit rows

        q = np.asarray(query_embedding, dtype=np.float64)
        q_norm_val = np.linalg.norm(q)
        q_unit = q / q_norm_val if q_norm_val != 0.0 else q

        relevance_vec = e_norm @ q_unit  # (N,) cosine(query, node_i)

        importance_scores = {node_id: _imp(node_id, node) for node_id, node in file_nodes}
        relevance_scores = {node_ids[i]: float(relevance_vec[i]) for i in range(len(node_ids))}

        importance_norm = self._normalize_scores(importance_scores)
        relevance_norm = self._normalize_scores(relevance_scores)
        priority_norm = (
            self._normalize_scores(priority_scores)
            if priority_scores
            else {node_id: 0.0 for node_id, _ in file_nodes}
        )

        # Relevance to the query counts most. Importance and the section ratios refine the order.
        hybrid_vec = np.array(
            [
                0.25 * importance_norm.get(nid, 0.0)
                + 0.55 * relevance_norm.get(nid, 0.0)
                + 0.20 * priority_norm.get(nid, 0.0)
                for nid in node_ids
            ],
            dtype=np.float64,
        )

        n = len(node_ids)
        target = min(num_skeleton, n)
        selected_order: list[str] = []
        chosen_mask: np.ndarray = np.zeros(n, dtype=bool)
        # Highest similarity of each node to the nodes that are already selected.
        max_sim: np.ndarray = np.full(n, -np.inf, dtype=np.float64)

        while len(selected_order) < target:
            if not selected_order:
                scores = hybrid_vec.copy()
            else:
                scores = hybrid_vec - redundancy_penalty * max_sim

            # A selected node cannot be picked again.
            scores = np.where(chosen_mask, -np.inf, scores)
            best_idx = int(np.argmax(scores))

            if not np.isfinite(scores[best_idx]):
                break

            selected_order.append(node_ids[best_idx])
            chosen_mask[best_idx] = True

            sims_to_new = e_norm @ e_norm[best_idx]
            max_sim = np.maximum(max_sim, sims_to_new)

        return selected_order

    def set_file_skeleton_ratio(self, file_id: str, ratio: float | str | None) -> None:
        """Set or clear the skeleton ratio of one document, which is saved with the document.

        The other documents keep their own ratio or the default of the compressor.

        Args:
            file_id: Document identifier.
            ratio: A number above 0.0 and up to 1.0, ``"auto"``, or None to use the default of the
                compressor again.
        """
        if ratio is None:
            self._file_skeleton_ratio_overrides.pop(file_id, None)
        else:
            self._file_skeleton_ratio_overrides[file_id] = ratio
        if file_id in self.graphs:
            # The attributes of the graph are saved with the document.
            self.graphs[file_id].graph["skeleton_ratio"] = ratio
        self._baseline_skeleton_cache.pop(file_id, None)
        self._baseline_skeleton_stats.pop(file_id, None)

    def _resolve_skeleton_ratio(self, file_id: str) -> float | str:
        """Return the ratio of this document, or the default of the compressor."""
        return self._file_skeleton_ratio_overrides.get(file_id, self.skeleton_ratio)

    def _skeleton_budget(
        self,
        file_id: str,
        file_nodes: list[tuple[str, SemanticNode]],
        requested_ratio: float | str | None = None,
    ) -> tuple[float, int]:
        """Return the ratio of this call or of the document, and the number of anchors."""
        ratio = (
            self._resolve_skeleton_ratio(file_id) if requested_ratio is None else requested_ratio
        )
        if ratio == "auto":
            ratio = compute_adaptive_ratio(sum(len(node.text.split()) for _, node in file_nodes))
        ratio = float(ratio)
        return ratio, max(1, int(len(file_nodes) * ratio))

    def _relevant_half(
        self,
        file_id: str,
        query: str,
        file_nodes: list[tuple[str, SemanticNode]],
        anchor_node_ids: set[str] | None,
    ) -> list[tuple[str, SemanticNode]]:
        """Keep the half of the nodes that is most relevant to the query, and requested anchors.

        The anchors are then selected among these nodes (coarse-to-fine selection, COMI,
        arXiv 2602.01719). If the relevance cannot be calculated, all nodes are returned.
        """
        try:
            self.refresh_vectors(file_id)
            query_emb = self.model.encode([query])[0]
            scored = []
            for nid, node in file_nodes:
                similarity = 0.0
                if node.embedding is not None:
                    similarity = float(
                        np.dot(query_emb, node.embedding)
                        / (np.linalg.norm(query_emb) * np.linalg.norm(node.embedding) + 1e-9)
                    )
                scored.append((nid, node, similarity))
            scored.sort(key=lambda x: x[2], reverse=True)

            keep = max(2, len(scored) // 2)
            requested = anchor_node_ids or set()
            kept = [(nid, node) for nid, node, _ in scored[:keep]]
            kept.extend((nid, node) for nid, node, _ in scored[keep:] if nid in requested)
            kept.sort(key=lambda x: x[1].importance, reverse=True)
            logger.info(f"  Relevance filter kept {len(kept)} of {len(scored)} nodes")
            return kept
        except Exception as exc:
            logger.warning(f"Relevance filter failed for '{file_id}': {exc}")
            return file_nodes

    def _mig_importance(
        self, file_id: str, query: str, file_nodes: list[tuple[str, SemanticNode]]
    ) -> dict[str, float] | None:
        """Return the MIG score of each node, or ``None`` if the scores cannot be calculated.

        The scores apply to this query only. Writing them to ``node.importance`` would change the
        results of later queries on the document.
        """
        try:
            from .token_refiner import MIGConfig, MIGScorer

            scorer = MIGScorer(config=MIGConfig())
            scores: dict[str, float] = {}
            for nid, node in file_nodes:
                tokens = node.text.split()
                if tokens:
                    scored = scorer.score_tokens_mig(tokens, query)
                    scores[nid] = float(sum(score for _, score in scored) / len(scored))
                else:
                    scores[nid] = node.importance
            return scores
        except Exception as exc:
            logger.warning(f"MIG re-ranking failed for '{file_id}': {exc}")
            return None

    def _query_priorities(
        self,
        file_id: str,
        query: str,
        file_nodes: list[tuple[str, SemanticNode]],
        ratio: float,
        num_skeleton: int,
    ) -> tuple[dict[str, float] | None, int]:
        """Return a higher ratio for nodes that match the query better, and the anchor count.

        The ratios can add anchors but never remove any. When only a few sections match the
        query, most ratios are low, and the count would fall below the requested skeleton ratio.
        """
        try:
            from .query_adaptive import compute_section_ratios

            query_emb = self.model.encode([query])[0]
            sections = [{"embedding": node.embedding} for _, node in file_nodes]
            ratios = compute_section_ratios(sections, query_emb, base_ratio=ratio)
            priorities = {node_id: r for (node_id, _), r in zip(file_nodes, ratios, strict=True)}
            return priorities, max(num_skeleton, sum(1 for r in ratios if r >= ratio))
        except Exception as exc:
            logger.warning(f"Query-dependent ratios failed for '{file_id}': {exc}")
            return None, num_skeleton

    def _render_skeleton(
        self,
        file_id: str,
        file_nodes: list[tuple[str, SemanticNode]],
        anchors: set[str],
        ratio: float,
        query: str | None,
    ) -> SkeletonResponse:
        """Write the skeleton text with the selected nodes as anchors and the others as hidden."""
        # Count the anchors that the skeleton shows. The relevance filter can remove nodes after
        # the number of anchors was calculated.
        shown = len(anchors & {node_id for node_id, _ in file_nodes})
        lines = [
            f"=== SEMANTIC SKELETON: {file_id} ===",
            "Skeleton-Version: 2",
            f"Total nodes: {len(file_nodes)} | Skeleton nodes: {shown}",
            f"Compression: {ratio:.0%} of content shown",
            # Stated once here, because repeating it for every hidden node would cost many tokens.
            "Hidden regions expand via modulate_region(node_id).\n",
        ]
        node_map = {}
        total_tokens = 0

        # Show the nodes in document order, so that a section does not appear before the text that
        # it builds on. The node id makes the order unique.
        for node_id, node in sorted(
            file_nodes, key=lambda item: (item[1].metadata.get("position") or 0, item[0])
        ):
            total_tokens += node.metadata["tokens"]

            if node_id in anchors:
                summary = self._generate_summary(node.text, max_length=150)
                entities = ", ".join(node.metadata["entities"][:3])

                line = f"[{node_id}] [rag:{node_id}] [ANCHOR] (importance: {node.importance:.3f})\n"
                line += f"  Summary: {summary}\n"
                if entities:
                    line += f"  Key entities: {entities}\n"
                node_map[node_id] = f"ANCHOR: {summary[:50]}..."
            else:
                summary = (self._generate_summary(node.text, max_length=50) or "").strip()
                line = (
                    f"[{node_id}] [HIDDEN] - {summary}\n" if summary else f"[{node_id}] [HIDDEN]\n"
                )
                node_map[node_id] = f"Hidden: {summary[:30]}..."

            lines.append(line)

        # The query comes last, so that the text before it can be reused from a prompt cache.
        if query and query.strip():
            lines.append("Selection mode: QUERY_GUIDED")
            lines.append(f"Query: {query}")

        skeleton_text = "\n".join(lines)
        skeleton_tokens = self._count_tokens(skeleton_text)
        return SkeletonResponse(
            file_id=file_id,
            total_nodes=len(file_nodes),
            total_tokens=total_tokens,
            skeleton_tokens=skeleton_tokens,
            compression_ratio=total_tokens / max(skeleton_tokens, 1),
            skeleton_text=skeleton_text,
            node_map=node_map,
        )

    def _generate_skeleton(
        self,
        file_id: str,
        query: str | None = None,
        anchor_node_ids: set[str] | None = None,
        exclude_node_ids: set[str] | None = None,
        selection_strategy: Literal["mig", "pagerank", "auto"] = "auto",
        *,
        staged_chunks: dict[str, SemanticNode] | None = None,
        skeleton_ratio: float | str | None = None,
    ) -> SkeletonResponse:
        """Build the skeleton of a document.

        The selected nodes become anchors with a summary and key entities. The other nodes are
        hidden and appear with their identifier and a short summary.

        Args:
            file_id: Document identifier previously ingested.
            query: Optional query that guides the selection.
            anchor_node_ids: Nodes that always become anchors.
            exclude_node_ids: Nodes that are left out of the skeleton.
            selection_strategy: How the nodes are ranked. The value has no effect without a query.
                - ``"auto"`` (default): remove the less relevant half of the nodes, then select
                  by importance and relevance.
                - ``"mig"``: like ``"auto"``, with the scores of ``MIGScorer`` (marginal
                  information gain) in place of the PageRank importance.
                - ``"pagerank"``: like ``"auto"``, without removing nodes first.
            staged_chunks: Nodes of a document that is being ingested and is not stored yet.
            skeleton_ratio: Share of the nodes shown as anchors in this call only.
        """
        if staged_chunks is None:
            graph = self.graphs.get(file_id)
            if not graph:
                raise ValueError(f"Document '{display_file_id(file_id)}' not found")
            chunks = self.chunks
            node_ids = graph.nodes()
        else:
            chunks = staged_chunks
            node_ids = staged_chunks.keys()

        excluded = exclude_node_ids or set()
        file_nodes = [
            (nid, chunks[nid])
            for nid in node_ids
            if _node_belongs_to_file(nid, file_id) and nid not in excluded
        ]

        if not file_nodes:
            skeleton_text = "\n".join(
                [
                    f"=== SEMANTIC SKELETON: {file_id} ===",
                    "Total nodes: 0 | Skeleton nodes: 0",
                    "Compression: 0% of content shown",
                ]
            )
            return SkeletonResponse(
                file_id=file_id,
                total_nodes=0,
                total_tokens=0,
                skeleton_tokens=0,
                compression_ratio=0.0,
                skeleton_text=skeleton_text,
                node_map={},
            )

        file_nodes.sort(key=lambda x: x[1].importance, reverse=True)

        effective_ratio, num_skeleton = self._skeleton_budget(file_id, file_nodes, skeleton_ratio)

        if query and len(file_nodes) > 3 and selection_strategy != "pagerank":
            file_nodes = self._relevant_half(file_id, query, file_nodes, anchor_node_ids)

        has_query_text = bool(query and query.strip())
        mig_importance: dict[str, float] | None = None
        if selection_strategy == "mig" and query and has_query_text:
            mig_importance = self._mig_importance(file_id, query, file_nodes)
            if mig_importance is not None:
                scores = mig_importance
                file_nodes.sort(key=lambda x: scores[x[0]], reverse=True)

        priorities = None
        if query and len(file_nodes) > 1:
            priorities, num_skeleton = self._query_priorities(
                file_id, query, file_nodes, effective_ratio, num_skeleton
            )

        anchors = set(anchor_node_ids or ())
        if len(anchors) < num_skeleton:
            anchors.update(
                self._select_skeleton_nodes(
                    file_nodes,
                    num_skeleton,
                    query=query,
                    redundancy_penalty=self.lambda_redundancy if has_query_text else 0.2,
                    priority_scores=priorities,
                    importance_override=mig_importance,
                )
            )

        return self._render_skeleton(file_id, file_nodes, anchors, effective_ratio, query)
