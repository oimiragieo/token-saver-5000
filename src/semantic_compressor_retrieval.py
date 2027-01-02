"""Search, evidence retrieval and statistics for SemanticCompressor."""

import math
import re
from typing import Any, Literal
from collections.abc import Callable, Sequence

import numpy as np

from .bm25_utils import bm25_scores as _bm25_score_texts
from . import constants
from .constants import _RRF_K, get_evidence_similarity_threshold
from .identity_scope import display_file_id
from .node_identity import extract_file_id_from_node
from .reranker_gate import RerankConfig, rerank_candidates
from .similarity import cosine_similarity
from .semantic_compressor_types import (
    CompressorState,
    EvidenceResult,
    FidelityLevel,
    SemanticNode,
    _SIMILARITY_BLOCK_SIZE,
    _query_needs_keywords,
    _node_belongs_to_file,
    logger,
)

_MAX_DENSE_RETRIEVAL_BLOCK_SIZE = 256


def _search_ranking() -> str:
    from .constants import SEARCH_RANKING

    return SEARCH_RANKING


class SemanticCompressorRetrievalMixin(CompressorState):
    """Search, retrieval and statistics methods of ``SemanticCompressor``."""

    def read_skeleton(
        self,
        file_id: str,
        query: str | None = None,
        selection_strategy: Literal["mig", "pagerank", "auto"] = "auto",
        skeleton_ratio: float | None = None,
    ) -> str:
        """Return the skeleton of a document.

        Args:
            file_id: Identifier of an ingested document.
            query: Optional query that guides the selection of the nodes.
            selection_strategy: ``"auto"``, ``"mig"`` or ``"pagerank"``, as described in
                ``_generate_skeleton``.
            skeleton_ratio: Share of nodes shown as anchors in this call only. Defaults to the
                ratio of the document.
        """
        skeleton = self._generate_skeleton(
            file_id,
            query=query,
            selection_strategy=selection_strategy,
            skeleton_ratio=skeleton_ratio,
        )
        return skeleton.skeleton_text

    def retrieve_evidence(
        self,
        query: str,
        file_id: str | None = None,
        top_k: int = 5,
        min_similarity: float | None = None,
        expansion_factor: int = 2,
        file_filter: Callable[[str], bool] | None = None,
    ) -> EvidenceResult:
        """Retrieve the nodes that match a query and report whether they are sufficient.

        If the best similarity is below the threshold, more candidates are retrieved.
        """
        if not query or not query.strip():
            raise ValueError("query must be non-empty")
        if top_k <= 0:
            raise ValueError("top_k must be > 0")

        # Sufficiency depends on the cosine similarity, whichever ranker is active. An RRF
        # score encodes only the rank, so its best value is high for irrelevant queries too.
        effective_threshold = (
            get_evidence_similarity_threshold(self.embedding_model)
            if min_similarity is None
            else min_similarity
        )

        initial_scores, initial_score_type = self.search_semantic_with_scores_typed(
            query, file_id=file_id, top_k=top_k, file_filter=file_filter
        )
        best_cosine = self._max_dense_cosine(query, file_id, file_filter)
        sufficient = best_cosine >= effective_threshold
        used_expanded_search = False
        final_scores = initial_scores
        final_score_type = initial_score_type

        if not sufficient:
            used_expanded_search = True
            expanded_k = max(top_k + 1, top_k * max(1, expansion_factor))
            final_scores, final_score_type = self.search_semantic_with_scores_typed(
                query,
                file_id=file_id,
                top_k=expanded_k,
                file_filter=file_filter,
            )
            # The documents can change between the two calls, so the best value is read again.
            best_cosine = self._max_dense_cosine(query, file_id, file_filter)
            sufficient = best_cosine >= effective_threshold

        node_ids = [node_id for node_id, _ in final_scores[:top_k]]
        if sufficient:
            message = "Evidence sufficient for query-guided compression."
        else:
            message = (
                "Evidence appears insufficient; consider broader retrieval or "
                "falling back to lower compression."
            )

        return EvidenceResult(
            node_ids=node_ids,
            scores=final_scores,
            # best_score is a cosine similarity. final_scores can contain RRF scores.
            sufficient=sufficient,
            best_score=best_cosine,
            threshold=effective_threshold,
            used_expanded_search=used_expanded_search,
            message=message,
            score_type=final_score_type,
        )

    def _score_dense_block(self, q_arr: np.ndarray, block: Sequence[SemanticNode]) -> list[float]:
        """Score at most 256 nodes of one dtype. Nodes with non-finite values score NaN."""
        block_raw = np.asarray([node.embedding for node in block])
        if block_raw.ndim != 2 or block_raw.shape[1] != q_arr.shape[1]:
            raise ValueError("Candidate embeddings must form a 2D array")
        if np.issubdtype(block_raw.dtype, np.floating):
            finite_mask = np.isfinite(block_raw).all(axis=1)
        else:
            finite_mask = np.isfinite(np.asarray(block_raw, dtype=np.float64)).all(axis=1)
        if np.all(finite_mask):
            return [float(sim) for sim in cosine_similarity(q_arr, block_raw)[0]]
        sims_out = [float("nan")] * len(block)
        if np.any(finite_mask):
            finite_sims = cosine_similarity(q_arr, block_raw[finite_mask])[0]
            for idx, sim in zip(np.flatnonzero(finite_mask), finite_sims, strict=True):
                sims_out[int(idx)] = float(sim)
        return sims_out

    def _batched_dense_cosine(
        self, query_embedding: Any, nodes: Sequence[SemanticNode]
    ) -> list[float]:
        """Return the cosine similarity of each node with the query.

        The nodes are compared in blocks of at most 256. The value is NaN for a vector with NaN or
        infinite values.
        """
        block_size = min(_MAX_DENSE_RETRIEVAL_BLOCK_SIZE, max(1, int(_SIMILARITY_BLOCK_SIZE)))
        q_raw = np.asarray(query_embedding)
        q_arr = q_raw.reshape(1, -1) if q_raw.ndim == 1 else q_raw
        q_check = (
            q_arr
            if np.issubdtype(q_arr.dtype, np.floating)
            else np.asarray(q_arr, dtype=np.float64)
        )
        if not np.isfinite(q_check).all():
            return [float("nan")] * len(nodes)
        scores: list[float] = []
        for start in range(0, len(nodes), block_size):
            block = nodes[start : start + block_size]
            try:
                if q_arr.dtype == np.float32:
                    f32_idx = [
                        i
                        for i, n in enumerate(block)
                        if getattr(n.embedding, "dtype", None) == np.float32
                    ]
                    if 0 < len(f32_idx) < len(block):
                        other_idx = [
                            i
                            for i, n in enumerate(block)
                            if getattr(n.embedding, "dtype", None) != np.float32
                        ]
                        block_scores = [0.0] * len(block)
                        for idx, sim in zip(
                            f32_idx,
                            self._score_dense_block(q_arr, [block[i] for i in f32_idx]),
                            strict=True,
                        ):
                            block_scores[idx] = sim
                        for idx, sim in zip(
                            other_idx,
                            self._score_dense_block(q_arr, [block[i] for i in other_idx]),
                            strict=True,
                        ):
                            block_scores[idx] = sim
                        scores.extend(block_scores)
                        continue
                scores.extend(self._score_dense_block(q_arr, block))
            except (ValueError, TypeError):
                for node in block:
                    if node.embedding is None:
                        scores.append(float("nan"))
                        continue
                    node_arr = np.asarray(node.embedding)
                    if node_arr.ndim == 1 and node_arr.shape[0] == q_arr.shape[1]:
                        node_check = (
                            node_arr
                            if np.issubdtype(node_arr.dtype, np.floating)
                            else np.asarray(node_arr, dtype=np.float64)
                        )
                        if not np.isfinite(node_check).all():
                            scores.append(float("nan"))
                            continue
                    similarity = cosine_similarity([query_embedding], [node.embedding])[0][0]
                    scores.append(float(similarity))
        return scores

    def _max_dense_cosine(
        self,
        query: str,
        file_id: str | None = None,
        file_filter: Callable[[str], bool] | None = None,
    ) -> float:
        """Return the highest cosine similarity between ``query`` and the candidate nodes.

        The value does not depend on the active ranker.

        Args:
            query: Search query.
            file_id: Optional file to scope the candidate set.
            file_filter: Optional test for the documents that may be ranked.

        Returns:
            A value from -1.0 to 1.0. It is 0.0 without candidates or with a query embedding that
            is not finite, and -1.0 when no candidate has a finite embedding.
        """
        candidate_nodes = [node for _, node in self._candidate_nodes(file_id, file_filter)]
        if not candidate_nodes:
            return 0.0

        query_embedding = self.model.encode([query])[0]
        if not np.isfinite(query_embedding).all():
            return 0.0
        sims = self._batched_dense_cosine(query_embedding, candidate_nodes)
        finite_sims = [s for s in sims if not np.isnan(s)]
        if not finite_sims:
            return -1.0
        return max(-1.0, max(finite_sims))

    def read_skeleton_evidence_aware(
        self,
        file_id: str,
        query: str,
        top_k: int = 5,
        min_similarity: float | None = None,
    ) -> str:
        """Return a skeleton whose anchors include the evidence, below the status of the evidence."""
        evidence = self.retrieve_evidence(
            query=query,
            file_id=file_id,
            top_k=top_k,
            min_similarity=min_similarity,
        )
        skeleton = self._generate_skeleton(
            file_id=file_id,
            query=query,
            anchor_node_ids=set(evidence.node_ids),
        )
        status = "SUFFICIENT" if evidence.sufficient else "INSUFFICIENT"
        lines = [
            f"=== EVIDENCE STATUS: {status} ===",
            (
                f"best_score={evidence.best_score:.3f} threshold={evidence.threshold:.3f} "
                f"expanded_search={evidence.used_expanded_search}"
            ),
            evidence.message,
            "",
            skeleton.skeleton_text,
        ]
        return "\n".join(lines)

    def modulate_region(
        self, node_ids: list[str], fidelity_level: FidelityLevel = FidelityLevel.RAW
    ) -> str:
        """Return the content of nodes at the requested level of detail.

        - ABSTRACT: short summary
        - OUTLINE: summary, position and key terms
        - STRUCTURE: summary, entities, token count and importance
        - DETAILED: summary, entities and the first sentences
        - RAW: full original text

        Args:
            node_ids: List of node IDs to retrieve
            fidelity_level: Desired level of detail

        Returns:
            Formatted content string
        """
        output_lines = []
        output_lines.append(f"=== MODULATED CONTENT (Fidelity: {fidelity_level.name}) ===\n")

        for node_id in node_ids:
            if node_id not in self.chunks:
                output_lines.append(f"[{node_id}] [WARN] Node not found\n")
                continue

            node = self.chunks[node_id]

            if fidelity_level == FidelityLevel.ABSTRACT:
                summary = self._generate_summary(node.text, max_length=100)
                output_lines.append(f"[{node_id}] Abstract:\n  {summary}\n")

            elif fidelity_level == FidelityLevel.OUTLINE:
                summary = self._generate_summary(node.text, max_length=120)
                position = node.metadata.get("position", "?")
                entities = ", ".join(node.metadata["entities"][:2])

                output_lines.append(f"[{node_id}] Outline:")
                output_lines.append(f"  Position: Section {position}")
                output_lines.append(f"  Summary: {summary}")
                if entities:
                    output_lines.append(f"  Key terms: {entities}")
                output_lines.append("")

            elif fidelity_level == FidelityLevel.STRUCTURE:
                summary = self._generate_summary(node.text, max_length=150)
                entities = ", ".join(node.metadata["entities"])

                output_lines.append(f"[{node_id}] Structure:")
                output_lines.append(f"  Summary: {summary}")
                output_lines.append(f"  Entities: {entities}")
                output_lines.append(f"  Tokens: {node.metadata['tokens']}")
                output_lines.append(f"  Importance: {node.importance:.3f}\n")

            elif fidelity_level == FidelityLevel.DETAILED:
                summary = self._generate_summary(node.text, max_length=200)
                entities = ", ".join(node.metadata["entities"])

                sentences = re.split(r"(?<=[.!?])\s+", node.text)
                excerpt = " ".join(sentences[: min(3, len(sentences))])
                if len(excerpt) > 300:
                    excerpt = excerpt[:300] + "..."

                output_lines.append(f"[{node_id}] Detailed:")
                output_lines.append(f"  Summary: {summary}")
                output_lines.append(f"  Entities: {entities}")
                output_lines.append(f"  Key excerpt:\n    {excerpt}")
                output_lines.append(
                    f"  Metadata: {node.metadata['tokens']} tokens, importance {node.importance:.3f}\n"
                )

            else:  # FidelityLevel.RAW
                output_lines.append(f"[{node_id}] Full Content:")
                output_lines.append("--- BEGIN ---")
                output_lines.append(node.text)
                output_lines.append("--- END ---")
                output_lines.append(
                    f"Metadata: {node.metadata['tokens']} tokens, importance {node.importance:.3f}\n"
                )

        return "\n".join(output_lines)

    def _bm25_scores_for_nodes(
        self,
        query: str,
        candidate_nodes: list[tuple[str, "SemanticNode"]],
    ) -> list[tuple[str, float]]:
        """Return the BM25 scores of the candidate nodes, highest first.

        The candidates must be the same as for the dense ranking. Other documents would
        distort the inverse document frequencies. The scores use the original text, because
        skeletons contain placeholders for hidden nodes.

        Args:
            query: Search query string.
            candidate_nodes: List of (node_id, SemanticNode) to score.

        Returns:
            (node_id, score) pairs. Nodes with a score of 0 are left out.
        """
        if not candidate_nodes:
            return []

        node_ids = [nid for nid, _ in candidate_nodes]
        texts = [node.text for _, node in candidate_nodes]

        raw_scores = _bm25_score_texts(query, texts)

        scored = [
            (node_id, float(score))
            for node_id, score in zip(node_ids, raw_scores, strict=True)
            if score > 0.0
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    @staticmethod
    def _rrf_fuse(
        dense_ranked: list[tuple[str, float]],
        bm25_ranked: list[tuple[str, float]],
        k: int = _RRF_K,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Combine two rankings with reciprocal rank fusion (Cormack et al., SIGIR 2009).

        RRF(d) = Σ_r  1 / (k + rank_r(d))

        Only the ranks matter, not the scores. If ``bm25_ranked`` is empty, the order of
        the dense ranking is kept.

        Args:
            dense_ranked: (node_id, cosine_score) sorted descending.
            bm25_ranked:  (node_id, bm25_score) sorted descending.
            k: RRF constant.
            top_k: Number of top results to return.

        Returns:
            (node_id, rrf_score) sorted descending. An RRF score is not a cosine similarity.
        """
        rrf_scores: dict[str, float] = {}
        for rank, (node_id, _) in enumerate(dense_ranked, start=1):
            rrf_scores[node_id] = rrf_scores.get(node_id, 0.0) + 1.0 / (k + rank)
        for rank, (node_id, _) in enumerate(bm25_ranked, start=1):
            rrf_scores[node_id] = rrf_scores.get(node_id, 0.0) + 1.0 / (k + rank)
        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return fused[:top_k]

    def _candidate_nodes(
        self,
        file_id: str | None = None,
        file_filter: Callable[[str], bool] | None = None,
    ) -> list[tuple[str, SemanticNode]]:
        """Return the nodes a query is ranked against, with vectors of the active model."""
        self.refresh_vectors(file_id, file_filter)
        allowed: dict[str, bool] = {}
        candidates: list[tuple[str, SemanticNode]] = []
        # Copy first: an ingest or a deletion may run on another thread.
        for node_id, node in list(self.chunks.items()):
            owner = extract_file_id_from_node(node_id)
            if owner not in allowed:
                allowed[owner] = (not file_id or owner == file_id) and (
                    file_filter is None or file_filter(owner)
                )
            if allowed[owner]:
                candidates.append((node_id, node))
        return candidates

    def search_semantic_with_scores_typed(
        self,
        query: str,
        file_id: str | None = None,
        top_k: int = 5,
        file_filter: Callable[[str], bool] | None = None,
    ) -> tuple[list[tuple[str, float]], str]:
        """Rank nodes for a query and report which kind of score was used.

        ``GOTCONTEXT_SEARCH_RANKING`` selects the method:
          - "vector" (default): cosine similarity of the embeddings
          - "hybrid": cosine and BM25 rankings combined with reciprocal rank fusion (RRF)
          - "auto": like "hybrid" if the query contains lexical signals, otherwise like "vector"

        Args:
            query: Search query
            file_id: Optional file to search within
            top_k: Number of results to return
            file_filter: Optional test for the documents that may be ranked

        Returns:
            (ranked (node_id, score) tuples, score_type). ``score_type`` is "cosine" for
            similarities in [-1.0, 1.0] or "rrf" for RRF scores.
        """
        candidate_nodes = self._candidate_nodes(file_id, file_filter)
        if not candidate_nodes:
            return [], "cosine"

        query_embedding = self.model.encode([query])[0]
        sims = self._batched_dense_cosine(query_embedding, [node for _, node in candidate_nodes])
        dense_ranked: list[tuple[str, float]] = [
            (node_id, sim)
            for (node_id, _), sim in zip(candidate_nodes, sims, strict=True)
            if math.isfinite(sim)
        ]
        dense_ranked.sort(key=lambda x: x[1], reverse=True)

        # The reranker needs a larger pool than top_k, so that it can promote candidates.
        rerank_on = constants.RERANK_ENABLED
        pool_k = max(top_k, constants.RERANK_POOL_SIZE) if rerank_on else top_k

        if _search_ranking() == "hybrid":
            bm25_ranked = self._bm25_scores_for_nodes(query, candidate_nodes)
            ranked = self._rrf_fuse(dense_ranked, bm25_ranked, k=_RRF_K, top_k=pool_k)
            score_type = "rrf"
        elif _search_ranking() == "auto" and _query_needs_keywords(query):
            # The gate looks only at the query, so BM25 is not computed when it is closed.
            bm25_ranked = self._bm25_scores_for_nodes(query, candidate_nodes)
            ranked = self._rrf_fuse(dense_ranked, bm25_ranked, k=_RRF_K, top_k=pool_k)
            score_type = "rrf"
        else:
            ranked = dense_ranked[:pool_k]
            score_type = "cosine"

        if rerank_on:
            ranked = self._rerank_pool(query, ranked)

        return ranked[:top_k], score_type

    def _get_rerank_scorer(self):
        """Return the cross-encoder scorer and create it on first use."""
        scorer = getattr(self, "_rerank_scorer", None)
        if scorer is None:
            from .cross_encoder_scorer import CrossEncoderScorer

            scorer = CrossEncoderScorer()
            self._rerank_scorer = scorer
        return scorer

    def _rerank_pool(self, query: str, ranked: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Reorder the retrieved candidates with the cross-encoder.

        If the model cannot be loaded or scoring fails, the retrieval order is kept.
        """
        try:
            reordered, _did = rerank_candidates(
                query,
                ranked,
                text_of=lambda pair: (self.chunks[pair[0]].text if pair[0] in self.chunks else ""),
                score_of=lambda pair: pair[1],
                scorer=self._get_rerank_scorer(),
                config=RerankConfig(enabled=True, pool_size=constants.RERANK_POOL_SIZE),
            )
            return reordered
        except Exception:  # pragma: no cover
            logger.warning(
                "Reranking failed. The results keep the order of the search.", exc_info=True
            )
            return ranked

    def search_semantic_with_scores(
        self,
        query: str,
        file_id: str | None = None,
        top_k: int = 5,
        file_filter: Callable[[str], bool] | None = None,
    ) -> list[tuple[str, float]]:
        """Rank nodes for a query, like ``search_semantic_with_scores_typed`` without the label.

        Args:
            query: Search query
            file_id: Optional file to search within
            top_k: Number of results to return
            file_filter: Optional test for the documents that may be ranked

        Returns:
            List of (node_id, score) tuples ranked by relevance.
            The scores are cosine similarities or RRF scores, depending on the ranker.
        """
        ranked, _score_type = self.search_semantic_with_scores_typed(
            query, file_id, top_k, file_filter
        )
        return ranked

    def search_semantic(self, query: str, file_id: str | None = None, top_k: int = 5) -> list[str]:
        """Return the nodes that match a query, without scores.

        Args:
            query: Search query
            file_id: Optional file to search within
            top_k: Number of results to return

        Returns:
            List of node IDs ranked by relevance
        """
        results = self.search_semantic_with_scores(query, file_id, top_k)
        return [node_id for node_id, _ in results]

    def _baseline_skeleton_metrics(self, file_id: str, total_tokens: int) -> tuple[int, float]:
        """Return (skeleton_tokens, compression_ratio) without generating a skeleton.

        The values come from the statistics of the ingest, from the cached baseline skeleton,
        or from an estimate based on the graph, in this order.
        """
        cached = self._baseline_skeleton_stats.get(file_id)
        if cached is not None:
            return int(cached["skeleton_tokens"]), float(cached["ratio"])

        baseline_text = self._baseline_skeleton_cache.get(file_id)
        if baseline_text is not None:
            skeleton_tokens = self._count_tokens(baseline_text)
            ratio = total_tokens / max(skeleton_tokens, 1)
            self._baseline_skeleton_stats[file_id] = {
                "skeleton_tokens": skeleton_tokens,
                "ratio": ratio,
            }
            return skeleton_tokens, ratio

        # A document restored from storage has a graph but no cached skeleton.
        skeleton_tokens = self._estimate_skeleton_tokens_from_graph(file_id)
        if skeleton_tokens > 0:
            ratio = total_tokens / skeleton_tokens
            self._baseline_skeleton_stats[file_id] = {
                "skeleton_tokens": skeleton_tokens,
                "ratio": ratio,
            }
            return skeleton_tokens, ratio

        return total_tokens, 1.0

    def _estimate_skeleton_tokens_from_graph(self, file_id: str) -> int:
        """Estimate the tokens of the baseline skeleton from the graph, without side effects.

        The estimate is the sum of the tokens of the anchor nodes, which are the most
        important nodes within the skeleton budget. Returns 0 if there are no nodes.
        """
        graph = self.graphs.get(file_id)
        if graph is None:
            return 0

        file_nodes = [
            (nid, self.chunks[nid])
            for nid in graph.nodes()
            if _node_belongs_to_file(nid, file_id) and nid in self.chunks
        ]
        if not file_nodes:
            return 0

        _, num_skeleton = self._skeleton_budget(file_id, file_nodes)
        ranked = sorted(file_nodes, key=lambda item: item[1].importance, reverse=True)
        skeleton_tokens = sum(
            int(node.metadata.get("tokens", 0)) for _, node in ranked[:num_skeleton]
        )
        return skeleton_tokens

    def get_stats(self, file_id: str | None = None) -> dict:
        """Return statistics about one document or about all documents.

        The call is read-only and does not generate a skeleton.
        """
        if file_id:
            if file_id not in self.graphs:
                raise ValueError(f"Document '{display_file_id(file_id)}' not found")

            graph = self.graphs[file_id]
            nodes = [nid for nid in graph.nodes() if _node_belongs_to_file(nid, file_id)]

            total_tokens = sum(self.chunks[nid].metadata["tokens"] for nid in nodes)

            skeleton_tokens, compression_ratio = self._baseline_skeleton_metrics(
                file_id, total_tokens
            )

            return {
                "file_id": file_id,
                "total_nodes": len(nodes),
                "total_edges": graph.number_of_edges(),
                "total_tokens": total_tokens,
                "skeleton_tokens": skeleton_tokens,
                "compression_ratio": compression_ratio,
                "metadata": self.file_metadata.get(file_id, {}),
            }
        else:
            return {
                "total_files": len(self.graphs),
                "total_documents": len(self.graphs),
                "total_nodes": len(self.chunks),
                "files": list(self.graphs.keys()),
            }

    def get_statistics(self, file_id: str | None = None) -> dict:
        """Return the same result as ``get_stats``."""
        return self.get_stats(file_id)

    async def stream_skeleton(self, file_id: str, query: str | None = None):
        """Yield the skeleton text line by line.

        This is not an MCP tool, because MCP tools return a single response.

        Args:
            file_id: Document identifier
            query: Optional query that guides the selection of the nodes
        """
        skeleton = self._generate_skeleton(file_id, query=query)
        lines = skeleton.skeleton_text.split("\n")
        for i, line in enumerate(lines):
            if i < len(lines) - 1:
                yield line + "\n"
            else:
                yield line

    def find_duplicates(
        self,
        threshold: float = 0.95,
        timeout_seconds: float = 30.0,
        file_filter: Callable[[str], bool] | None = None,
    ) -> list[dict]:
        """Return the pairs of similar chunks that belong to different documents.

        Args:
            threshold: Lowest cosine similarity of a pair
            timeout_seconds: Time limit in seconds
            file_filter: Optional test for the documents to compare

        Returns:
            Dictionaries with ``node_a``, ``node_b`` and ``similarity``. At the time limit, the
            pairs found so far are returned, and the last entry has the key ``warning``.
        """
        import numpy as np
        import time

        all_nodes = self._candidate_nodes(file_filter=file_filter)
        if len(all_nodes) < 2:
            return []

        duplicates = []
        start_time = time.monotonic()
        for i in range(len(all_nodes)):
            nid_a, node_a = all_nodes[i]
            # Symbols in code node IDs can contain underscores, so use the node ID parser.
            file_a = extract_file_id_from_node(nid_a)

            for j in range(i + 1, len(all_nodes)):
                if (
                    j == i + 1 or j % 1000 == 0
                ) and time.monotonic() - start_time > timeout_seconds:
                    duplicates.append(
                        {
                            "node_a": "__timeout__",
                            "node_b": "__timeout__",
                            "similarity": 0.0,
                            "warning": f"The search stopped after {timeout_seconds}s. The result is incomplete.",
                        }
                    )
                    return duplicates

                nid_b, node_b = all_nodes[j]
                file_b = extract_file_id_from_node(nid_b)

                if file_a == file_b:
                    continue

                if node_a.embedding is None or node_b.embedding is None:
                    continue
                # Embedding models can differ in the number of dimensions.
                if node_a.embedding.shape[0] != node_b.embedding.shape[0]:
                    continue
                dot = np.dot(node_a.embedding, node_b.embedding)
                norm_a = np.linalg.norm(node_a.embedding)
                norm_b = np.linalg.norm(node_b.embedding)
                if norm_a == 0 or norm_b == 0:
                    continue
                similarity = dot / (norm_a * norm_b)

                if similarity >= threshold:
                    duplicates.append(
                        {
                            "node_a": nid_a,
                            "node_b": nid_b,
                            "similarity": round(float(similarity), 4),
                        }
                    )

        return duplicates
