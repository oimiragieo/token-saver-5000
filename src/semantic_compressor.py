"""Semantic compressor for text: setup, chunking, summaries and the PageRank cache."""

import hashlib
import logging
import re
from itertools import pairwise

import numpy as np
import networkx as nx
from .similarity import build_similarity_edges, cosine_similarity
import tiktoken

from .constants import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TEXT_MODEL,
    SEARCH_RANKING,
    RERANK_ENABLED,
    RERANK_POOL_SIZE,
)
from .embeddings import EmbeddingManager, _EmbeddingManagerAdapter
from .node_identity import extract_file_id_from_node
from .structured_content import (
    cut_before_records,
    group_parts_by_size,
    last_line_break,
    split_csv_records,
    split_json_records,
    split_jsonl_records,
)
from .token_estimation import encode_document_text
from .reranker_gate import RerankConfig, rerank_candidates
from .semantic_compressor_types import (
    DiffReingestionResult,
    EvidenceResult,
    FidelityLevel,
    SemanticNode,
    SkeletonResponse,
    compute_adaptive_ratio,
    _gate_query_has_lexical_shape,
    _query_needs_keywords,
    _node_belongs_to_file,
    _MAX_GRAPH_CHUNKS,
    _SIMILARITY_BLOCK_SIZE,
    _SENTENCE_SPLIT_RE,
    _strip_admonition_markers,
)
from .semantic_compressor_ingest import SemanticCompressorIngestMixin
from .semantic_compressor_retrieval import SemanticCompressorRetrievalMixin

logger = logging.getLogger(__name__)

# One or more empty lines, which can contain spaces. A line ends with "\n", "\r\n" or "\r".
_PARAGRAPH_BREAK_RE = re.compile(r"(?:\r\n|\r(?!\n)|\n)(?:[^\S\r\n]*(?:\r\n|\r(?!\n)|\n))+")
_HEADING_RE = re.compile(r"(?<![^\r\n])#{1,3} ")
_SECTION_START_RE = re.compile(r"(?<![^\r\n])(?=#{2,3} )")


def _split_after(separator: re.Pattern[str], text: str) -> list[str]:
    """Cut a text after each match of a separator and leave out empty parts at both ends.

    Every part is a slice of the text. Spaces after a line break belong to the next part, because
    they are the indentation of its first line.
    """
    cuts = [0]
    for match in separator.finditer(text):
        cuts.append(last_line_break(text, *match.span()) + 1 or match.end())
    cuts.append(len(text))
    return [text[start:end] for start, end in pairwise(cuts) if text[start:end].strip()]


def _without_outer_space(chunk: str) -> str:
    """Remove empty lines before a chunk and the space behind it. The indentation stays."""
    chunk = chunk.rstrip()
    first = len(chunk) - len(chunk.lstrip())
    return chunk[last_line_break(chunk, 0, first) + 1 :]


class SemanticCompressor(SemanticCompressorIngestMixin, SemanticCompressorRetrievalMixin):
    """Compress text documents and return their content at a requested level of detail.

    Ingestion splits the text into chunks and connects similar chunks in a graph. PageRank
    scores the importance of each chunk. The skeleton shows the important chunks, and the
    original text of every chunk can be requested by its node identifier.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_TEXT_MODEL,
        similarity_threshold: float = 0.75,
        skeleton_ratio: float | str = 0.2,
    ):
        """Initialize the semantic compressor.

        Args:
            model_name: Name of the text embedding model
            similarity_threshold: Minimum cosine similarity for a graph edge
            skeleton_ratio: Fraction of the nodes that become anchors in the skeleton,
                or "auto" to derive it from the size of the document
        """
        super().__init__()
        # The manager shares loaded models between compressors.
        self._embedding_manager = EmbeddingManager()
        # The chunk boundary threshold depends on the model.
        self.model_name = model_name
        try:
            self.model = self._embedding_manager.get_text_embedder(model_name)
        except (ImportError, TypeError):
            # sentence-transformers is not installed. The adapter calls the manager's encode(),
            # which uses ONNX and then TF-IDF.
            self.model = _EmbeddingManagerAdapter(self._embedding_manager)
        # Identifies the vector space. The ONNX adapter always runs the default model.
        self.embedding_model = (
            DEFAULT_TEXT_MODEL if isinstance(self.model, _EmbeddingManagerAdapter) else model_name
        )
        self.similarity_threshold = similarity_threshold
        self.skeleton_ratio = skeleton_ratio

        # Skeleton ratio per document. Concurrent requests share this compressor, so a request
        # must not change ``skeleton_ratio`` for the other documents.
        self._file_skeleton_ratio_overrides: dict[str, float | str] = {}

        # Weight of the redundancy penalty when a query guides the selection (COMI, arXiv
        # 2602.01719). ``set_lambda_redundancy`` changes it.
        from .token_refiner import MIGConfig

        self.lambda_redundancy: float = MIGConfig().lambda_redundancy

        # PageRank scores per document and graph hash.
        self._pagerank_cache: dict[str, dict[str, float]] = {}

        self.tokenizer: tiktoken.Encoding | None
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
            self.use_tiktoken = True
        except Exception:
            logger.warning(
                "tiktoken is not available. Token counts are estimated from the number of words."
            )
            self.tokenizer = None
            self.use_tiktoken = False

        from .context_decay import AccessTracker
        from .compression_replay import CompressionReplayLog
        from .temporal_graph import TemporalGraph

        self._access_tracker = AccessTracker()
        self._compression_replay = CompressionReplayLog()
        self._temporal_graph = TemporalGraph()

    def _count_tokens(self, text: str) -> int:
        """Count the tokens with tiktoken, or estimate them from the number of words."""
        if self.use_tiktoken and self.tokenizer:
            try:
                return len(encode_document_text(self.tokenizer, text))
            except Exception as error:
                logger.warning("Cannot count the tokens, so they are estimated: %s", error)

        # Estimate of 1.3 tokens per word.
        return int(len(text.split()) * 1.3)

    def _compute_graph_hash(self, graph: nx.Graph, doc_id: str) -> str:
        """Return a hash of the nodes, the edges and the edge weights.

        Python's hash() differs between processes, so this uses SHA-1. The weights are
        included because a new version of a document can keep the same edges with other weights.

        Returns:
            16 hexadecimal digits
        """
        edge_data = sorted(
            (u, v, round(graph[u][v].get("weight", 1.0), 4)) for u, v in graph.edges()
        )
        content = f"{doc_id}:{edge_data}:{sorted(graph.nodes)}"
        return hashlib.sha1(content.encode(), usedforsecurity=False).hexdigest()[:16]

    def _clear_cache_for_doc(self, file_id: str) -> int:
        """Remove the PageRank scores of a document from the cache and return their number."""
        # Compare the whole key without the graph hash, so that the scores of "doc_old" stay when
        # "doc" is cleared.
        cache_id = f"pagerank_{file_id}"
        keys_to_remove = [k for k in self._pagerank_cache if k.rpartition("_")[0] == cache_id]
        for k in keys_to_remove:
            del self._pagerank_cache[k]
        if keys_to_remove:
            logger.debug(f"Cleared {len(keys_to_remove)} PageRank cache entries for {file_id}")
        return len(keys_to_remove)

    def purge_document_caches(self, file_id: str) -> None:
        """Remove the cached skeleton and PageRank scores of a deleted document."""
        if hasattr(self, "_baseline_skeleton_cache"):
            self._baseline_skeleton_cache.pop(file_id, None)
        if hasattr(self, "_baseline_skeleton_stats"):
            self._baseline_skeleton_stats.pop(file_id, None)
        self._clear_cache_for_doc(file_id)

    def _get_cached_pagerank(self, graph: nx.Graph, doc_id: str) -> dict[str, float]:
        """Return the PageRank scores of a graph from the cache, or compute and store them.

        A change to the graph changes the hash in the cache key, so the scores are computed again.

        Args:
            graph: Graph of the document
            doc_id: Document identifier, which is part of the cache key

        Returns:
            Importance from 0.0 to 1.0 for each node ID
        """
        graph_hash = self._compute_graph_hash(graph, doc_id)
        cache_key = f"pagerank_{doc_id}_{graph_hash}"

        if cache_key in self._pagerank_cache:
            logger.debug(f"PageRank cache hit for {doc_id} ({len(graph.nodes)} nodes)")
            return self._pagerank_cache[cache_key]

        logger.debug(f"PageRank cache miss for {doc_id}, computing ({len(graph.nodes)} nodes)")
        from .pagerank_numpy import compute_pagerank

        pagerank = compute_pagerank(graph)
        self._pagerank_cache[cache_key] = pagerank

        return pagerank

    def _split_paragraphs(self, text: str, max_chunk_size: int) -> list[str]:
        """Split a text between paragraphs. A paragraph above the limit is split at sentences."""
        parts: list[str] = []
        for paragraph in _split_after(_PARAGRAPH_BREAK_RE, text):
            if self._count_tokens(paragraph) > max_chunk_size:
                # This pattern also splits at the full-width marks of Chinese and Japanese.
                parts.extend(_split_after(_SENTENCE_SPLIT_RE, paragraph))
            else:
                parts.append(paragraph)
        return group_parts_by_size(parts, max_chunk_size, self._count_tokens)

    def _extract_heading_metadata(self, text: str) -> dict:
        """Return the level and text of the Markdown heading at the start of a chunk.

        The result is empty when the chunk does not start with a heading.
        """
        match = re.match(r"(#{1,6}) ([^\r\n]*\S)", text.strip())
        if not match:
            return {}
        return {
            "heading_level": len(match.group(1)),
            "heading_text": match.group(2).strip(),
            "chunking_strategy_resolved": "markdown_section_v1",
        }

    def _prepare_raw_chunks(
        self,
        text: str,
        structured_kind,
        strategy: str = "auto",
        *,
        max_chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> list[str]:
        """Split a document into the chunks that become nodes.

        Every chunk is an exact slice of the text, and only space is left out between chunks.
        JSON arrays, JSON Lines and CSV files are split at record boundaries, and consecutive
        records are grouped by size. A CSV file that ``split_csv_records`` cannot split safely,
        and all other content, uses the text chunker.
        """
        records: list[str] | None = None
        header_size = 0
        if structured_kind == "json_array":
            records = split_json_records(text)
        elif structured_kind == "jsonl":
            records = split_jsonl_records(text)
        elif structured_kind == "csv" and (table := split_csv_records(text)):
            records = [table[0], *table[1]]
            # The header is a node of its own. Repeating it in each group could push a group over
            # the size limit.
            header_size = 1
        if not records:
            return self._chunk_text(text, max_chunk_size=max_chunk_size, strategy=strategy)

        parts = cut_before_records(text, records)
        group_size = min(max_chunk_size, DEFAULT_CHUNK_SIZE)
        groups = group_parts_by_size(parts[header_size:], group_size, self._count_tokens)
        return [_without_outer_space(chunk) for chunk in parts[:header_size] + groups]

    def _chunk_text(
        self, text: str, max_chunk_size: int = DEFAULT_CHUNK_SIZE, strategy: str = "auto"
    ) -> list[str]:
        """Split text into chunks at headings, paragraphs or sentences.

        Args:
            text: Input text to chunk
            max_chunk_size: Target size of a chunk in tokens. A section can be 1.5 times as
                large before it is split, and a long sentence is never split.
            strategy: "semantic" compares the embeddings of neighboring paragraphs and starts
                a new chunk where the topic changes. "fixed" splits Markdown with several
                headings at its headings, and other text at paragraphs and sentences.
                "auto" selects "semantic" for texts of at least 400 tokens and 3 paragraphs.
        """
        paragraphs = _split_after(_PARAGRAPH_BREAK_RE, text)
        if strategy == "auto":
            long_text = len(paragraphs) >= 3 and self._count_tokens(text) >= 400
            strategy = "semantic" if long_text else "fixed"

        chunks = self._split_at_headings(text, max_chunk_size)
        if strategy == "semantic":
            try:
                semantic_chunks = self._split_at_topics(text, paragraphs, max_chunk_size)
                if len(semantic_chunks) <= len(chunks):
                    chunks = semantic_chunks
            except Exception as exc:
                logger.warning(
                    f"Semantic chunking failed. The text is split at headings and paragraphs: {exc}"
                )
        return [_without_outer_space(chunk) for chunk in chunks]

    def _split_at_topics(self, text: str, paragraphs: list[str], max_chunk_size: int) -> list[str]:
        """Start a new chunk where the embeddings of neighboring paragraphs differ."""
        from .constants import get_semantic_chunk_boundary_threshold
        from .semantic_chunking import chunk_by_semantics

        units = paragraphs if len(paragraphs) >= 3 else _split_after(_SENTENCE_SPLIT_RE, text)
        groups = chunk_by_semantics(
            units,
            encode_fn=lambda texts: self.model.encode([unit.strip() for unit in texts]),
            # Models differ in the similarity that they give to unrelated paragraphs.
            threshold=get_semantic_chunk_boundary_threshold(getattr(self, "model_name", None)),
            max_chunk_size=max_chunk_size,
            token_count_fn=self._count_tokens,
        )
        return ["".join(group) for group in groups]

    def _split_at_headings(self, text: str, max_chunk_size: int) -> list[str]:
        """Split Markdown with several headings at its H2 and H3 headings, and other text by size.

        A chunk that spans two sections has an embedding that matches neither heading well.
        """
        headings = _HEADING_RE.findall(text)
        has_sections = len(headings) >= 3 or len([h for h in headings if h != "# "]) >= 2
        sections = _split_after(_SECTION_START_RE, text) if has_sections else []
        if len(sections) < 2:
            return self._split_paragraphs(text, max_chunk_size)
        chunks: list[str] = []
        for section in sections:
            if self._count_tokens(section) > max_chunk_size * 1.5:
                chunks.extend(self._split_paragraphs(section, max_chunk_size))
            else:
                chunks.append(section)
        return chunks

    def _extract_key_entities(self, text: str, max_entities: int = 5) -> list[str]:
        """Return capitalized words as an approximation of the named entities in a text.

        Words at the start of a sentence and common capitalized words are left out.
        """
        # Words that can be capitalized within a sentence but do not name an entity.
        stopwords = frozenset(
            {
                "The",
                "This",
                "That",
                "These",
                "Those",
                "A",
                "An",
                "It",
                "Its",
                "He",
                "She",
                "They",
                "We",
                "You",
                "In",
                "On",
                "At",
                "For",
                "But",
                "And",
                "Or",
                "Nor",
                "If",
                "So",
                "As",
                "Of",
                "To",
                "From",
                "By",
                "With",
                "Then",
                "There",
                "Here",
                "When",
                "Where",
                "What",
                "Which",
                "Who",
                "Whom",
                "How",
                "Why",
                "Section",
                "Also",
                "However",
                "Their",
                "Our",
                "Your",
                "His",
                "Her",
                "My",
                "Not",
                "No",
                "Yes",
                "Is",
                "Are",
                "Was",
                "Were",
                "Will",
                "Would",
                "Can",
                "Could",
                "Should",
                "May",
                "Might",
                "Must",
                "Do",
                "Does",
                "Did",
                "Have",
                "Has",
                "Had",
                "Be",
                "Been",
                "Being",
                "Each",
                "Every",
                "Some",
                "Any",
                "All",
                "Both",
                "Because",
                # Python literals in source code that is ingested as text.
                "None",
                "True",
                "False",
                # Words that are common as section headings.
                "Overview",
                "Summary",
                "Introduction",
                "Conclusion",
                "Background",
                "Motivation",
                "Abstract",
                "Appendix",
                "Contents",
                "Prerequisites",
                "Requirements",
                "Installation",
                "Notes",
                "Example",
                "Examples",
                "References",
                "Design",
                # Adverbs and connectives.
                "Only",
                "Just",
                "Even",
                "Once",
                "Still",
                "Yet",
                "Again",
                "Perhaps",
                "Instead",
                "Otherwise",
                "Meanwhile",
                "Therefore",
                "Thus",
                "Hence",
                "Rather",
                "Furthermore",
                "Moreover",
                "Additionally",
                # Function words in capitals for emphasis. Two-letter words such as IT and US are
                # not listed, because they can be acronyms.
                "NOT",
                "AND",
                "BUT",
                "NOR",
            }
        )
        # Keep the text of Markdown links and drop the URL.
        cleaned_text = re.sub(r"\[([^\[\]]+)\]\([^)]+\)", r"\1", text)
        words = cleaned_text.split()
        entities = []
        for i, word in enumerate(words):
            # Skip the first word of a sentence, which is always capitalized.
            if word[0].isupper() and i > 0 and words[i - 1][-1] not in ".!?":
                # Underscores stay, because they can be part of an identifier.
                cleaned = word.strip(".,;:!?\"'()[]{}*")
                # Reduce a code fragment such as `Error(f"failed` to the identifier. An
                # apostrophe does not cut the word, because names such as O'Reilly contain one.
                cleaned = re.split(r'[()"]', cleaned, maxsplit=1)[0]
                # Skip URLs and the rest of a malformed link. A single slash is allowed,
                # because names such as TCP/IP contain one.
                if (
                    "://" in cleaned
                    or "](" in cleaned
                    or cleaned.lower().startswith(("http:", "https:"))
                ):
                    continue
                if len(cleaned) >= 2 and cleaned not in stopwords:
                    entities.append(cleaned)

        # Remove duplicates in order of appearance, so that the result is the same in every run.
        return list(dict.fromkeys(entities))[:max_entities]

    def _generate_summary(self, text: str, max_length: int = 100) -> str:
        """Return the first sentence with content, without Markdown syntax.

        A sentence longer than ``max_length`` characters is cut and ends with "...".
        """
        cleaned = re.sub(r"\[([^\[\]]+)\]\([^)]+\)", r"\1", text)  # [text](url) -> text
        cleaned = cleaned.replace("`", "")
        # Remove emphasis with asterisks. Underscores stay, because identifiers contain them.
        cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)  # **bold** -> bold
        cleaned = re.sub(r"\*(.+?)\*", r"\1", cleaned)  # *italic* -> italic
        # Do this before the split, because the pattern treats '!!!' as the end of a sentence.
        cleaned = _strip_admonition_markers(cleaned)
        # Remove the heading markers of every line, because one candidate can span several lines.
        # Names such as C# and F# stay, because the marker must be at the start of a line.
        cleaned = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", cleaned)
        # Remove the blockquote markers of every line. A ">" within a line stays.
        cleaned = re.sub(r"(?m)^[ \t]*(?:>[ \t]?)+", "", cleaned)
        sentences = _SENTENCE_SPLIT_RE.split(cleaned)
        summary = ""
        for candidate in sentences:
            candidate = re.sub(r"^\s*#{1,6}\s+", "", candidate)
            candidate = re.sub(r"^\s*[-*+]\s+", "", candidate)
            candidate = re.sub(r"^\s*\d+\.\s+", "", candidate)
            candidate = re.sub(r"\s+", " ", candidate).strip()
            # Skip candidates without a letter or digit, such as '---'. The pattern matches the
            # letters of every script.
            if candidate and re.search(r"[^\W_]", candidate):
                summary = candidate
                break
        if not summary:
            summary = cleaned.strip()
        if len(summary) > max_length:
            summary = summary[:max_length] + "..."
        return summary

    def _extractive_anchor_content(self, text: str, token_budget: int) -> str:
        """Return the first sentences of a text that fit in ``token_budget`` tokens.

        Markdown syntax is removed. The result contains at least one sentence when the text has
        content, even when that sentence exceeds the budget.
        """
        if not text or token_budget <= 0:
            return ""
        cleaned = re.sub(r"\[([^\[\]]+)\]\([^)]+\)", r"\1", text)  # [text](url) -> text
        cleaned = cleaned.replace("`", "")
        # The comments in _generate_summary explain these steps.
        cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)  # **bold** -> bold
        cleaned = re.sub(r"\*(.+?)\*", r"\1", cleaned)  # *italic* -> italic
        cleaned = _strip_admonition_markers(cleaned)
        cleaned = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", cleaned)
        kept: list[str] = []
        used = 0
        for candidate in _SENTENCE_SPLIT_RE.split(cleaned):
            candidate = re.sub(r"^\s*#{1,6}\s+", "", candidate)
            candidate = re.sub(r"^\s*[-*+]\s+", "", candidate)
            candidate = re.sub(r"^\s*\d+\.\s+", "", candidate)
            candidate = re.sub(r"\s+", " ", candidate).strip()
            if not candidate or not re.search(r"[^\W_]", candidate):
                continue
            t = self._count_tokens(candidate)
            if kept and used + t > token_budget:
                break
            kept.append(candidate)
            used += t
            if used >= token_budget:
                break
        return " ".join(kept)

    @staticmethod
    def _build_similarity_edges(
        embeddings: np.ndarray,
        node_ids: list[str],
        similarity_threshold: float,
        block_size: int = _SIMILARITY_BLOCK_SIZE,
        max_chunks: int = _MAX_GRAPH_CHUNKS,
    ) -> list[tuple[str, str, float]]:
        """Return the edges between similar nodes. Text embeddings are already L2-normalized."""
        return build_similarity_edges(
            embeddings, node_ids, similarity_threshold, block_size, max_chunks, normalize=False
        )
