"""Common interface of the text compressor and the code compressor.

Files with a known source code extension go to CodeSemanticCompressor, and everything else goes to
SemanticCompressor. Code files also go to SemanticCompressor if CodeSemanticCompressor cannot be
created.
"""

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from collections.abc import Callable, Mapping

import networkx as nx
import numpy as np

from .constants import DEFAULT_TEXT_MODEL
from .semantic_compressor import SemanticCompressor, SemanticNode, FidelityLevel
from .code_compressor import CodeSemanticCompressor, CodeChunk
from .node_identity import drop_document_chunks, extract_file_id_from_node
from .similarity import cosine_similarity

logger = logging.getLogger(__name__)


def _excerpt(text: str, limit: int) -> str:
    """Return the start of ``text``. An ellipsis marks that characters were left out."""
    return text if len(text) <= limit else f"{text[:limit]}..."


# Extensions of the files that CodeSemanticCompressor handles.
CODE_EXTENSIONS = {
    ".py",
    ".pyw",  # Python
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",  # JavaScript
    ".ts",
    ".tsx",
    ".mts",
    ".cts",  # TypeScript
    ".java",  # Java
    ".cpp",
    ".cc",
    ".cxx",
    ".c",
    ".h",
    ".hpp",
    ".hxx",  # C/C++
    ".go",  # Go
    ".rs",  # Rust
    ".rb",  # Ruby
    ".php",  # PHP
    ".swift",  # Swift
    ".kt",
    ".kts",  # Kotlin
    ".scala",  # Scala
    ".cs",  # C#
}


@dataclass
class AdapterNode:
    """Common form of SemanticNode and CodeChunk."""

    node_id: str
    text: str  # 'text' for SemanticNode, 'code' for CodeChunk
    embedding: np.ndarray
    importance: float
    metadata: dict[str, Any]
    source_type: str  # 'text' or 'code'

    # Set for code nodes only.
    chunk_type: str | None = None  # 'function', 'class', 'import', etc.
    name: str | None = None
    docstring: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    dependencies: list[str] | None = None


class CodeCompressionAdapter:
    """Sends documents to the text or code compressor and merges their results.

    The code model (about 400 MB) is loaded with the first code file. Set the environment variable
    PRELOAD_CODE_MODEL to "true" to load it at startup.
    """

    def __init__(
        self,
        text_model: str = DEFAULT_TEXT_MODEL,
        code_model: str = "microsoft/codebert-base",
        preload_code_model: bool = False,
        similarity_threshold: float = 0.75,
        skeleton_ratio: float | str = 0.2,
    ):
        """Create both compressors, the one for code only if ``preload_code_model`` is set.

        Args:
            text_model: Embedding model for text
            code_model: Embedding model for code
            preload_code_model: If True, load the code model immediately
            similarity_threshold: Minimum similarity for edges in the graphs of text documents
            skeleton_ratio: Fraction of nodes to include in the skeleton, or ``"auto"`` to let
                ``compute_adaptive_ratio`` choose it from the size of the document
        """
        self._text_compressor = SemanticCompressor(
            model_name=text_model,
            similarity_threshold=similarity_threshold,
            skeleton_ratio=skeleton_ratio,
        )

        self._code_model_name = code_model
        self._code_similarity_threshold = 0.70
        self._code_compressor: CodeSemanticCompressor | None = None
        self._code_model_available: bool | None = None  # None until the first attempt to load
        self._code_model_error: str | None = None

        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="code_compress_")

        # IDs of the documents that the code compressor holds.
        self._code_file_ids: set = set()

        # Other modules read these attributes directly.
        self.skeleton_ratio = skeleton_ratio
        self.similarity_threshold = similarity_threshold

        env_preload = os.environ.get("PRELOAD_CODE_MODEL", "").lower() == "true"
        if preload_code_model or env_preload:
            logger.info("Loading the code model at startup...")
            self._load_code_compressor()

        logger.info(
            "code_compression_adapter_initialized: text=%s code=%s preload=%s",
            text_model,
            code_model,
            preload_code_model or env_preload,
        )

    # Other modules read compressor attributes directly, so these methods and properties pass them
    # on. `graphs`, `chunks` and `file_metadata` merge the data of both compressors.

    def read_skeleton(self, file_id, **kwargs):
        return self._text_compressor.read_skeleton(file_id, **kwargs)

    def find_duplicates(self, *args, **kwargs):
        return self._text_compressor.find_duplicates(*args, **kwargs)

    async def diff_reingest_async(self, *args, **kwargs):
        return await self._text_compressor.diff_reingest_async(*args, **kwargs)

    # Handlers look up these attributes with inspect.getattr_static, which ignores __getattr__.
    @property
    def _temporal_graph(self):
        return self._text_compressor._temporal_graph

    @property
    def _access_tracker(self):
        return self._text_compressor._access_tracker

    @property
    def _compression_replay(self):
        return self._text_compressor._compression_replay

    def __getattr__(self, name):
        """Pass any other attribute on to the text compressor."""
        # Prevents infinite recursion while _text_compressor is not set.
        if name == "_text_compressor":
            raise AttributeError(name)
        return getattr(self._text_compressor, name)

    @property
    def graphs(self) -> dict[str, nx.Graph]:
        """Graphs of both compressors by document."""
        result = dict(self._text_compressor.graphs)
        if self._code_compressor:
            result.update(self._code_compressor.graphs)
        return result

    @property
    def chunks(self) -> dict[str, SemanticNode | CodeChunk]:
        """Nodes of both compressors by node ID."""
        result: dict[str, SemanticNode | CodeChunk] = dict(self._text_compressor.chunks)
        if self._code_compressor:
            result.update(self._code_compressor.chunks)
        return result

    @property
    def file_metadata(self) -> dict[str, dict]:
        """Metadata of both compressors by document."""
        result = dict(self._text_compressor.file_metadata)
        if self._code_compressor:
            result.update(self._code_compressor.file_metadata)
        return result

    def restore_persisted_document(
        self,
        file_id: str,
        chunks: dict[str, Any],
        graph_data: Any,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a saved document to the text compressor.

        Raises:
            ValueError: If a node ID does not match its key or belongs to another document
        """
        for chunk_key, chunk in chunks.items():
            if getattr(chunk, "node_id", None) != chunk_key:
                raise ValueError(f"The node_id of chunk '{chunk_key}' does not match its key")
            if extract_file_id_from_node(chunk_key) != file_id:
                raise ValueError(f"Chunk '{chunk_key}' does not belong to document '{file_id}'")

        graph: nx.Graph
        if isinstance(graph_data, nx.Graph):
            graph = graph_data
        elif isinstance(graph_data, dict):
            edges_key = "links" if "links" in graph_data else "edges"
            try:
                if "nodes" in graph_data:
                    graph = nx.node_link_graph(graph_data, edges=edges_key)
                else:
                    graph = nx.Graph()
            except Exception:
                graph = nx.Graph()
                for node_entry in graph_data.get("nodes", []):
                    nid = (
                        node_entry.get("id", node_entry.get("node_id"))
                        if isinstance(node_entry, dict)
                        else node_entry
                    )
                    if nid is not None:
                        graph.add_node(nid)
                for edge_entry in graph_data.get(edges_key, []):
                    if isinstance(edge_entry, dict):
                        src = edge_entry.get("source")
                        dst = edge_entry.get("target")
                        if src is not None and dst is not None:
                            attrs = {
                                k: v for k, v in edge_entry.items() if k not in ("source", "target")
                            }
                            graph.add_edge(src, dst, **attrs)
                    elif isinstance(edge_entry, (list, tuple)) and len(edge_entry) >= 2:
                        if len(edge_entry) >= 3 and isinstance(edge_entry[2], (int, float)):
                            graph.add_edge(edge_entry[0], edge_entry[1], weight=edge_entry[2])
                        else:
                            graph.add_edge(edge_entry[0], edge_entry[1])
        else:
            graph = nx.Graph()

        for node_id in chunks:
            if not graph.has_node(node_id):
                graph.add_node(node_id)

        tc = self._text_compressor
        tc.chunks.update(chunks)
        tc.graphs[file_id] = graph
        tc.set_file_skeleton_ratio(file_id, graph.graph.get("skeleton_ratio"))
        tc.file_metadata[file_id] = dict(metadata or {})
        tc.note_vector_model(file_id)
        self._code_file_ids.discard(file_id)

    def delete_document_from_memory(self, file_id: str) -> int:
        """Delete a document from both compressors.

        The ``chunks``, ``graphs`` and ``file_metadata`` properties return copies, so deleting from
        them has no effect.

        Args:
            file_id: Scoped ID of the document

        Returns:
            Number of deleted nodes
        """
        return self._forget_text_document(file_id) + self._forget_code_document(file_id)

    def _forget_text_document(self, file_id: str) -> int:
        """Delete a document from the text compressor and return the number of deleted nodes."""
        tc = self._text_compressor
        removed = drop_document_chunks(tc.chunks, file_id)
        tc.graphs.pop(file_id, None)
        tc.outdated_vectors.discard(file_id)
        tc.file_metadata.pop(file_id, None)
        # A later document with the same ID must not inherit the skeleton_ratio of this one.
        tc._file_skeleton_ratio_overrides.pop(file_id, None)
        if hasattr(tc, "purge_document_caches"):
            tc.purge_document_caches(file_id)
        return removed

    def _forget_code_document(self, file_id: str) -> int:
        """Delete a document from the code compressor and return the number of deleted nodes."""
        self._code_file_ids.discard(file_id)
        cc = self._code_compressor
        if cc is None:
            return 0
        removed = drop_document_chunks(cc.chunks, file_id)
        if hasattr(cc, "graphs"):
            cc.graphs.pop(file_id, None)
        if hasattr(cc, "file_metadata"):
            cc.file_metadata.pop(file_id, None)
        return removed

    def model_for_file(self, file_id: str):
        """Return the embedding model that created the vectors of this document."""
        if self._code_compressor is not None and file_id in self._code_file_ids:
            return self._code_compressor.model
        return self._text_compressor.model

    @property
    def model(self):
        """Embedding model of the text compressor."""
        return self._text_compressor.model

    def _load_code_compressor(self) -> CodeSemanticCompressor | None:
        """Return the code compressor, or None if it cannot be created.

        The compressor is created with the first call. A failed attempt is not repeated.
        """
        if self._code_compressor is not None:
            return self._code_compressor

        if self._code_model_available is False:
            return None

        try:
            logger.info("Loading the code model (about 400 MB)...")
            self._code_compressor = CodeSemanticCompressor(
                model_name=self._code_model_name,
                similarity_threshold=self._code_similarity_threshold,
            )
            self._code_model_available = True
            logger.info("Code model loaded")
            return self._code_compressor
        except Exception as e:
            self._code_model_available = False
            self._code_model_error = str(e)
            logger.warning(f"Cannot load the code model: {e}. Code files use the text compressor.")
            return None

    def _is_code_file(self, filepath: str) -> bool:
        """Check whether the extension belongs to a source code file."""
        if not filepath:
            return False
        ext = os.path.splitext(filepath)[1].lower()
        return ext in CODE_EXTENSIONS

    def is_code_model_available(self) -> bool:
        """Return whether the code compressor can be used, and create it if necessary."""
        if self._code_model_available is None:
            return self._load_code_compressor() is not None
        return self._code_model_available

    def get_code_model_status(self) -> dict[str, Any]:
        """Return the state of the code model."""
        return {
            "available": self._code_model_available,
            "loaded": self._code_compressor is not None,
            "model_name": self._code_model_name,
            "error": self._code_model_error,
            "code_files_ingested": len(self._code_file_ids),
        }

    async def ingest_file_async(
        self,
        text: str,
        file_id: str,
        metadata: dict | None = None,
        file_path: str | None = None,
        chunking_strategy: str = "stored",
        skeleton_ratio: float | str | None = "stored",
    ):
        """Ingest a document with the compressor that fits its file type.

        Args:
            text: Content to ingest
            file_id: Unique identifier for the document
            metadata: Metadata to store with the document
            file_path: Path whose extension selects the compressor
            chunking_strategy: Chunking strategy of the text compressor, or "stored" to use the
                strategy of the previous version
            skeleton_ratio: Share of the nodes that a text skeleton shows as anchors, None for the
                default, or "stored" to keep the ratio of the document

        Returns:
            SkeletonResponse with the skeleton and the token counts
        """
        is_code = file_path and self._is_code_file(file_path)

        if is_code:
            code_compressor = self._load_code_compressor()

            if code_compressor:
                logger.info("ingesting_code_file: %s (path=%s)", file_id, file_path)

                loop = asyncio.get_running_loop()
                stats = await loop.run_in_executor(
                    self._executor,
                    lambda: code_compressor.ingest_code_file(
                        code=text,
                        file_id=file_id,
                        filepath=file_path,
                        metadata=metadata,
                    ),
                )

                # The text compressor can hold a previous version that was sent as text or restored
                # from disk.
                self._forget_text_document(file_id)
                self._code_file_ids.add(file_id)

                return self._convert_code_stats_to_skeleton(stats, file_id)
            else:
                logger.warning(
                    f"Using the text compressor for {file_path} "
                    f"(code model unavailable: {self._code_model_error})"
                )

        logger.info("ingesting_text_file: %s (path=%s)", file_id, file_path)
        skeleton = await self._text_compressor.ingest_file_async(
            text,
            file_id,
            metadata,
            chunking_strategy=chunking_strategy,
            skeleton_ratio=skeleton_ratio,
        )
        self._forget_code_document(file_id)
        return skeleton

    def _convert_code_stats_to_skeleton(self, stats: dict, file_id: str, *, exclude_node_ids=None):
        """Build a SkeletonResponse from the chunks and statistics of a code file."""
        from .semantic_compressor import SkeletonResponse

        skeleton_lines = [f"## Code Structure: {file_id}", ""]

        node_map: dict[str, str] = {}

        if self._code_compressor and file_id in self._code_compressor.graphs:
            graph = self._code_compressor.graphs[file_id]

            imports = []
            classes = []
            functions = []
            blocks = []

            for node_id in graph.nodes():
                if exclude_node_ids and node_id in exclude_node_ids:
                    continue
                if node_id in self._code_compressor.chunks:
                    chunk = self._code_compressor.chunks[node_id]
                    if hasattr(chunk, "name") and chunk.name:
                        desc = f"{chunk.chunk_type}: {chunk.name}"
                    else:
                        desc = chunk.chunk_type
                    node_map[node_id] = desc[:50]

                    if chunk.chunk_type == "import":
                        imports.append(chunk)
                    elif chunk.chunk_type == "class":
                        classes.append(chunk)
                    elif chunk.chunk_type == "function":
                        functions.append(chunk)
                    else:
                        blocks.append(chunk)

            if imports:
                skeleton_lines.append("### Imports")
                for imp in imports:
                    skeleton_lines.append(f"- {imp.name}")
                skeleton_lines.append("")

            if classes:
                skeleton_lines.append("### Classes")
                for cls in classes:
                    doc = f": {_excerpt(cls.docstring, 50)}" if cls.docstring else ""
                    skeleton_lines.append(f"- `{cls.name}` (L{cls.start_line}-{cls.end_line}){doc}")
                skeleton_lines.append("")

            if functions:
                skeleton_lines.append("### Functions")
                for func in functions:
                    doc = f": {_excerpt(func.docstring, 50)}" if func.docstring else ""
                    skeleton_lines.append(
                        f"- `{func.name}` (L{func.start_line}-{func.end_line}){doc}"
                    )
                skeleton_lines.append("")

            if blocks:
                skeleton_lines.append(f"### Code Blocks: {len(blocks)}")

        skeleton_text = "\n".join(skeleton_lines)
        # Both counts are numbers of words, as an approximation of the tokens.
        skeleton_tokens = len(skeleton_text.split())
        total_tokens = self._code_compressor.count_words(file_id) if self._code_compressor else 0

        return SkeletonResponse(
            file_id=file_id,
            total_nodes=stats.get("total_chunks", 0),
            total_tokens=total_tokens,
            skeleton_tokens=skeleton_tokens,
            compression_ratio=total_tokens / max(skeleton_tokens, 1),
            skeleton_text=skeleton_text,
            node_map=node_map,
        )

    def _generate_skeleton(self, file_id: str, *, exclude_node_ids=None, **kwargs):
        """Return the skeleton of a document from the compressor that holds it."""
        if file_id in self._code_file_ids and self._code_compressor:
            return self._generate_code_skeleton(file_id, exclude_node_ids=exclude_node_ids)
        if exclude_node_ids:
            kwargs["exclude_node_ids"] = exclude_node_ids
        return self._text_compressor._generate_skeleton(file_id, **kwargs)

    def _generate_code_skeleton(self, file_id: str, *, exclude_node_ids=None):
        """Return the skeleton of a code file."""
        if not self._code_compressor or file_id not in self._code_compressor.graphs:
            raise ValueError(f"Code file {file_id} not found")

        nodes = self._code_compressor.graphs[file_id].nodes()
        count = sum(
            1
            for n in nodes
            if n.startswith(f"{file_id}::") and not (exclude_node_ids and n in exclude_node_ids)
        )
        return self._convert_code_stats_to_skeleton(
            {"total_chunks": count}, file_id, exclude_node_ids=exclude_node_ids
        )

    def modulate_region(
        self,
        node_ids: list[str],
        fidelity: FidelityLevel = FidelityLevel.STRUCTURE,
    ) -> str:
        """Return the nodes at the given fidelity, text nodes first."""
        text_nodes = []
        code_nodes = []

        for node_id in node_ids:
            if node_id in self._text_compressor.chunks:
                text_nodes.append(node_id)
            elif self._code_compressor and node_id in self._code_compressor.chunks:
                code_nodes.append(node_id)

        results = []

        if text_nodes:
            results.append(self._text_compressor.modulate_region(text_nodes, fidelity))

        if code_nodes:
            results.append(self._modulate_code_region(code_nodes, fidelity))

        return "\n\n".join(results)

    def _modulate_code_region(
        self,
        node_ids: list[str],
        fidelity: FidelityLevel,
    ) -> str:
        """Return code nodes as Markdown.

        - RAW: complete code with docstring and line numbers
        - DETAILED: docstring and the first five lines of code
        - STRUCTURE: name, type, line numbers and the start of the docstring
        - ABSTRACT, OUTLINE: name and type
        """
        if not self._code_compressor:
            return "Error: The code compressor is not available."

        output_lines = []

        for node_id in node_ids:
            if node_id not in self._code_compressor.chunks:
                continue

            chunk = self._code_compressor.chunks[node_id]

            if fidelity == FidelityLevel.RAW:
                output_lines.append(f"### {chunk.name} ({chunk.chunk_type})")
                if chunk.docstring:
                    output_lines.append(f"Docstring: {chunk.docstring}")
                output_lines.append(f"Lines: {chunk.start_line}-{chunk.end_line}")
                output_lines.append("```")
                output_lines.append(chunk.code)
                output_lines.append("```")
            elif fidelity == FidelityLevel.STRUCTURE:
                output_lines.append(
                    f"- `{chunk.name}` ({chunk.chunk_type}, L{chunk.start_line}-{chunk.end_line})"
                )
                if chunk.docstring:
                    output_lines.append(f"  Doc: {_excerpt(chunk.docstring, 100)}")
            elif fidelity == FidelityLevel.DETAILED:
                output_lines.append(f"### {chunk.name} ({chunk.chunk_type})")
                if chunk.docstring:
                    output_lines.append(f"Doc: {chunk.docstring}")
                code_lines = chunk.code.split("\n")[:5]
                output_lines.append("```")
                output_lines.append("\n".join(code_lines))
                if len(chunk.code.split("\n")) > 5:
                    output_lines.append("...")
                output_lines.append("```")
            else:
                output_lines.append(f"- {chunk.name} ({chunk.chunk_type})")

            output_lines.append("")

        return "\n".join(output_lines)

    def search_semantic(
        self,
        query: str,
        file_id: str | None = None,
        top_k: int = 5,
    ) -> list[str]:
        """Return the IDs of the most relevant nodes, best first."""
        return [node_id for node_id, _ in self.search_semantic_with_scores(query, file_id, top_k)]

    def search_semantic_with_scores(
        self,
        query: str,
        file_id: str | None = None,
        top_k: int = 5,
        file_filter: Callable[[str], bool] | None = None,
    ) -> list[tuple[str, float]]:
        """Search the nodes of all documents or of one document.

        Text and code nodes are each compared with a query vector of the model that embedded them.

        Args:
            query: Search query
            file_id: Document to search (default: all documents)
            top_k: Number of results to return
            file_filter: Function that returns whether a document may be ranked

        Returns:
            List of (node_id, score), best first
        """
        ranked, _ = self.search_semantic_with_scores_typed(query, file_id, top_k, file_filter)
        return ranked

    def _rank_text_and_code(
        self,
        query: str,
        file_id: str | None,
        top_k: int,
        file_filter: Callable[[str], bool] | None,
    ) -> list[tuple[str, float]]:
        """Rank text and code nodes by similarity, each with a query vector of its own model."""
        self._text_compressor.refresh_vectors(file_id, file_filter)
        candidates: list[tuple[str, float]] = []
        compressors: tuple[SemanticCompressor | CodeSemanticCompressor | None, ...] = (
            self._text_compressor,
            self._code_compressor,
        )
        for compressor in compressors:
            if compressor is None:
                continue
            # The nodes are copied first, because ingest and deletion may run on another thread.
            chunks: Mapping[str, SemanticNode | CodeChunk] = compressor.chunks
            nodes = [
                (node_id, node.embedding)
                for node_id, node in list(chunks.items())
                if (not file_id or extract_file_id_from_node(node_id) == file_id)
                and (file_filter is None or file_filter(extract_file_id_from_node(node_id)))
                and node.embedding is not None
            ]
            if not nodes:
                continue
            query_vector = compressor.model.encode([query])[0]
            # Batches limit the memory that cosine_similarity needs for a large store.
            batch_size = 512
            for start in range(0, len(nodes), batch_size):
                ids, vectors = zip(*nodes[start : start + batch_size], strict=True)
                scores = cosine_similarity([query_vector], vectors)[0]
                candidates.extend(
                    (node_id, float(score)) for node_id, score in zip(ids, scores, strict=True)
                )

        candidates.sort(key=lambda x: x[1], reverse=True)

        return candidates[:top_k]

    def search_semantic_with_scores_typed(
        self,
        query: str,
        file_id: str | None = None,
        top_k: int = 5,
        file_filter: Callable[[str], bool] | None = None,
    ) -> tuple[list[tuple[str, float]], str]:
        """Return the ranked nodes and the type of their score.

        Text documents use the configured ranking method. Code nodes have vectors of another model,
        so a store that holds both is ranked by cosine similarity.
        """
        if self._code_compressor is None or not self._code_compressor.chunks:
            return self._text_compressor.search_semantic_with_scores_typed(
                query, file_id, top_k, file_filter
            )
        return self._rank_text_and_code(query, file_id, top_k, file_filter), "cosine"

    def _generate_summary(self, text: str, max_length: int = 100) -> str:
        """Summarize text with the text compressor."""
        return self._text_compressor._generate_summary(text, max_length)

    def get_stats(self, file_id: str | None = None) -> dict:
        """Return the statistics of one document or of all documents."""
        if file_id:
            if file_id in self._code_file_ids and self._code_compressor:
                return self._get_code_stats(file_id)
            return self._text_compressor.get_stats(file_id)

        text_stats = self._text_compressor.get_stats()

        result = {
            "total_documents": text_stats.get("total_documents", 0),
            "total_nodes": text_stats.get("total_nodes", 0),
            "total_tokens": text_stats.get("total_tokens", 0),
            "text_documents": text_stats.get("total_documents", 0),
            "code_documents": len(self._code_file_ids),
            "code_model_available": self._code_model_available,
        }

        if self._code_compressor:
            result["code_documents"] = len(self._code_file_ids)
            result["total_documents"] += len(self._code_file_ids)
            for fid in self._code_file_ids:
                if fid in self._code_compressor.graphs:
                    result["total_nodes"] += len(
                        [
                            n
                            for n in self._code_compressor.graphs[fid].nodes()
                            if n.startswith(f"{fid}::")
                        ]
                    )

        return result

    def _get_code_stats(self, file_id: str) -> dict:
        """Return the statistics of a code file."""
        if not self._code_compressor or file_id not in self._code_compressor.graphs:
            raise ValueError(f"Code file {file_id} not found")

        graph = self._code_compressor.graphs[file_id]
        nodes = [nid for nid in graph.nodes() if nid.startswith(f"{file_id}::")]

        total_lines = 0
        chunk_types: dict[str, int] = {}

        for nid in nodes:
            if nid in self._code_compressor.chunks:
                chunk = self._code_compressor.chunks[nid]
                total_lines += chunk.end_line - chunk.start_line
                chunk_types[chunk.chunk_type] = chunk_types.get(chunk.chunk_type, 0) + 1

        return {
            "file_id": file_id,
            "type": "code",
            "total_nodes": len(nodes),
            "total_edges": graph.number_of_edges(),
            "total_lines": total_lines,
            "chunk_types": chunk_types,
            "language": self._code_compressor.file_metadata.get(file_id, {}).get(
                "language", "unknown"
            ),
            "metadata": self._code_compressor.file_metadata.get(file_id, {}),
        }

    def delete_document(self, file_id: str) -> bool:
        """Delete a document from both compressors and return whether it was found."""
        deleted = False
        if file_id in self._text_compressor.graphs:
            self._forget_text_document(file_id)
            deleted = True
        if self._code_compressor and file_id in self._code_compressor.graphs:
            self._forget_code_document(file_id)
            deleted = True
        return deleted

    def cleanup(self):
        """Shut down the thread pool without waiting for running tasks."""
        self._executor.shutdown(wait=False)
