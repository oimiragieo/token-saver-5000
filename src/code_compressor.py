"""Semantic compression of source code.

Python is split into functions and classes with the ``ast`` module, JavaScript and TypeScript with
regular expressions. Other languages are split into blocks of lines. The graph of a file connects
its chunks by calls, by membership in a class and by semantic similarity.
"""

import ast
import logging
import os
import re
from dataclasses import dataclass
from typing import Any
from enum import Enum

import numpy as np
import networkx as nx

from .embeddings import EmbeddingManager
from .env_settings import env_int
from .node_identity import drop_document_chunks, extract_file_id_from_node
from .pagerank_numpy import compute_pagerank
from .similarity import build_similarity_edges, cosine_similarity

logger = logging.getLogger(__name__)

_PYTHON_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

# Limits that bound the memory of the similarity graph. semantic_compressor reads the same
# environment variables. They are not imported from there, because that would load the embedding
# packages.
_SIMILARITY_BLOCK_SIZE: int = env_int("SIMILARITY_BLOCK_SIZE", 256)
_MAX_GRAPH_CHUNKS: int = env_int("MAX_GRAPH_CHUNKS", 2500)


def _definition_source(
    code: str, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
) -> tuple[str, int]:
    """Return the source of a function or class with its decorators, and its first line."""
    source = ast.get_source_segment(code, node) or ""
    if not node.decorator_list:
        return source, node.lineno
    first_line = min(decorator.lineno for decorator in node.decorator_list)
    # Unlike splitlines(), Python does not count a form feed as the end of a line.
    decorators = code.split("\n")[first_line - 1 : node.lineno - 1]
    return "\n".join([line.strip() for line in decorators] + [source]), first_line


def _signature(code: str) -> str:
    """Return the declaration of a function without its decorators and body."""
    try:
        node = ast.parse(code).body[0]
    except (SyntaxError, IndexError, RecursionError, MemoryError, ValueError):
        node = None
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        node.decorator_list = []
        node.body = [ast.Pass()]
        return ast.unparse(node).rsplit("\n", 1)[0]
    return code.split("{")[0].strip() if "{" in code else code.split("\n")[0]


def _remaining_blocks(code: str, covered: set[int], file_id: str) -> list["CodeChunk"]:
    """Return the lines that no other chunk contains, one chunk for each run of lines."""
    lines = code.split("\n")
    blocks: list[CodeChunk] = []
    run: list[int] = []
    for number in range(1, len(lines) + 2):
        if number <= len(lines) and number not in covered:
            if run or lines[number - 1].strip():
                run.append(number)
            continue
        while run and not lines[run[-1] - 1].strip():
            run.pop()
        if run:
            blocks.append(
                CodeChunk(
                    chunk_id=f"{file_id}::block_L{run[0]}",
                    chunk_type="block",
                    code="\n".join(lines[run[0] - 1 : run[-1]]),
                    name=f"block_L{run[0]}",
                    docstring=None,
                    start_line=run[0],
                    end_line=run[-1],
                    dependencies=[],
                )
            )
        run = []
    return blocks


def _with_unique_ids(chunks: list["CodeChunk"]) -> list["CodeChunk"]:
    """Number the definitions that share a name, such as the getter and setter of a property."""
    seen: dict[str, int] = {}
    for chunk in chunks:
        seen[chunk.chunk_id] = seen.get(chunk.chunk_id, 0) + 1
        if seen[chunk.chunk_id] > 1:
            chunk.chunk_id = f"{chunk.chunk_id}#{seen[chunk.chunk_id]}"
    return chunks


def _ast_qualname(node: ast.AST) -> str:
    """Return the dotted name of a node, such as ``A.foo`` or ``deco.wrapper``.

    The name follows the ``_tsk_parent`` chain through every enclosing class and function. Chunk
    IDs need it, because several classes or functions in a file can define the same inner name.
    """
    parts = [getattr(node, "name", "<anon>")]
    parent = getattr(node, "_tsk_parent", None)
    while isinstance(parent, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        parts.append(parent.name)
        parent = getattr(parent, "_tsk_parent", None)
    return ".".join(reversed(parts))


class CodeLanguage(Enum):
    """Programming languages that the file extension identifies."""

    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    JAVA = "java"
    CPP = "cpp"
    GO = "go"
    RUST = "rust"
    UNKNOWN = "unknown"


@dataclass
class CodeChunk:
    """One unit of a source file, such as a function or a class."""

    chunk_id: str
    chunk_type: str  # "function", "class", "import" or "block"
    code: str
    name: str
    docstring: str | None
    start_line: int
    end_line: int
    dependencies: list[str]  # Called names, method names of a class, or imported modules
    embedding: np.ndarray | None = None
    importance: float = 0.0


class CodeSemanticCompressor:
    """Semantic compressor for source code.

    Chunks are functions and classes instead of paragraphs. The graph contains dependencies in
    addition to semantic similarity.
    """

    def __init__(
        self,
        model_name: str = "microsoft/codebert-base",
        similarity_threshold: float = 0.70,
    ):
        """Create a compressor and load the embedding model.

        Args:
            model_name: Embedding model for code
            similarity_threshold: Minimum similarity for semantic edges
        """
        # EmbeddingManager shares loaded models. Without sentence-transformers the adapter uses
        # the ONNX or TF-IDF embeddings of the manager.
        from .embeddings import _EmbeddingManagerAdapter

        embedding_manager = EmbeddingManager()
        self.model: Any
        try:
            self.model = embedding_manager.get_code_embedder(model_name)
        except (ImportError, TypeError):
            self.model = _EmbeddingManagerAdapter(embedding_manager)
        self.similarity_threshold = similarity_threshold

        self.chunks: dict[str, CodeChunk] = {}
        self.graphs: dict[str, nx.DiGraph] = {}
        self.file_metadata: dict[str, dict] = {}

    def detect_language(self, filepath: str) -> CodeLanguage:
        """Detect the programming language from the file extension."""
        ext_map = {
            ".py": CodeLanguage.PYTHON,
            ".pyw": CodeLanguage.PYTHON,
            ".js": CodeLanguage.JAVASCRIPT,
            ".jsx": CodeLanguage.JAVASCRIPT,
            ".mjs": CodeLanguage.JAVASCRIPT,
            ".cjs": CodeLanguage.JAVASCRIPT,
            ".ts": CodeLanguage.TYPESCRIPT,
            ".tsx": CodeLanguage.TYPESCRIPT,
            ".mts": CodeLanguage.TYPESCRIPT,
            ".cts": CodeLanguage.TYPESCRIPT,
            ".java": CodeLanguage.JAVA,
            ".cpp": CodeLanguage.CPP,
            ".cc": CodeLanguage.CPP,
            ".cxx": CodeLanguage.CPP,
            ".h": CodeLanguage.CPP,
            ".hpp": CodeLanguage.CPP,
            ".go": CodeLanguage.GO,
            ".rs": CodeLanguage.RUST,
        }

        return ext_map.get(os.path.splitext(filepath)[1].lower(), CodeLanguage.UNKNOWN)

    def chunk_python_code(self, code: str, file_id: str) -> list[CodeChunk]:
        """Split Python code into chunks with the ``ast`` module.

        The chunks are the import statements (as one chunk), every function, method and class, and
        the lines between them. Code that cannot be parsed is split by lines.
        """
        chunks = []

        try:
            tree = ast.parse(code)
        except (SyntaxError, RecursionError, MemoryError, ValueError) as exc:
            # Deeply nested code can raise RecursionError or MemoryError in the parser, and null
            # bytes raise ValueError. Such input must not stop the server.
            logger.warning(
                f"Cannot parse {file_id} as Python ({type(exc).__name__}). "
                "The file is split by lines."
            )
            return self._chunk_by_lines(code, file_id)

        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    imports.append(f"{module}.{alias.name}")

        covered: set[int] = set()
        for node in tree.body:
            if isinstance(node, _PYTHON_DEFINITIONS):
                first_line = _definition_source(code, node)[1]
                covered.update(range(first_line, (node.end_lineno or node.lineno) + 1))

        if imports:
            # Imports inside functions and classes are part of these chunks.
            import_lines: set[int] = set()
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    import_lines.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
            covered |= import_lines
            source_lines = code.split("\n")
            import_code = "\n".join(source_lines[number - 1] for number in sorted(import_lines))
            chunks.append(
                CodeChunk(
                    chunk_id=f"{file_id}::imports",
                    chunk_type="import",
                    code=import_code,
                    name="imports",
                    docstring=None,
                    start_line=1,
                    end_line=max(1, len(import_code.split("\n"))),
                    dependencies=imports,
                )
            )

        # ast.walk also visits nested definitions. The parent links let _ast_qualname build a
        # unique chunk ID for each of them.
        for _parent in ast.walk(tree):
            for _child in ast.iter_child_nodes(_parent):
                _child._tsk_parent = _parent  # type: ignore[attr-defined]

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_code, first_line = _definition_source(code, node)
                _qualified_name = _ast_qualname(node)
                docstring = ast.get_docstring(node)

                deps = []
                for child in ast.walk(node):
                    if isinstance(child, ast.Call):
                        if isinstance(child.func, ast.Name):
                            deps.append(child.func.id)
                        elif isinstance(child.func, ast.Attribute):
                            deps.append(child.func.attr)

                chunks.append(
                    CodeChunk(
                        chunk_id=f"{file_id}::{_qualified_name}",
                        chunk_type="function",
                        code=func_code,
                        name=node.name,
                        docstring=docstring,
                        start_line=first_line,
                        end_line=node.end_lineno or node.lineno,
                        dependencies=deps,
                    )
                )

            elif isinstance(node, ast.ClassDef):
                class_code, first_line = _definition_source(code, node)
                docstring = ast.get_docstring(node)

                _qualified_class_name = _ast_qualname(node)

                methods = [
                    n.name
                    for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]

                chunks.append(
                    CodeChunk(
                        chunk_id=f"{file_id}::{_qualified_class_name}",
                        chunk_type="class",
                        code=class_code,
                        name=node.name,
                        docstring=docstring,
                        start_line=first_line,
                        end_line=node.end_lineno or node.lineno,
                        dependencies=methods,
                    )
                )

        return _with_unique_ids(chunks + _remaining_blocks(code, covered, file_id))

    def chunk_javascript_code(self, code: str, file_id: str) -> list[CodeChunk]:
        """Split JavaScript or TypeScript code into chunks with regular expressions.

        The chunks are the import statements (as one chunk), the outermost functions and the
        lines between them. A class is part of these lines.
        """
        chunks = []
        covered: set[int] = set()

        import_pattern = r'(?:import|require)\s+.*?(?:from\s+[\'"](.+?)[\'"]|[\'"](.+?)[\'"])'
        imports = re.findall(import_pattern, code)

        if imports:
            for match in re.finditer(import_pattern, code):
                first = code.count("\n", 0, match.start())
                last = code.count("\n", 0, match.end())
                covered.update(range(first + 1, last + 2))
            source_lines = code.split("\n")
            import_lines = [source_lines[number - 1] for number in sorted(covered)]
            chunks.append(
                CodeChunk(
                    chunk_id=f"{file_id}::imports",
                    chunk_type="import",
                    code="\n".join(import_lines),
                    name="imports",
                    docstring=None,
                    start_line=1,
                    end_line=len(import_lines),
                    dependencies=[imp[0] or imp[1] for imp in imports],
                )
            )

        # The pattern matches a function up to its opening brace. The end is found by counting
        # braces, because a regular expression cannot match nested blocks.
        sig_pattern = (
            r"(?:function|const|let|var)\s+(\w+)\s*=?\s*"
            r"(?:\([^)]*\)|async\s*\([^)]*\))\s*(?:=>)?\s*\{"
        )
        jsdoc_pattern = re.compile(
            r"(/\*\*(?:[^*]|\*(?!/))*\*/)\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?$"
        )
        prefix_pattern = re.compile(r"(?:export\s+(?:default\s+)?)?(?:async\s+)?$")
        last_end = 0
        for match in re.finditer(sig_pattern, code, re.MULTILINE | re.DOTALL):
            if match.start() < last_end:
                continue  # The function is nested in the previous one.
            open_idx = match.end() - 1
            close_idx = self._find_matching_brace(code, open_idx)
            if close_idx is None:
                continue  # The source is incomplete.
            func_name = match.group(1)
            prefix = prefix_pattern.search(code, last_end, match.start())
            start = prefix.start() if prefix else match.start()
            full = code[start : close_idx + 1]
            # Only a comment directly before the declaration belongs to it.
            jsdoc_match = jsdoc_pattern.search(code, last_end, match.start())
            docstring = jsdoc_match.group(1) if jsdoc_match else None
            if jsdoc_match:
                comment_line = code.count("\n", 0, jsdoc_match.start()) + 1
                covered.update(
                    range(comment_line, comment_line + jsdoc_match.group(1).count("\n") + 1)
                )
            last_end = close_idx + 1

            first_line = code.count("\n", 0, start) + 1
            last_line = code.count("\n", 0, close_idx + 1) + 1
            covered.update(range(first_line, last_line + 1))
            chunks.append(
                CodeChunk(
                    chunk_id=f"{file_id}::{func_name}",
                    chunk_type="function",
                    code=full,
                    name=func_name,
                    docstring=docstring,
                    start_line=first_line,
                    end_line=last_line,
                    dependencies=[],
                )
            )

        return _with_unique_ids(chunks + _remaining_blocks(code, covered, file_id))

    # A "/" after one of these keywords starts a regular expression, not a division.
    _REGEX_PRECEDING_KEYWORDS = frozenset(
        {
            "return",
            "typeof",
            "instanceof",
            "in",
            "of",
            "new",
            "delete",
            "void",
            "do",
            "else",
            "yield",
            "await",
            "case",
            "throw",
        }
    )

    @staticmethod
    def _find_matching_brace(code: str, open_idx: int):
        """Return the index of the brace that closes the one at ``open_idx``, or None.

        Braces in strings, comments and regular expressions are skipped. A "/" counts as a
        division when the text before it looks like a value. A regular expression directly after
        ")", as in ``if (x) /[}]/``, is therefore read as a division, and a brace in it is counted.
        """
        depth = 0
        i = open_idx
        n = len(code)
        while i < n:
            ch = code[i]
            if ch in ('"', "'", "`"):
                quote = ch
                i += 1
                while i < n:
                    c = code[i]
                    if c == "\\":
                        i += 2
                        continue
                    if c == quote:
                        i += 1
                        break
                    i += 1
                continue
            if ch == "/" and i + 1 < n:
                nxt = code[i + 1]
                if nxt == "/":  # Line comment
                    nl = code.find("\n", i)
                    i = n if nl == -1 else nl
                    continue
                if nxt == "*":  # Block comment
                    end = code.find("*/", i + 2)
                    i = n if end == -1 else end + 2
                    continue
                # Regular expression or division: look at the previous visible character.
                j = i - 1
                while j >= 0 and code[j] in " \t\r\n":
                    j -= 1
                prev = code[j] if j >= 0 else ""
                is_value = prev.isalnum() or prev in ")]_$"
                if is_value and prev.isalnum():
                    k = j
                    while k >= 0 and (code[k].isalnum() or code[k] in "_$"):
                        k -= 1
                    if code[k + 1 : j + 1] in CodeSemanticCompressor._REGEX_PRECEDING_KEYWORDS:
                        is_value = False
                if not is_value:  # Skip to the end of the regular expression
                    i += 1
                    in_class = False
                    while i < n:
                        c = code[i]
                        if c == "\\":
                            i += 2
                            continue
                        if c == "[":
                            in_class = True
                        elif c == "]":
                            in_class = False
                        elif c == "/" and not in_class:
                            i += 1
                            break
                        elif c == "\n":
                            break  # Not terminated
                        i += 1
                    continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
            i += 1
        return None

    def count_words(self, file_id: str) -> int:
        """Return the number of words of a file. Nested definitions count once."""
        graph = self.graphs.get(file_id)
        chunks = [self.chunks[cid] for cid in graph.nodes() if cid in self.chunks] if graph else []
        words = sum(len(c.code.split()) for c in chunks if c.chunk_type == "import")
        last_line = 0
        others = [c for c in chunks if c.chunk_type != "import"]
        for chunk in sorted(others, key=lambda c: (c.start_line, -c.end_line)):
            if chunk.end_line > last_line:
                words += len(chunk.code.split())
                last_line = chunk.end_line
        return words

    def _chunk_by_lines(
        self, code: str, file_id: str, lines_per_chunk: int = 50
    ) -> list[CodeChunk]:
        """Split code into blocks of lines, for languages without a parser and for invalid code."""
        lines = code.split("\n")
        chunks = []

        for i in range(0, len(lines), lines_per_chunk):
            chunk_lines = lines[i : i + lines_per_chunk]
            chunk_code = "\n".join(chunk_lines)

            chunks.append(
                CodeChunk(
                    chunk_id=f"{file_id}::block_{i // lines_per_chunk}",
                    chunk_type="block",
                    code=chunk_code,
                    name=f"block_{i}",
                    docstring=None,
                    start_line=i + 1,
                    end_line=min(i + lines_per_chunk, len(lines)),
                    dependencies=[],
                )
            )

        return chunks

    @staticmethod
    def _build_dependency_edges(chunks: list[CodeChunk]) -> list[tuple[str, str]]:
        """Resolve the dependencies of all chunks into (src_chunk_id, dst_chunk_id) edges.

        A chunk is connected to every other chunk whose name equals one of its dependencies. The
        name index keeps the cost linear in the number of dependencies.
        """
        name_index: dict[str, list[str]] = {}
        for chunk in chunks:
            name_index.setdefault(chunk.name, []).append(chunk.chunk_id)

        edges: list[tuple[str, str]] = []
        seen: set = set()
        for chunk in chunks:
            for dep in chunk.dependencies:
                for other_id in name_index.get(dep, ()):
                    if other_id == chunk.chunk_id:
                        continue
                    edge = (chunk.chunk_id, other_id)
                    if edge not in seen:
                        seen.add(edge)
                        edges.append(edge)
        return edges

    @staticmethod
    def _build_similarity_edges(
        embeddings: np.ndarray,
        chunk_ids: list[str],
        similarity_threshold: float,
        block_size: int = _SIMILARITY_BLOCK_SIZE,
        max_chunks: int = _MAX_GRAPH_CHUNKS,
    ) -> list[tuple[str, str, float]]:
        """Return pairs of similar chunks.

        CodeBERT does not return unit vectors, so the embeddings are normalized first.
        """
        return build_similarity_edges(
            embeddings, chunk_ids, similarity_threshold, block_size, max_chunks, normalize=True
        )

    def ingest_code_file(
        self,
        code: str,
        file_id: str,
        filepath: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        """Split a source file into chunks and create its graph.

        Args:
            code: Source code
            file_id: Unique identifier of the document
            filepath: Path whose extension determines the language
            metadata: Metadata to store with the document

        Returns:
            Number of chunks by type and the size of the graph
        """
        logger.info(f"Ingesting code file: {file_id}")

        if filepath:
            language = self.detect_language(filepath)
        else:
            language = CodeLanguage.UNKNOWN

        logger.info(f"  Language: {language.value}")

        if language == CodeLanguage.PYTHON:
            chunks = self.chunk_python_code(code, file_id)
        elif language in [CodeLanguage.JAVASCRIPT, CodeLanguage.TYPESCRIPT]:
            chunks = self.chunk_javascript_code(code, file_id)
        else:
            chunks = self._chunk_by_lines(code, file_id)

        logger.info(f"  Created {len(chunks)} code chunks")

        logger.info("  Generating embeddings...")
        chunk_texts = []
        for chunk in chunks:
            text = chunk.code
            if chunk.docstring:
                text = f"{chunk.docstring}\n\n{text}"
            chunk_texts.append(text)

        embeddings = self.model.encode(chunk_texts, show_progress_bar=False)

        logger.info("  Building dependency graph...")
        graph = nx.DiGraph(source_bytes=len(code.encode("utf-8")))
        # Remove all chunks of the file first, so that deleted symbols disappear. This happens
        # after encoding, so that a failure keeps the previous state.
        drop_document_chunks(self.chunks, file_id)
        for i, chunk in enumerate(chunks):
            chunk.embedding = embeddings[i]
            self.chunks[chunk.chunk_id] = chunk

            graph.add_node(
                chunk.chunk_id,
                **{
                    "type": chunk.chunk_type,
                    "name": chunk.name,
                    "lines": chunk.end_line - chunk.start_line,
                },
            )

        for src_id, dst_id in self._build_dependency_edges(chunks):
            graph.add_edge(src_id, dst_id, type="dependency")

        # Similarity edges are limited to the first _MAX_GRAPH_CHUNKS chunks, because their number
        # grows with the square of the number of chunks.
        n_chunks = len(chunks)
        if n_chunks > 1:
            if n_chunks > _MAX_GRAPH_CHUNKS:
                logger.warning(
                    f"  Code file '{file_id}' has {n_chunks} chunks. Similarity edges are built "
                    f"for the first {_MAX_GRAPH_CHUNKS} chunks only (MAX_GRAPH_CHUNKS)."
                )
            edge_chunk_count = min(n_chunks, _MAX_GRAPH_CHUNKS)
            chunk_ids = [c.chunk_id for c in chunks]
            for src, dst, weight in self._build_similarity_edges(
                embeddings=embeddings,
                chunk_ids=chunk_ids,
                similarity_threshold=self.similarity_threshold,
                block_size=_SIMILARITY_BLOCK_SIZE,
                max_chunks=edge_chunk_count,
            ):
                graph.add_edge(src, dst, type="semantic", weight=weight)
                graph.add_edge(dst, src, type="semantic", weight=weight)

        logger.info("  Calculating importance scores...")
        if len(graph.nodes) > 0:
            undirected = graph.to_undirected()
            pagerank = compute_pagerank(undirected)

            for chunk_id, score in pagerank.items():
                if chunk_id in self.chunks:
                    self.chunks[chunk_id].importance = score

        self.graphs[file_id] = graph
        self.file_metadata[file_id] = metadata or {}

        total_lines = sum(c.end_line - c.start_line for c in chunks)

        stats = {
            "file_id": file_id,
            "language": language.value,
            "total_chunks": len(chunks),
            "total_lines": total_lines,
            "chunk_types": {
                "imports": sum(1 for c in chunks if c.chunk_type == "import"),
                "functions": sum(1 for c in chunks if c.chunk_type == "function"),
                "classes": sum(1 for c in chunks if c.chunk_type == "class"),
                "blocks": sum(1 for c in chunks if c.chunk_type == "block"),
            },
            "graph_nodes": graph.number_of_nodes(),
            "graph_edges": graph.number_of_edges(),
        }

        logger.info(f"  Parsed {len(chunks)} chunks:")
        logger.info(f"     Functions: {stats['chunk_types']['functions']}")
        logger.info(f"     Classes: {stats['chunk_types']['classes']}")
        logger.info(f"     Dependencies: {graph.number_of_edges()}")

        return stats

    def generate_code_skeleton(
        self,
        file_id: str,
        show_top_n: int | None = None,
        budget_tokens: int | None = None,
        query: str = "",
    ) -> str:
        """Return an overview of a source file.

        The overview lists the imports and the most important functions and classes with their
        signatures, the first line of their documentation and their line numbers.

        Args:
            file_id: Document identifier
            show_top_n: Number of chunks to show (default: a quarter of all chunks)
            budget_tokens: If set, return the code of the best chunks that fit into this budget
            query: Query whose words raise the score of a chunk when budget_tokens is set
        """
        graph = self.graphs.get(file_id)
        if not graph:
            raise ValueError(f"File {file_id} not found")

        if budget_tokens is not None:
            from .code_budget_knapsack import (
                CodeBlockItem,
                _score_block,
                _tokenize_terms,
                estimate_code_tokens,
                solve_knapsack_exact,
            )

            query_terms = _tokenize_terms(query) if query else set()
            file_chunks = [self.chunks[cid] for cid in graph.nodes() if cid in self.chunks]
            items = [
                CodeBlockItem(
                    block_id=chunk.chunk_id,
                    kind=chunk.chunk_type,
                    name=chunk.name,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    code=chunk.code,
                    token_cost=estimate_code_tokens(chunk.code),
                    importance_score=chunk.importance
                    + _score_block(chunk.code, chunk.name, chunk.chunk_type, None, query_terms),
                )
                for chunk in file_chunks
            ]
            return solve_knapsack_exact(items, budget_tokens).reconstructed_code

        ranked = [self.chunks[cid] for cid in graph.nodes() if cid.startswith(file_id)]
        ranked.sort(key=lambda chunk: chunk.importance, reverse=True)

        if show_top_n is None:
            show_top_n = max(1, len(ranked) // 4)

        skeleton_lines = []
        skeleton_lines.append(f"=== CODE SKELETON: {file_id} ===")
        skeleton_lines.append(f"Total chunks: {len(ranked)} | Showing: {show_top_n}")
        skeleton_lines.append("")

        import_chunks = [c for c in ranked if c.chunk_type == "import"]
        if import_chunks:
            skeleton_lines.append("[IMPORTS]")
            for chunk in import_chunks:
                skeleton_lines.append(f"   {', '.join(chunk.dependencies[:5])}")
                if len(chunk.dependencies) > 5:
                    skeleton_lines.append(f"   ... and {len(chunk.dependencies) - 5} more")
            skeleton_lines.append("")

        # Chunks are selected by importance and shown in source order, so that the overview keeps
        # the structure of the file.
        top_chunks = [c for c in ranked[:show_top_n] if c.chunk_type != "import"]
        # chunk_id makes the order unique when two chunks share the line and the name.
        top_chunks.sort(key=lambda c: (c.start_line, c.name, c.chunk_id))

        for chunk in top_chunks:
            if chunk.chunk_type == "function":
                signature = _signature(chunk.code)

                skeleton_lines.append(
                    f"[FUNCTION] {chunk.name} (importance: {chunk.importance:.3f})"
                )
                skeleton_lines.append(f"   Signature: {signature}")
                if chunk.docstring:
                    first_doc_line = chunk.docstring.strip().split("\n")[0].strip()
                    skeleton_lines.append(f"   Doc: {first_doc_line[:80]}...")
                skeleton_lines.append(f"   Lines: {chunk.start_line}-{chunk.end_line}")
                skeleton_lines.append("")

            elif chunk.chunk_type == "class":
                skeleton_lines.append(f"[CLASS] {chunk.name} (importance: {chunk.importance:.3f})")
                if chunk.docstring:
                    first_doc_line = chunk.docstring.strip().split("\n")[0].strip()
                    skeleton_lines.append(f"   Doc: {first_doc_line[:80]}...")
                skeleton_lines.append(f"   Methods: {', '.join(chunk.dependencies[:5])}")
                if len(chunk.dependencies) > 5:
                    skeleton_lines.append(f"   ... and {len(chunk.dependencies) - 5} more methods")
                skeleton_lines.append(f"   Lines: {chunk.start_line}-{chunk.end_line}")
                skeleton_lines.append("")

            else:
                skeleton_lines.append(f"[BLOCK] Lines: {chunk.start_line}-{chunk.end_line}")
                first_code_line = next((x for x in chunk.code.splitlines() if x.strip()), "")
                skeleton_lines.append(f"   {first_code_line.strip()[:80]}")
                skeleton_lines.append("")

        hidden_count = len(ranked) - len(top_chunks) - len(import_chunks)
        if hidden_count > 0:
            skeleton_lines.append(f"[HIDDEN] {hidden_count} additional chunks hidden")
            skeleton_lines.append("   Use search_code() or get_code_chunk() to retrieve them")

        return "\n".join(skeleton_lines)

    def search_code(
        self, query: str, file_id: str | None = None, top_k: int = 5
    ) -> list[tuple[str, float]]:
        """Search the chunks by semantic similarity.

        Args:
            query: Question or code to compare with the chunks
            file_id: Document to search (default: all documents)
            top_k: Number of results

        Returns:
            List of (chunk_id, similarity), most similar first
        """
        query_embedding = self.model.encode([query])[0]

        candidates = []
        for chunk_id, chunk in self.chunks.items():
            if file_id and extract_file_id_from_node(chunk_id) != file_id:
                continue

            similarity = cosine_similarity([query_embedding], [chunk.embedding])[0][0]

            candidates.append((chunk_id, float(similarity)))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    def get_code_chunk(self, chunk_id: str, include_context: bool = False) -> str:
        """Return the code of a chunk with its documentation and dependencies.

        Args:
            chunk_id: Chunk identifier
            include_context: Not used

        Returns:
            Text with the code, or a message if the chunk does not exist
        """
        chunk = self.chunks.get(chunk_id)
        if not chunk:
            return f"Chunk {chunk_id} not found"

        output = []
        output.append(f"=== {chunk.chunk_type.upper()}: {chunk.name} ===")
        output.append(f"Lines: {chunk.start_line}-{chunk.end_line}")

        if chunk.docstring:
            output.append("\nDocumentation:")
            output.append(chunk.docstring)

        output.append("\nCode:")
        output.append(chunk.code)

        if chunk.dependencies:
            output.append(f"\nDependencies: {', '.join(chunk.dependencies[:10])}")

        return "\n".join(output)
