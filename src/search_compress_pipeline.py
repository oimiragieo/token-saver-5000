"""Search for the files that match a query, then compress only those files.

The result compares this approach with reading and with compressing every file.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from pathlib import Path

from .tensor_grep_integration import code_search
from .tensor_grep_integration import is_available as tg_available
from .cli_benchmark.compressor import compress_text


@dataclass
class SearchCompressResult:
    """Matched files, token counts and savings of one search.

    The token counts are estimates. The result does not contain the compressed text.
    """

    query: str
    # Search
    files_scanned: int = 0
    files_matched: int = 0
    search_method: str = "glob_fallback"
    matched_files: list[str] = field(default_factory=list)
    # Compression of the matched files
    total_original_tokens: int = 0
    total_compressed_tokens: int = 0
    compression_ratio: float = 0.0
    document_savings_pct: float = 0.0
    # All files of the directory, for comparison
    naive_all_tokens: int = 0
    naive_compressed_tokens: int = 0
    # Result of this pipeline compared with all files
    search_compress_tokens: int = 0
    search_vs_naive_savings_pct: float = 0.0
    search_vs_compress_all_savings_pct: float = 0.0
    dead_files_excluded: int = 0
    structural_summary_used: bool = False
    # Completed steps
    stages: list[str] = field(default_factory=list)


def _source_files(directory: str, patterns: list[str] | None = None) -> list[str]:
    """Return the sorted paths of the files in a directory that match a pattern.

    The default patterns are ``*.py``, ``*.js``, ``*.ts``, ``*.go`` and ``*.rs``.
    """
    if patterns is None:
        patterns = ["*.py", "*.js", "*.ts", "*.go", "*.rs"]
    return sorted(
        path
        for pattern in patterns
        for path in glob.glob(os.path.join(directory, "**", pattern), recursive=True)
    )


def _glob_search(
    query: str,
    directory: str,
    extensions: list[str] | None = None,
) -> list[str]:
    """Search file contents for the query terms when tensor-grep is not installed.

    Args:
        query: Words to search for, separated by spaces. Case is ignored.
        directory: Directory to search, including its subdirectories.
        extensions: Glob patterns of the files to search (default: see ``_source_files``).

    Returns:
        Paths of the files that contain at least one of the words.
    """
    query_terms = query.lower().split()
    matched: list[str] = []
    for fpath in _source_files(directory, extensions):
        try:
            content = Path(fpath).read_text(encoding="utf-8", errors="replace").lower()
            if any(term in content for term in query_terms):
                matched.append(fpath)
        except OSError:
            continue
    return matched


def _count_tokens(text: str) -> int:
    """Estimate the number of tokens as one per four characters."""
    return len(text) // 4


def search_then_compress(
    directory: str,
    query: str,
    max_files: int = 20,
    refine: bool = True,
    exclude_dead_code: bool = False,
    use_structural_summary: bool = False,
) -> SearchCompressResult:
    """Search a directory and compress the files that match.

    All source files are also read and compressed to measure how much the search saves. Without a
    source file in the directory, the result is empty.

    Args:
        directory: Directory with the source files.
        query: Words to search for. A file matches if it contains at least one of them.
        max_files: Maximum number of matched files to compress.
        refine: Whether to remove low-information tokens after compression.
        exclude_dead_code: If True, skip matched files that no other matched file imports.
        use_structural_summary: If True, reduce each file to its imports and signatures instead of
            compressing it.
    """
    result = SearchCompressResult(query=query)
    directory = str(Path(directory).resolve())

    all_files = _source_files(directory)
    result.files_scanned = len(all_files)
    result.stages.append("scan")

    if not all_files:
        return result

    if tg_available():
        search_result = code_search(query, directory, use_index=False)
        if search_result.available and search_result.matches:
            # Keep the order of tensor-grep, because only the first max_files paths are used.
            matched_paths = list(
                dict.fromkeys(m["file"] for m in search_result.matches if m.get("file"))
            )
            # tensor-grep returns absolute paths or paths relative to the working directory or to
            # the searched directory.
            resolved = []
            for p in matched_paths:
                if os.path.isabs(p):
                    resolved.append(p)
                elif os.path.exists(p):
                    resolved.append(str(Path(p).resolve()))
                elif os.path.exists(os.path.join(directory, p)):
                    resolved.append(str(Path(os.path.join(directory, p)).resolve()))
                else:
                    resolved.append(str(Path(p).resolve()))
            matched_paths = resolved
            result.matched_files = sorted(matched_paths[:max_files])
            result.search_method = "tensor_grep"
            result.stages.append("tensor_grep_search")
        else:
            result.matched_files = sorted(_glob_search(query, directory)[:max_files])
            result.search_method = "glob_fallback"
            result.stages.append("glob_search")
    else:
        result.matched_files = sorted(_glob_search(query, directory)[:max_files])
        result.search_method = "glob_fallback"
        result.stages.append("glob_search")

    result.files_matched = len(result.matched_files)

    if exclude_dead_code and result.matched_files:
        from .dead_code_detector import detect_dead_files

        dead_report = detect_dead_files(directory, files=result.matched_files)
        if dead_report.dead_files:
            live_set = set(dead_report.live_files)
            result.matched_files = [f for f in result.matched_files if f in live_set]
            result.dead_files_excluded = dead_report.dead_file_count
            result.stages.append("dead_code_exclusion")

    all_content = ""
    for fpath in all_files:
        try:
            all_content += Path(fpath).read_text(encoding="utf-8", errors="replace") + "\n"
        except OSError:
            continue
    result.naive_all_tokens = _count_tokens(all_content)
    result.stages.append("read_all")

    try:
        all_compressed = compress_text(all_content, refine=refine)
        result.naive_compressed_tokens = all_compressed.compressed_tokens
    except Exception:
        result.naive_compressed_tokens = result.naive_all_tokens
    result.stages.append("compress_all")

    if result.matched_files:
        matched_content = ""
        for fpath in result.matched_files:
            try:
                matched_content += Path(fpath).read_text(encoding="utf-8", errors="replace") + "\n"
            except OSError:
                continue

        result.total_original_tokens = _count_tokens(matched_content)

        if use_structural_summary and result.matched_files:
            from .structural_summary import generate_structural_summary

            summaries = []
            for fpath in result.matched_files:
                try:
                    content = Path(fpath).read_text(encoding="utf-8", errors="replace")
                    summary = generate_structural_summary(content, fpath)
                    summaries.append(summary.summary_text)
                except OSError:
                    continue
            combined = "\n\n".join(summaries)
            result.total_compressed_tokens = _count_tokens(combined)
            result.search_compress_tokens = result.total_compressed_tokens
            result.structural_summary_used = True
            result.stages.append("structural_summary")
        else:
            try:
                matched_compressed = compress_text(matched_content, refine=refine)
                result.total_compressed_tokens = matched_compressed.compressed_tokens
                result.search_compress_tokens = matched_compressed.compressed_tokens
            except Exception:
                result.total_compressed_tokens = result.total_original_tokens
                result.search_compress_tokens = result.total_original_tokens

            result.stages.append("compress_matched")

    if result.total_original_tokens > 0:
        result.compression_ratio = round(
            result.total_original_tokens / max(1, result.total_compressed_tokens), 1
        )
        result.document_savings_pct = round(
            (result.total_original_tokens - result.total_compressed_tokens)
            / result.total_original_tokens
            * 100,
            1,
        )

    if result.naive_all_tokens > 0:
        result.search_vs_naive_savings_pct = round(
            (result.naive_all_tokens - result.search_compress_tokens)
            / result.naive_all_tokens
            * 100,
            1,
        )

    if result.naive_compressed_tokens > 0:
        result.search_vs_compress_all_savings_pct = round(
            (result.naive_compressed_tokens - result.search_compress_tokens)
            / result.naive_compressed_tokens
            * 100,
            1,
        )

    result.stages.append("report")
    return result
