"""Run the comparisons of the CLI benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .compressor import compress_text
from .corpus import CORPUS_DIR, CorpusEntry, build_prompt, load_all_corpus, load_corpus
from .project_scaffold import cleanup, create_vanilla, create_with_mcp
from .providers import is_available, run_prompt
from .results import BenchmarkReport, CLIResult, ComparisonResult

if TYPE_CHECKING:
    from ..search_compress_pipeline import SearchCompressResult


def run_benchmark(
    mode: str = "skill",
    sizes: list[str] | None = None,
    providers: list[str] | None = None,
    corpus_dir: Path = CORPUS_DIR,
    dry_run: bool = False,
    repeats: int = 1,
    model_claude: str | None = None,
    model_gemini: str | None = None,
    model_codex: str | None = None,
    model_opencode: str | None = None,
    verbose: bool = False,
) -> BenchmarkReport:
    """Compare the token use of CLI providers with and without compression.

    Args:
        mode: "skill", "mcp" or "both"
        sizes: Names of the corpus sizes (default: all)
        providers: Names of the providers (default: all). Unavailable providers are skipped
        corpus_dir: Directory of the corpus
        dry_run: If True, do not call the CLI programs
        repeats: Number of runs of each comparison
        model_claude: Model for Claude, or None for the default
        model_gemini: Model for Gemini, or None for the default
        model_codex: Model for Codex, or None for the default
        model_opencode: Model for OpenCode, or None for the default
        verbose: Print the progress
    """
    report = BenchmarkReport(
        metadata={
            "mode": mode,
            "dry_run": dry_run,
            "repeats": repeats,
            "model_claude": model_claude,
            "model_gemini": model_gemini,
            "model_codex": model_codex,
            "model_opencode": model_opencode,
        }
    )

    if sizes is None or sizes == ["all"]:
        entries = load_all_corpus(corpus_dir)
    else:
        entries = [load_corpus(s, corpus_dir) for s in sizes]

    if providers is None or providers == ["all"]:
        providers = ["claude", "gemini", "codex", "opencode"]

    available = {p for p in providers if is_available(p) or dry_run}
    skipped = set(providers) - available
    if skipped and verbose:
        print(f"Skipping unavailable providers: {', '.join(skipped)}")

    for entry in entries:
        for provider in sorted(available):
            if provider == "claude":
                model = model_claude
            elif provider == "gemini":
                model = model_gemini
            elif provider == "opencode":
                model = model_opencode
            else:
                model = model_codex

            if mode in ("skill", "both"):
                for _ in range(repeats):
                    try:
                        result = _run_skill_comparison(
                            entry, provider, model, corpus_dir, dry_run, verbose
                        )
                        report.add(result)
                    except Exception as e:
                        if verbose:
                            print(f"    ERROR: {e}")
                        # A failed comparison is recorded with empty results.
                        report.add(
                            ComparisonResult(
                                corpus_name=entry.name,
                                provider=provider,
                                mode="skill",
                                baseline=CLIResult(provider=provider),
                                compressed=CLIResult(provider=provider),
                            )
                        )

            if mode in ("mcp", "both"):
                for _ in range(repeats):
                    try:
                        result = _run_mcp_comparison(
                            entry, provider, model, corpus_dir, dry_run, verbose
                        )
                        report.add(result)
                    except Exception as e:
                        if verbose:
                            print(f"    ERROR: {e}")
                        report.add(
                            ComparisonResult(
                                corpus_name=entry.name,
                                provider=provider,
                                mode="mcp",
                                baseline=CLIResult(provider=provider),
                                compressed=CLIResult(provider=provider),
                            )
                        )

    return report


def run_search_compress_benchmark(
    corpus_dir: Path,
    queries: list[str] | None = None,
    verbose: bool = False,
) -> list[SearchCompressResult]:
    """Measure the tokens of matching, compressed files for search queries on the code corpus.

    Each query is compared with two alternatives, all files without compression and all files
    with compression.

    Args:
        corpus_dir: Directory that contains corpus/code.
        queries: Search queries, or None for the default queries.
        verbose: Print the results of each query.

    Returns:
        One SearchCompressResult per query. Empty if the code corpus does not exist.
    """
    from ..search_compress_pipeline import search_then_compress

    code_dir = corpus_dir / "corpus" / "code"
    if not code_dir.exists():
        if verbose:
            print(f"Code corpus not found at {code_dir}")
        return []

    if queries is None:
        queries = [
            "authentication token JWT",
            "database connection pool",
            "rate limiting middleware API",
        ]

    results = []
    for query in queries:
        if verbose:
            print(f"  Query: {query!r}")
        result = search_then_compress(str(code_dir), query)
        results.append(result)
        if verbose:
            print(f"    Files: {result.files_scanned} scanned, {result.files_matched} matched")
            print(f"    All files: {result.naive_all_tokens:,} tokens")
            print(f"    All files, compressed: {result.naive_compressed_tokens:,} tokens")
            print(f"    Matching files, compressed: {result.search_compress_tokens:,} tokens")
            print(f"    Savings compared with all files: {result.search_vs_naive_savings_pct}%")
            print(
                "    Savings compared with all files, compressed: "
                f"{result.search_vs_compress_all_savings_pct}%"
            )

    return results


def _run_skill_comparison(
    entry: CorpusEntry,
    provider: str,
    model: str | None,
    corpus_dir: Path,
    dry_run: bool,
    verbose: bool,
) -> ComparisonResult:
    """Compare a prompt with the original text and a prompt with the compressed text."""
    if verbose:
        print(f"  [{provider}] Skill mode: {entry.name} ({entry.line_count} lines)")

    # A dry run skips the compression to avoid the cost of a subprocess.
    doc_original_tokens = 0
    doc_compressed_tokens = 0
    if dry_run:
        compressed_text_str = entry.content
        compression_ratio = 0.0
    else:
        if verbose:
            print(f"    Compressing {entry.name}...")
        compressed = compress_text(entry.content)
        compressed_text_str = compressed.compressed_text
        compression_ratio = compressed.compression_ratio
        doc_original_tokens = compressed.original_tokens
        doc_compressed_tokens = compressed.compressed_tokens
        if verbose:
            print(
                f"    Compression: {compressed.original_tokens} -> {compressed.compressed_tokens} tokens "
                f"({compression_ratio:.1f}x)"
            )

    raw_prompt = build_prompt(entry.content, corpus_dir)
    compressed_prompt = build_prompt(compressed_text_str, corpus_dir)

    if verbose:
        print(f"    Running with the original text ({len(raw_prompt)} characters)...")
    baseline = run_prompt(provider, raw_prompt, model=model, dry_run=dry_run)

    if verbose:
        print(f"    Running with the compressed text ({len(compressed_prompt)} characters)...")
    compressed_result = run_prompt(provider, compressed_prompt, model=model, dry_run=dry_run)

    return ComparisonResult(
        corpus_name=entry.name,
        provider=provider,
        mode="skill",
        baseline=baseline,
        compressed=compressed_result,
        compression_ratio=compression_ratio,
        document_original_tokens=doc_original_tokens,
        document_compressed_tokens=doc_compressed_tokens,
    )


def _run_mcp_comparison(
    entry: CorpusEntry,
    provider: str,
    model: str | None,
    corpus_dir: Path,
    dry_run: bool,
    verbose: bool,
) -> ComparisonResult:
    """Compare a project without Token Saver and a project with the Token Saver MCP server."""
    if verbose:
        print(f"  [{provider}] MCP mode: {entry.name} ({entry.line_count} lines)")

    prompt = build_prompt("Read corpus.txt and use its content.", corpus_dir)

    vanilla_dir = create_vanilla(entry.file_path, provider)
    mcp_dir = create_with_mcp(entry.file_path, provider)

    try:
        if verbose:
            print(f"    Project without Token Saver: {vanilla_dir}")
            print(f"    Project with Token Saver: {mcp_dir}")

        if verbose:
            print("    Running without Token Saver...")
        baseline = run_prompt(provider, prompt, model=model, cwd=vanilla_dir, dry_run=dry_run)

        if verbose:
            print("    Running with Token Saver...")
        compressed_result = run_prompt(provider, prompt, model=model, cwd=mcp_dir, dry_run=dry_run)

        return ComparisonResult(
            corpus_name=entry.name,
            provider=provider,
            mode="mcp",
            baseline=baseline,
            compressed=compressed_result,
        )
    finally:
        cleanup(vanilla_dir)
        cleanup(mcp_dir)
