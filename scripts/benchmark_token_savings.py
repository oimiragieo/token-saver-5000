#!/usr/bin/env python
"""Compare the token use of command-line assistants with and without compression.

Sends the same task with the complete and with the compressed context to each installed client
and records the token counts that the client reports. Every call is billed to the signed-in
account. ``--dry-run`` and ``--mode search_compress`` make no calls.

Usage:
    python scripts/benchmark_token_savings.py --dry-run
    python scripts/benchmark_token_savings.py --mode search_compress
    python scripts/benchmark_token_savings.py --mode skill --sizes small --providers claude
    python scripts/benchmark_token_savings.py --mode both --output results.json --verbose
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cli_benchmark.runner import run_benchmark, run_search_compress_benchmark


def _print_search_compress_table(results: list) -> str:
    """Return the results of ``run_search_compress_benchmark`` as a text table."""
    if not results:
        return "There are no results."

    header = (
        f"{'Query':<35} {'Scanned':>8} {'Matched':>8} {'Method':<14} "
        f"{'A: all':>10} {'B: short':>10} {'C: search':>10} "
        f"{'C vs. A':>10} {'C vs. B':>10}"
    )
    sep = "-" * len(header)
    rows = [sep, header, sep]
    for r in results:
        q = r.query[:33] + ".." if len(r.query) > 35 else r.query
        rows.append(
            f"{q:<35} {r.files_scanned:>8} {r.files_matched:>8} {r.search_method:<14} "
            f"{r.naive_all_tokens:>10,} {r.naive_compressed_tokens:>10,} "
            f"{r.search_compress_tokens:>10,} "
            f"{r.search_vs_naive_savings_pct:>9.1f}% "
            f"{r.search_vs_compress_all_savings_pct:>9.1f}%"
        )
    rows.append(sep)
    rows.append("")
    rows.append(
        "Tokens for A: all files, B: all files compressed, C: only matching files compressed. "
        "The last columns show the tokens that C saves."
    )
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare the token use of assistants with and without compression",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["skill", "mcp", "both", "search_compress"],
        default="skill",
        help=(
            "skill: compress the context before the call. mcp: let the client call the MCP server. "
            "both: run skill and mcp. search_compress: search and compress code without a client"
        ),
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        choices=["small", "medium", "large", "all"],
        default=["all"],
        help="Sizes of the sample documents (default: all)",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=["claude", "gemini", "codex", "opencode", "all"],
        default=["all"],
        help="Clients to call (default: all that are installed)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the results to this file as JSON",
    )
    parser.add_argument("--dry-run", action="store_true", help="Do not call the clients")
    parser.add_argument(
        "--repeats", type=int, default=1, help="Number of calls for each combination"
    )
    parser.add_argument("--model-claude", type=str, default=None, help="Model for Claude Code")
    parser.add_argument("--model-gemini", type=str, default=None, help="Model for Gemini CLI")
    parser.add_argument("--model-codex", type=str, default=None, help="Model for Codex CLI")
    parser.add_argument("--model-opencode", type=str, default=None, help="Model for OpenCode")
    parser.add_argument("--verbose", action="store_true", help="Print the progress")

    args = parser.parse_args()

    sizes = None if "all" in args.sizes else args.sizes
    providers = None if "all" in args.providers else args.providers

    if args.verbose:
        print("Token use benchmark")
        print(f"  Mode: {args.mode}")
        if args.mode != "search_compress":
            print(f"  Sizes: {sizes or 'all'}")
            print(f"  Providers: {providers or 'all'}")
            print(f"  Dry run: {args.dry_run}")
        print()

    if args.mode == "search_compress":
        corpus_dir = Path(__file__).resolve().parent.parent / "benchmarks"
        sc_results = run_search_compress_benchmark(
            corpus_dir=corpus_dir,
            verbose=args.verbose,
        )
        print()
        print("Search and compression benchmark")
        print(_print_search_compress_table(sc_results))
        return 0

    report = run_benchmark(
        mode=args.mode,
        sizes=sizes,
        providers=providers,
        dry_run=args.dry_run,
        repeats=args.repeats,
        model_claude=args.model_claude,
        model_gemini=args.model_gemini,
        model_codex=args.model_codex,
        model_opencode=args.model_opencode,
        verbose=args.verbose,
    )

    print()
    print(report.to_table())

    if args.output:
        report.to_json(args.output)
        if args.verbose:
            print(f"\nResults written to: {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
