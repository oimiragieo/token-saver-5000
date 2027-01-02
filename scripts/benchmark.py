#!/usr/bin/env python3
"""Measure the latency of ingestion, outline generation, search and expansion.

Times each operation on the sample documents in ``benchmarks/corpus``. Every ingestion uses new
text, so the embedding cache does not shorten it. Compression ratios are measured by
``scripts/run_public_benchmark.py``.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py small --iterations 20
"""

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path
from collections.abc import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.semantic_compressor import FidelityLevel, SemanticCompressor

CORPUS = Path(__file__).resolve().parent.parent / "benchmarks" / "corpus"
DOCUMENTS = ("small", "medium", "large")
QUERY = "failure handling and recovery"


def measure(operation: Callable[[int], object], iterations: int) -> str:
    """Return the median, minimum and maximum duration in milliseconds as a table row."""
    durations = []
    for iteration in range(iterations):
        started = time.perf_counter()
        operation(iteration)
        durations.append((time.perf_counter() - started) * 1000)
    return f"{statistics.median(durations):>10.2f} {min(durations):>10.2f} {max(durations):>10.2f}"


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure the latency of the compression engine")
    parser.add_argument(
        "documents", nargs="*", help=f"Samples to use: {', '.join(DOCUMENTS)} (default: all)"
    )
    parser.add_argument(
        "--iterations", type=positive, default=3, help="Measurements per operation (default: 3)"
    )
    args = parser.parse_args()
    unknown = set(args.documents) - set(DOCUMENTS)
    if unknown:
        parser.error(f"unknown document: {', '.join(sorted(unknown))}")

    compressor = SemanticCompressor()
    compressor.ingest_file("Load the embedding model before the first measurement.", "warm_up")

    print(f"Python {platform.python_version()}, {args.iterations} iterations, milliseconds\n")
    print(f"{'Operation':<34} {'Median':>10} {'Minimum':>10} {'Maximum':>10}")
    for name in args.documents or DOCUMENTS:
        text = (CORPUS / f"{name}.txt").read_text(encoding="utf-8")
        label = f"{name}, {len(text.split())} words"

        def ingest(iteration: int, name: str = name, text: str = text) -> None:
            # A distinct suffix in every paragraph keeps its embedding out of the cache.
            paragraphs = text.split("\n\n")
            unique = "\n\n".join(f"{part} [{name} {iteration}]" for part in paragraphs)
            compressor.ingest_file(unique, name)

        print(f"{f'Ingest ({label})':<34} {measure(ingest, args.iterations)}", flush=True)
        nodes = compressor.search_semantic(QUERY, name, top_k=5)
        operations = {
            "Read outline": lambda _, name=name: compressor.read_skeleton(name),
            "Search": lambda i, name=name: compressor.search_semantic(
                f"{QUERY} {i}", name, top_k=5
            ),
            "Expand 5 nodes": lambda _, nodes=nodes: compressor.modulate_region(
                nodes, FidelityLevel.RAW
            ),
        }
        for operation, function in operations.items():
            print(f"{f'{operation} ({name})':<34} {measure(function, args.iterations)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
