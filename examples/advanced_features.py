#!/usr/bin/env python3
"""
Budget-aware skeletons.

The example ingests a technical specification and renders it in two ways that depend on the
number of tokens still available in the model context:

1. ``ContextWindowAdapter`` selects a skeleton ratio between 10% and 30%. When PyTorch is
   installed, the ratio comes from an untrained network with random sampling, so it can differ
   between runs. Without PyTorch a deterministic rule selects it.
2. ``MultiLevelSemanticEncoder`` ranks the nodes by importance and adds the auxiliary and
   detail levels only when the budget allows it.

Run from the repository root:

    python examples/advanced_features.py

See ``examples/scar_demo.py`` for alignment-guided search and ``examples/example_usage.py``
for blind spot detection.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adaptive_rate_allocator import ContextWindowAdapter, MultiLevelSemanticEncoder
from src.semantic_compressor import SemanticCompressor

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_PATH = REPO_ROOT / "benchmarks" / "corpus" / "medium.txt"
FILE_ID = "task_queue_spec"


def print_section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def show_context_window_adaptation(compressor: SemanticCompressor) -> None:
    print_section("1. Skeleton ratio for the available context")
    adapter = ContextWindowAdapter(compressor)
    for available_tokens in (20_000, 80_000):
        skeleton = adapter.adapt_to_context_window(
            file_id=FILE_ID,
            available_tokens=available_tokens,
            max_tokens=100_000,
            query_priority=0.5,
        )
        report, _, body = skeleton.partition("---")
        print(report.strip())
        print(f"Rendered skeleton: {len(body):,} characters\n")


def show_multilevel_encoding(compressor: SemanticCompressor) -> None:
    print_section("2. Levels included for a token budget")
    encoder = MultiLevelSemanticEncoder(compressor)
    levels = encoder.encode_multilevel(FILE_ID, available_tokens=0)
    for name in ("main", "auxiliary", "detail"):
        print(f"{name.capitalize()} nodes: {len(levels[name])}")
    print()
    for budget in (1_000, 4_000, 10_000):
        skeleton = encoder.generate_adaptive_skeleton(FILE_ID, budget)
        node_count = sum(line.startswith("[") for line in skeleton.splitlines())
        print(f"Budget of {budget:,} tokens: {node_count} nodes, {len(skeleton):,} characters")


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(errors="replace")

    compressor = SemanticCompressor()
    result = compressor.ingest_file(DOCUMENT_PATH.read_text(encoding="utf-8"), FILE_ID)
    print(f"Document: {DOCUMENT_PATH.name}")
    print(f"Tokens: {result.total_tokens:,} in {result.total_nodes} nodes")

    show_context_window_adaptation(compressor)
    show_multilevel_encoding(compressor)
    return 0


if __name__ == "__main__":
    sys.exit(main())
