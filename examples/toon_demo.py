#!/usr/bin/env python3
"""
TOON output for structured tool results.

TOON (Token-Oriented Object Notation) writes a list of uniform records as one header and one
line per record. The example serializes search results, a document inventory and document
statistics, and compares each with compact JSON. Savings depend on the data: uniform tables
benefit, small nested objects can become larger.

Run from the repository root:

    python examples/toon_demo.py

TOON specification: https://github.com/toon-format/toon
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.semantic_compressor import SemanticCompressor
from src.toon_serializer import OutputFormat, estimate_token_savings, format_response

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS = REPO_ROOT / "benchmarks" / "corpus"
DOCUMENTS = ("small", "medium")
INVENTORY_FIELDS = ("file_id", "total_nodes", "total_tokens", "skeleton_tokens")


def print_section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def print_comparison(data) -> None:
    """Print the TOON form of ``data`` and its token count next to compact JSON."""
    toon = format_response(data, OutputFormat.TOON)
    savings = estimate_token_savings(json.dumps(data), toon)
    print(toon)
    print(
        f"\nCompact JSON: {savings['json_tokens']} tokens, TOON: {savings['toon_tokens']} tokens, "
        f"saved: {savings['savings_percentage']}%"
    )


def main() -> int:
    compressor = SemanticCompressor()
    for name in DOCUMENTS:
        compressor.ingest_file((CORPUS / f"{name}.txt").read_text(encoding="utf-8"), name)

    print_section("1. Search results")
    query = "failure detection and recovery"
    print(f"Query: {query}\n")
    results = [
        {
            "node_id": node_id,
            "importance": round(compressor.chunks[node_id].importance, 3),
            "heading": compressor.chunks[node_id].text.strip().splitlines()[0],
        }
        for node_id in compressor.search_semantic(query, "medium", top_k=5)
    ]
    print_comparison(results)

    print_section("2. Document inventory")
    inventory = []
    for name in DOCUMENTS:
        stats = compressor.get_stats(name)
        inventory.append({field: stats[field] for field in INVENTORY_FIELDS})
    print_comparison(inventory)

    print_section("3. Document statistics")
    print_comparison(compressor.get_stats("medium"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
