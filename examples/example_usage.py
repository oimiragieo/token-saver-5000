#!/usr/bin/env python3
"""
Core workflow of the compression engine.

The example ingests a technical specification and then:

1. prints the skeleton that an assistant reads first
2. searches the document
3. expands one search result at three fidelity levels
4. checks a draft answer against the document
5. prints the document statistics

Run from the repository root:

    python examples/example_usage.py

The embedding model is downloaded on the first run and cached afterwards.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.blind_spot_detector import BlindSpotDetector
from src.semantic_compressor import FidelityLevel, SemanticCompressor

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_PATH = REPO_ROOT / "benchmarks" / "corpus" / "medium.txt"
FILE_ID = "task_queue_spec"


def print_section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def main() -> int:
    compressor = SemanticCompressor(similarity_threshold=0.75, skeleton_ratio=0.2)
    document = DOCUMENT_PATH.read_text(encoding="utf-8")

    print_section("1. Ingest and read the skeleton")
    skeleton = compressor.ingest_file(
        text=document,
        file_id=FILE_ID,
        metadata={"source": DOCUMENT_PATH.name},
    )
    print(f"Original tokens:   {skeleton.total_tokens:,}")
    print(f"Skeleton tokens:   {skeleton.skeleton_tokens:,}")
    print(f"Compression ratio: {skeleton.compression_ratio:.1f}x")
    print("\nFirst lines of the skeleton:\n")
    print("\n".join(compressor.read_skeleton(FILE_ID).splitlines()[:12]))

    print_section("2. Search the document")
    query = "What happens when the message broker is unavailable?"
    node_ids = compressor.search_semantic(query, file_id=FILE_ID, top_k=3)
    if not node_ids:
        print(f"No results for: {query}")
        return 1
    print(f"Query: {query}")
    for rank, node_id in enumerate(node_ids, 1):
        first_line = compressor.chunks[node_id].text.strip().splitlines()[0]
        print(f"{rank}. {node_id}: {first_line}")

    print_section("3. Expand the best match")
    for level in (FidelityLevel.ABSTRACT, FidelityLevel.STRUCTURE, FidelityLevel.RAW):
        print(compressor.modulate_region([node_ids[0]], level))

    print_section("4. Check a draft answer")
    answer = (
        "When the broker is down, the API layer receives connection errors. "
        "Workers that lose their connection to the result store retry the write."
    )
    print(f"Draft answer: {answer}")
    print(f"Nodes the draft is based on: {node_ids[:1]}\n")
    detector = BlindSpotDetector(compressor)
    report = detector.analyze_response(
        ai_response=answer,
        file_id=FILE_ID,
        retrieved_node_ids=node_ids[:1],
    )
    print(f"Related nodes that were not retrieved: {report.total_blind_spots}")
    print(f"Critical nodes that were not retrieved: {report.critical_blind_spots}")
    for spot in report.blind_spots:
        if not spot.was_retrieved:
            print(f"  {spot.node_id}: similarity {spot.similarity_to_response:.2f}")

    print_section("5. Document statistics")
    for name, value in compressor.get_stats(FILE_ID).items():
        print(f"{name}: {value}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
