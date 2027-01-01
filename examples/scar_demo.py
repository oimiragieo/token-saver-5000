#!/usr/bin/env python3
"""
Alignment-guided search and embedding projection.

``SCAREnhancedCompressor`` adapts two ideas from "Semantic Context Matters: Improving
Conditioning for Autoregressive Models" (arXiv:2511.14063) to text retrieval. The example shows:

1. cosine search next to alignment-guided search
2. fidelity selection from the alignment score
3. projection of 384-dimensional embeddings to 96 dimensions

The projection and alignment layers ship without trained weights. Their scores demonstrate the
interface and differ between runs; they are not evidence of better retrieval. Training helpers
are in ``src/training_utils.py``.

Requires PyTorch. Run from the repository root:

    python examples/scar_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.scar_compressor import SCAREnhancedCompressor
from src.semantic_compressor import SemanticCompressor

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_PATH = REPO_ROOT / "benchmarks" / "corpus" / "medium.txt"
FILE_ID = "task_queue_spec"
QUERIES = (
    "What happens when a worker crashes?",
    "How is the result store scaled?",
)


def print_section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def first_line(compressor: SemanticCompressor, node_id: str) -> str:
    return compressor.chunks[node_id].text.strip().splitlines()[0]


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(errors="replace")

    compressor = SemanticCompressor(similarity_threshold=0.75, skeleton_ratio=0.2)
    result = compressor.ingest_file(DOCUMENT_PATH.read_text(encoding="utf-8"), FILE_ID)
    print(f"Document: {DOCUMENT_PATH.name}, {result.total_nodes} nodes")
    scar = SCAREnhancedCompressor(base_compressor=compressor, compression_ratio=4.0)

    print_section("1. Cosine search and alignment-guided search")
    for query in QUERIES:
        print(f"Query: {query}")
        print("  Cosine similarity:")
        for node_id in compressor.search_semantic(query, file_id=FILE_ID, top_k=3):
            print(f"    {node_id}: {first_line(compressor, node_id)}")
        print("  Cosine similarity and alignment, equal weights:")
        for node_id, score in scar.search_with_alignment(
            query, file_id=FILE_ID, top_k=3, alignment_weight=0.5
        ):
            print(f"    {node_id} ({score:.3f}): {first_line(compressor, node_id)}")

    print_section("2. Fidelity selected from the alignment score")
    print(
        scar.adaptive_modulate(query=QUERIES[0], file_id=FILE_ID, top_k=2, alignment_threshold=0.7)
    )

    print_section("3. Embedding projection")
    embeddings = np.array([chunk.embedding for chunk in compressor.chunks.values()])
    projected = scar.compress_embeddings(embeddings)
    print(f"Input shape:  {embeddings.shape}, {embeddings.nbytes:,} bytes")
    print(f"Output shape: {projected.shape}, {projected.nbytes:,} bytes")

    return 0


if __name__ == "__main__":
    sys.exit(main())
