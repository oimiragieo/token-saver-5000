#!/usr/bin/env python3
"""Measure the Python memory that the in-memory stores keep after repeated use.

Each check runs one cycle to fill caches, records the traced memory, repeats the cycle and reports
the difference. Growth that increases with ``--cycles`` points to a leak. ``tracemalloc`` does not
see memory that PyTorch allocates.

Usage:
    python scripts/profile_memory.py
    python scripts/profile_memory.py --check documents --cycles 20 --top 10
"""

import argparse
import gc
import sys
import tempfile
import tracemalloc
from pathlib import Path
from collections.abc import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constants import MAX_FILE_SYNC_ENTRIES
from src.embeddings import EmbeddingManager
from src.file_sync_manager import FileSyncManager
from src.node_identity import drop_document_chunks
from src.semantic_compressor import SemanticCompressor
from src.version_manager import VersionManager

CORPUS = Path(__file__).resolve().parent.parent / "benchmarks" / "corpus"
Cycle = Callable[[int], None]


def documents() -> Cycle:
    """Ingest and delete one document."""
    compressor = SemanticCompressor()
    text = (CORPUS / "small.txt").read_text(encoding="utf-8")

    def cycle(number: int) -> None:
        file_id = f"document_{number}"
        compressor.ingest_file(text, file_id)
        drop_document_chunks(compressor.chunks, file_id)
        compressor.graphs.pop(file_id, None)
        compressor.file_metadata.pop(file_id, None)
        compressor.purge_document_caches(file_id)

    return cycle


def embedder() -> Cycle:
    """Request the shared text embedding model."""
    return lambda _number: EmbeddingManager().get_text_embedder()


def file_sync() -> Cycle:
    """Register as many files as the limit allows."""
    manager = FileSyncManager()
    path = str(CORPUS / "small.txt")

    def cycle(number: int) -> None:
        for index in range(MAX_FILE_SYNC_ENTRIES):
            manager.register_file(f"document_{number}_{index}", path, f"content {index}")

    return cycle


def versions(storage_dir: str) -> Cycle:
    """Add as many versions of one document as the limit allows."""
    manager = VersionManager(storage_dir=storage_dir, max_versions=10)

    def cycle(number: int) -> None:
        for index in range(10):
            text = f"Version {number}.{index} of the document. " * 50
            manager.add_version("document", text, checksum=f"{number}.{index}")

    return cycle


def profile(name: str, cycle: Cycle, cycles: int, top: int) -> None:
    """Print the traced memory before and after ``cycles`` repetitions."""
    tracemalloc.start()
    cycle(0)
    gc.collect()
    before = tracemalloc.take_snapshot()
    size_before, _ = tracemalloc.get_traced_memory()
    for number in range(1, cycles + 1):
        cycle(number)
    gc.collect()
    size_after, peak = tracemalloc.get_traced_memory()
    after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    print(f"\n{name} ({cycles} cycles)")
    print(f"  after one cycle:  {size_before / 1024:10.1f} KiB")
    print(f"  after all cycles: {size_after / 1024:10.1f} KiB")
    print(f"  difference:       {(size_after - size_before) / 1024:+10.1f} KiB")
    print(f"  peak:             {peak / 1024:10.1f} KiB")
    if top:
        ignored = tracemalloc.Filter(False, tracemalloc.__file__)
        changes = after.filter_traces([ignored]).compare_to(
            before.filter_traces([ignored]), "lineno"
        )
        for change in changes[:top]:
            print(f"  {change.size_diff / 1024:+10.1f} KiB  {change.traceback}")


def main() -> int:
    names = ("embedder", "documents", "file_sync", "versions")
    parser = argparse.ArgumentParser(description="Measure the memory kept after repeated use")
    parser.add_argument("--check", choices=names, help="Run one check (default: all)")
    parser.add_argument("--cycles", type=int, default=5, help="Repetitions (default: 5)")
    parser.add_argument(
        "--top", type=int, default=0, help="List the source lines with the largest change"
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as storage_dir:
        checks: dict[str, Callable[[], Cycle]] = {
            "embedder": embedder,
            "documents": documents,
            "file_sync": file_sync,
            "versions": lambda: versions(storage_dir),
        }
        for name in [args.check] if args.check else names:
            profile(name, checks[name](), args.cycles, args.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
