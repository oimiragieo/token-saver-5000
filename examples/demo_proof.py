#!/usr/bin/env python3
"""
Component check with measured results.

The example runs seven components against one short document or conversation, prints what each
returned and exits with status 1 if a check fails:

1. skeleton compression
2. semantic search
3. fidelity levels
4. source file change detection
5. version history
6. resource limits
7. dialogue memory

All files are written to a temporary directory. Run from the repository root:

    python examples/demo_proof.py

The numbers apply to the sample document only. ``scripts/run_public_benchmark.py`` measures the
public corpus.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.afm import AFMConfig, FocusManager
from src.file_sync_manager import FileSyncManager
from src.resource_manager import ResourceLimits, ResourceManager
from src.semantic_compressor import FidelityLevel, SemanticCompressor
from src.token_estimation import TokenEstimator
from src.version_manager import VersionManager

FILE_ID = "quantum_paper"

DOCUMENT = """
Quantum Error Correction: A Comprehensive Overview

Quantum computers promise to revolutionize computing by exploiting quantum
mechanical phenomena such as superposition and entanglement. However, quantum
systems are inherently fragile and susceptible to errors from environmental
noise, imperfect gate operations, and measurement inaccuracies.

Surface Codes and Topological Protection

Surface codes represent one of the most promising approaches to quantum error
correction. They encode logical qubits into a two-dimensional lattice of
physical qubits, with error detection achieved through stabilizer measurements.
The threshold theorem for surface codes states that if the physical error rate
is below approximately 1%, fault-tolerant quantum computation becomes possible.

Gate Fidelity and Benchmarking

Recent experiments using randomized benchmarking protocols have demonstrated
single-qubit gate fidelities exceeding 99.9% and two-qubit gate fidelities
around 99.5%. These measurements are crucial for assessing the viability of
near-term quantum processors. Clifford group operations serve as the basis for
most benchmarking protocols.

Decoherence and Noise Analysis

Quantum systems experience decoherence characterized by T1 (energy relaxation)
and T2 (dephasing) times. Modern superconducting qubits achieve T1 times
exceeding 100 microseconds and T2 times around 80 microseconds. Understanding
and mitigating noise sources remains a central challenge in quantum computing.

Cross-talk and Crosstalk Mitigation

Unwanted interactions between qubits, known as crosstalk, can significantly
degrade gate fidelities. Nearest-neighbor crosstalk is particularly problematic
in two-dimensional qubit architectures. Advanced pulse shaping techniques and
dynamical decoupling sequences help mitigate these effects.

Logical Qubit Implementation

Implementing logical qubits requires careful orchestration of physical qubits,
syndrome extraction circuits, and classical processing for error decoding. The
distance of a surface code determines its error correction capability, with
larger distances providing stronger protection at the cost of more physical qubits.

Future Directions and Challenges

Scaling quantum computers to thousands or millions of physical qubits while
maintaining low error rates presents enormous engineering challenges.
Cryogenic control electronics, improved fabrication techniques, and novel
error correction codes are all areas of active research. The path to
fault-tolerant quantum computation requires continued progress across multiple
scientific and engineering disciplines.
"""


UPDATED_DOCUMENT = DOCUMENT + "\nAddendum\n\nAdditional research findings.\n"


def print_section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def check_compression(compressor: SemanticCompressor) -> bool:
    print_section("1. Skeleton compression")
    result = compressor.ingest_file(DOCUMENT, FILE_ID)
    print(f"Original tokens:   {result.total_tokens:,}")
    print(f"Skeleton tokens:   {result.skeleton_tokens:,}")
    print(f"Compression ratio: {result.compression_ratio:.1f}x")
    return result.compression_ratio > 5


def check_search(compressor: SemanticCompressor) -> bool:
    print_section("2. Semantic search")
    query = "What is the accuracy of quantum gates?"
    node_ids = compressor.search_semantic(query, FILE_ID, top_k=3)
    print(f"Query: {query}")
    print(f"Matching nodes: {node_ids}")
    return bool(node_ids)


def check_fidelity_levels(compressor: SemanticCompressor) -> bool:
    print_section("3. Fidelity levels")
    estimator = TokenEstimator()
    node_id = f"{FILE_ID}_n0"
    counts = []
    for level in FidelityLevel:
        tokens = estimator.count_tokens(compressor.modulate_region([node_id], level))
        counts.append(tokens)
        print(f"{level.name}: {tokens} tokens")
    return counts == sorted(counts)


def check_file_changes(directory: Path) -> bool:
    print_section("4. Source file change detection")
    source = directory / "paper.txt"
    source.write_text(DOCUMENT, encoding="utf-8")
    sync = FileSyncManager()
    sync.register_file(FILE_ID, str(source), DOCUMENT)
    before = sync.check_file_sync(FILE_ID)
    print(f"Before the edit: in_sync={before['in_sync']}, {before['reason']}")

    source.write_text(UPDATED_DOCUMENT, encoding="utf-8")
    after = sync.check_file_sync(FILE_ID)
    print(f"After the edit:  in_sync={after['in_sync']}, {after['reason']}")
    return before["in_sync"] and not after["in_sync"]


def check_version_history(directory: Path) -> bool:
    print_section("5. Version history")
    source = directory / "paper.txt"
    versions = VersionManager(storage_dir=directory / "versions")
    checksum = FileSyncManager().compute_checksum
    for content in (DOCUMENT, UPDATED_DOCUMENT):
        versions.add_version(FILE_ID, content, checksum(content), str(source))
    history = versions.get_version_history(FILE_ID)
    for version in history:
        print(f"Version {version['version_id']}: checksum {version['checksum']}")
    diff = versions.diff_versions(FILE_ID, history[0]["version_id"], history[1]["version_id"])
    added = [line for line in diff.splitlines() if line == "+Addendum"]
    print(f"Diff contains the added heading: {'yes' if added else 'no'}")
    return len(history) == 2 and bool(added)


def check_resource_limits() -> bool:
    print_section("6. Resource limits")
    manager = ResourceManager(ResourceLimits(max_document_size_mb=1.0, max_total_storage_mb=10.0))
    megabyte = 1024 * 1024
    small_allowed, _ = manager.check_document_size("small", megabyte // 2)
    large_allowed, reason = manager.check_document_size("large", 2 * megabyte)
    print(f"0.5 MB document: {'accepted' if small_allowed else 'rejected'}")
    print(f"2.0 MB document: {'accepted' if large_allowed else 'rejected'}")
    if reason:
        print(f"Reason: {reason.splitlines()[0]}")
    return small_allowed and not large_allowed


def check_dialogue_memory() -> bool:
    print_section("7. Dialogue memory")
    statement = "I have a severe peanut allergy that is life-threatening"
    memory = FocusManager(AFMConfig())
    memory.add_message("user", statement)
    memory.add_message("assistant", "I will consider that in all food recommendations")
    for index in range(10):
        memory.add_message("user", f"Tell me about topic {index}")
        memory.add_message("assistant", f"Here is information about topic {index}")
    context, stats = memory.build_context("Which street food should I try?", budget_tokens=100)
    kept = any(statement in content for _, content in context)
    print(f"Messages in the conversation: {stats.total_messages}")
    print(f"Messages in the context:      {len(context)}")
    print(f"Tokens used:                  {stats.total_tokens} of {stats.budget_tokens}")
    print(f"Allergy statement included:   {'yes' if kept else 'no'}")
    return kept


def main() -> int:
    compressor = SemanticCompressor()
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        results = {
            "Skeleton compression": check_compression(compressor),
            "Semantic search": check_search(compressor),
            "Fidelity levels": check_fidelity_levels(compressor),
            "File change detection": check_file_changes(directory),
            "Version history": check_version_history(directory),
            "Resource limits": check_resource_limits(),
            "Dialogue memory": check_dialogue_memory(),
        }

    print_section("Summary")
    for name, passed in results.items():
        print(f"{'pass' if passed else 'fail'}  {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
