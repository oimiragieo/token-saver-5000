#!/usr/bin/env python3
"""
Verify a source installation.

Checks the Python version, the installed packages, the module imports, the embedding model and
one compression round trip. The model is downloaded if it is not cached.

Usage:
    python scripts/check_setup.py
    python scripts/check_setup.py --verbose

The exit status is 1 if a check fails.
"""

import argparse
import importlib
import sys
import traceback
from pathlib import Path
from typing import Callable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MIN_PYTHON = (3, 10)
MAX_PYTHON = (3, 14)

REQUIRED_PACKAGES = [
    ("mcp", "Model Context Protocol SDK"),
    ("sentence_transformers", "text embeddings"),
    ("torch", "embedding model runtime"),
    ("networkx", "document graphs"),
    ("sklearn", "similarity search"),
    ("numpy", "numerical arrays"),
    ("pydantic", "data validation"),
    ("tiktoken", "token counting"),
    ("tqdm", "progress reporting"),
    ("psutil", "memory limits"),
    ("prometheus_client", "metrics"),
    ("aiohttp", "HTTP transport"),
    ("msgpack", "embedding cache"),
]

OPTIONAL_PACKAGES = [
    ("chromadb", "vector storage; JSON files are used without it"),
    ("onnxruntime", "ONNX inference"),
    ("pyvis", "graph visualization"),
    ("tensor_grep", "AST code search"),
    ("opentelemetry", "distributed tracing"),
]

CORE_MODULES = [
    "src.semantic_compressor",
    "src.code_compressor",
    "src.blind_spot_detector",
    "src.afm",
    "src.persistence",
    "src.server",
]


def check_python_version() -> bool:
    version = sys.version_info[:2]
    supported = f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]} to {MAX_PYTHON[0]}.{MAX_PYTHON[1]}"
    print(f"Python {version[0]}.{version[1]} (supported: {supported})")
    return MIN_PYTHON <= version <= MAX_PYTHON


def _can_import(name: str) -> Tuple[bool, str]:
    """Import ``name`` and return the first line of the error if that fails."""
    try:
        importlib.import_module(name)
    except Exception as error:
        message = str(error).splitlines()
        return False, message[0] if message else type(error).__name__
    return True, ""


def check_packages() -> bool:
    missing = []
    for package, purpose in REQUIRED_PACKAGES:
        found, error = _can_import(package)
        print(f"  {'ok' if found else 'missing':<8} {package}: {purpose}")
        if not found:
            missing.append(package)
            print(f"           {error}")
    for package, purpose in OPTIONAL_PACKAGES:
        found, _ = _can_import(package)
        print(f"  {'ok' if found else 'absent':<8} {package} (optional): {purpose}")
    if missing:
        print("Install the missing packages: python -m pip install -r requirements.txt -e .")
    return not missing


def check_modules() -> bool:
    failed = False
    for module in CORE_MODULES:
        imported, error = _can_import(module)
        print(f"  {'ok' if imported else 'failed':<8} {module}")
        if not imported:
            failed = True
            print(f"           {error}")
    return not failed


def check_embedding_model() -> bool:
    from src.constants import DEFAULT_TEXT_MODEL
    from src.embeddings import EmbeddingManager

    print(f"Model: {DEFAULT_TEXT_MODEL}")
    vector = EmbeddingManager().get_text_embedder().encode(["installation check"])[0]
    print(f"Embedding dimension: {len(vector)}")
    return len(vector) > 0


def check_compression() -> bool:
    from src.semantic_compressor import FidelityLevel, SemanticCompressor

    document = (
        "The scheduler stores each task in a queue. Workers poll the queue and run the tasks.\n\n"
        "A worker sends a heartbeat every ten seconds. The broker returns the task to the queue "
        "when two heartbeats are missed.\n\n"
        "Results are kept for seven days and are then moved to object storage."
    )
    compressor = SemanticCompressor()
    result = compressor.ingest_file(document, "setup_check")
    matches = compressor.search_semantic("worker heartbeat", "setup_check", top_k=1)
    if not matches:
        print("The search returned no result.")
        return False
    content = compressor.modulate_region(matches, FidelityLevel.RAW)
    print(f"Ingested {result.total_tokens} tokens in {result.total_nodes} node(s)")
    print(f"Search result: {matches[0]}")
    return "heartbeat" in content


CHECKS: List[Tuple[str, Callable[[], bool]]] = [
    ("Python version", check_python_version),
    ("Packages", check_packages),
    ("Module imports", check_modules),
    ("Embedding model", check_embedding_model),
    ("Compression round trip", check_compression),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a source installation")
    parser.add_argument("--verbose", action="store_true", help="print the traceback of an error")
    args = parser.parse_args()

    results = []
    for number, (name, check) in enumerate(CHECKS, 1):
        print(f"\n{number}. {name}")
        try:
            passed = check()
        except Exception as error:
            print(f"{type(error).__name__}: {error}")
            if args.verbose:
                traceback.print_exc()
            passed = False
        results.append((name, passed))

    print("\nSummary")
    for name, passed in results:
        print(f"  {'pass' if passed else 'fail'}  {name}")
    failures = sum(not passed for _, passed in results)
    if failures:
        print(f"\n{failures} check(s) failed. See docs/guides/TROUBLESHOOTING.md.")
        return 1
    print("\nAll checks passed.")
    print("Print a client configuration with: token-saver-install-mcp --print-config")
    return 0


if __name__ == "__main__":
    sys.exit(main())
