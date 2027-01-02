#!/usr/bin/env python3
"""Check with the embedding model of the server whether a text contains evidence for a question."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.semantic_compressor import SemanticCompressor  # noqa: E402


def _read_text(args: argparse.Namespace) -> str:
    if args.text:
        return args.text
    if args.file:
        return Path(args.file).read_text(encoding="utf-8")
    return sys.stdin.read()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check with the embedding model of the server whether a text contains evidence for a question."
    )
    parser.add_argument("--text", type=str, default="", help="Text to process")
    parser.add_argument("--file", type=Path, help="UTF-8 text file to process")
    parser.add_argument(
        "--file-id",
        type=str,
        default="skill_evidence_doc",
        help="Identifier of the document in the result",
    )
    parser.add_argument("--query", type=str, required=True, help="Question to check")
    parser.add_argument("--top-k", type=int, default=5, help="Number of evidence nodes")
    parser.add_argument(
        "--min-similarity",
        type=float,
        help="Similarity from which the evidence is sufficient (default: depends on the model)",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        text = _read_text(args)
    except (OSError, UnicodeDecodeError) as error:
        parser.error(f"The input cannot be read: {error}")
    if not text.strip():
        print("The input is empty. Pass --text or --file.", file=sys.stderr)
        return 2

    compressor = SemanticCompressor()
    compressor.ingest_file(text, args.file_id)
    evidence = compressor.retrieve_evidence(
        query=args.query,
        file_id=args.file_id,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
    )
    payload = {
        "file_id": args.file_id,
        "query": args.query,
        "sufficient": evidence.sufficient,
        "best_score": round(evidence.best_score, 3),
        "threshold": evidence.threshold,
        "used_expanded_search": evidence.used_expanded_search,
        "message": evidence.message,
        "node_ids": evidence.node_ids,
    }
    print(json.dumps(payload, indent=2))
    return 0 if evidence.sufficient else 1


if __name__ == "__main__":
    raise SystemExit(main())
