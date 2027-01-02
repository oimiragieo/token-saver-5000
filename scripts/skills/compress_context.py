#!/usr/bin/env python3
"""Compress a text with the embedding model of the server, optionally for a question."""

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
        description="Compress a text with the embedding model of the server, optionally for a question."
    )
    parser.add_argument("--text", type=str, default="", help="Text to process")
    parser.add_argument("--file", type=Path, help="UTF-8 text file to process")
    parser.add_argument(
        "--file-id",
        type=str,
        default="skill_context_doc",
        help="Identifier of the document in the result",
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "query_guided", "evidence_aware"],
        default="baseline",
        help="How the nodes are selected",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="Question, required for query_guided and evidence_aware",
    )
    parser.add_argument(
        "--top-k", type=int, default=5, help="Number of evidence nodes for evidence_aware"
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        help="Similarity from which the evidence is sufficient (default: depends on the model)",
    )
    parser.add_argument(
        "--skeleton-ratio", type=float, default=0.2, help="Share of the nodes shown in the skeleton"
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

    if args.mode != "baseline" and not args.query.strip():
        print("The modes query_guided and evidence_aware need --query.", file=sys.stderr)
        return 2

    compressor = SemanticCompressor(skeleton_ratio=args.skeleton_ratio)
    ingest = compressor.ingest_file(text, args.file_id)

    evidence_payload = None
    if args.mode == "query_guided":
        skeleton = compressor._generate_skeleton(args.file_id, query=args.query)
    elif args.mode == "evidence_aware":
        evidence = compressor.retrieve_evidence(
            query=args.query,
            file_id=args.file_id,
            top_k=args.top_k,
            min_similarity=args.min_similarity,
        )
        skeleton = compressor._generate_skeleton(
            args.file_id,
            query=args.query,
            anchor_node_ids=set(evidence.node_ids),
        )
        evidence_payload = {
            "sufficient": evidence.sufficient,
            "best_score": round(evidence.best_score, 3),
            "threshold": evidence.threshold,
            "used_expanded_search": evidence.used_expanded_search,
            "message": evidence.message,
        }
    else:
        skeleton = compressor._generate_skeleton(args.file_id)

    payload = {
        "file_id": args.file_id,
        "mode": args.mode,
        "query": args.query or None,
        "original_tokens": ingest.total_tokens,
        "skeleton_tokens": skeleton.skeleton_tokens,
        "compression_ratio": round(skeleton.compression_ratio, 3),
        "skeleton_text": skeleton.skeleton_text,
    }
    if evidence_payload is not None:
        payload["evidence"] = evidence_payload

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
