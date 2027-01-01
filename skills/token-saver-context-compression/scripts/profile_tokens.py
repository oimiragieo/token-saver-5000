#!/usr/bin/env python3
"""Measure the token counts of a text before and after compression."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _compression_engine import compress_text
from _output_format import render_output
from _runtime import read_text_or_adapted_input


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure the token counts of a text before and after compression."
    )
    parser.add_argument("--text", type=str, default="", help="Text to process")
    parser.add_argument("--file", type=Path, help="UTF-8 text file to process")
    parser.add_argument("--json", type=str, default="", help="JSON payload to process")
    parser.add_argument("--json-file", type=Path, help="File with a JSON payload to process")
    parser.add_argument(
        "--input-adapter",
        choices=["raw_json", "langchain_json", "llamaindex_json", "auto"],
        default="raw_json",
        help="Format of the JSON payload",
    )
    parser.add_argument(
        "--file-id",
        type=str,
        default="skill_profile_doc",
        help="Identifier of the document in the result",
    )
    parser.add_argument(
        "--skeleton-ratio",
        type=float,
        default=0.2,
        help="Share of the segments to keep, from 0 to 1",
    )
    parser.add_argument(
        "--output-format",
        choices=["json", "toon", "auto"],
        default="json",
        help="Format of the result. auto selects the shorter one for lists",
    )
    parser.add_argument(
        "--auto-min-rows",
        type=int,
        default=8,
        help="Number of similar rows from which auto selects TOON",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    text, adapter_meta = read_text_or_adapted_input(args)
    if not text.strip():
        print("The input is empty. Pass --text, --file, --json or --json-file.", file=sys.stderr)
        return 2

    compressed = compress_text(
        text=text,
        mode="baseline",
        query="",
        skeleton_ratio=args.skeleton_ratio,
    )

    payload = {
        "file_id": args.file_id,
        "mode": "baseline",
        "original_tokens": compressed.original_tokens,
        "compressed_tokens": compressed.compressed_tokens,
        "compression_ratio": compressed.compression_ratio,
        "token_savings_pct": compressed.token_savings_pct,
        "selected_segments": sum(1 for s in compressed.segments if s["selected"]),
        "total_segments": len(compressed.segments),
    }
    if adapter_meta is not None:
        payload["input_adapter"] = adapter_meta

    rendered, resolved, meta = render_output(
        payload, args.output_format, auto_min_rows=args.auto_min_rows
    )
    if args.output_format == "toon" and resolved != "toon":
        payload_meta = {
            "requested_output_format": args.output_format,
            "resolved_output_format": resolved,
            **meta,
        }
        rendered, _, _ = render_output({**payload, "_format_meta": payload_meta}, "json")

    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
