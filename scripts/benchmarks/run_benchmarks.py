#!/usr/bin/env python3
"""Measure the token savings for a fixed corpus and write a JSON report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmark_harness import (  # noqa: E402
    default_corpus_path,
    filter_cases,
    load_benchmark_cases,
    run_benchmark_cases,
    write_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure the token savings for a fixed corpus and write a JSON report.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=default_corpus_path(),
        help="JSON file with the corpus",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "benchmarks" / "latest.json",
        help="Path of the report",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Case to run. Repeat the option for several cases (default: all cases)",
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "query_guided", "evidence_aware"],
        default="baseline",
        help="Selection mode to measure",
    )
    parser.add_argument(
        "--compare",
        type=str,
        default="",
        help="Modes to measure, separated by commas. Takes precedence over --mode",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.75,
        help="Similarity needed to connect two nodes",
    )
    parser.add_argument(
        "--skeleton-ratio",
        type=float,
        default=0.2,
        help="Share of the nodes shown in the skeleton",
    )
    parser.add_argument(
        "--allow-failures",
        action="store_true",
        help="Return exit code 0 even if a case is below its limit",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    cases = load_benchmark_cases(args.corpus)
    selected_cases = filter_cases(cases, args.case)
    if not selected_cases:
        print("No case matches the values of --case.", file=sys.stderr)
        return 2

    modes = [args.mode]
    if args.compare:
        modes = [item.strip() for item in args.compare.split(",") if item.strip()]

    all_passed = True
    for mode in modes:
        summary = run_benchmark_cases(
            selected_cases,
            mode=mode,
            similarity_threshold=args.similarity_threshold,
            skeleton_ratio=args.skeleton_ratio,
        )

        output_path = args.output
        if len(modes) > 1:
            output_path = args.output.with_name(f"{args.output.stem}_{mode}{args.output.suffix}")
        output_path = write_summary(summary, output_path)

        print(f"Report for {mode}: {output_path}")
        print(
            "Cases: "
            f"{summary.passed_cases}/{summary.total_cases} passed | "
            f"average ratio {summary.avg_compression_ratio:.2f} | "
            f"average savings {summary.avg_token_savings_pct:.1f}%"
        )
        for result in summary.results:
            status = "PASS" if result.passed else "FAIL"
            print(
                f"- [{status}] {result.case_id}: ratio {result.compression_ratio:.2f}, "
                f"savings {result.token_savings_pct:.1f}% "
                f"(ratio {'met' if result.meets_ratio_target else 'below the limit'}, "
                f"savings {'met' if result.meets_savings_target else 'below the limit'})"
            )
        all_passed = all_passed and summary.all_passed

    if all_passed or args.allow_failures:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
