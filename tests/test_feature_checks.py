"""Tests for scripts/benchmarks/run_feature_checks.py."""

from __future__ import annotations

import json

import pytest

from scripts.benchmarks.run_feature_checks import main, run_feature_checks


def test_offline_checks_pass(tmp_path) -> None:
    report = run_feature_checks(mode="offline", budget_usd=0.0, wheel_check=False)
    assert report["all_passed"] is True
    assert report["mode"] == "offline"
    assert report["budget_usd"] == 0.0
    checks = report["checks"]
    assert checks["cache_economics"]["passed"] is True
    assert checks["tool_routing"]["passed"] is True
    assert checks["tool_routing"]["prefix_byte_identical_across_turns"] is True
    assert checks["tool_routing"]["validate_p95_ms"] < 0.5
    assert checks["context_recovery"]["passed"] is True
    assert checks["context_recovery"]["dtoc_sha256_roundtrip"] is True
    assert checks["code_budget"]["passed"] is True
    assert checks["code_budget"]["flow_delta_ms"] < 5.0
    paired = report["paired_non_inferiority"]
    assert paired["tokenizer"] == "tiktoken:cl100k_base"
    assert paired["baseline_tokens"] > paired["optimized_tokens"] > 0
    assert paired["optimized_cached_tokens"] > 0
    assert paired["recall_optimized"] >= paired["recall_baseline"]
    assert paired["non_inferiority_passed"] is True

    out_path = tmp_path / "feature_checks.json"
    rc = main(["--mode", "offline", "--out", str(out_path)])
    assert rc == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["all_passed"] is True


def test_live_mode_fails_closed_without_budget_or_provider() -> None:
    with pytest.raises(ValueError, match="budget-usd"):
        run_feature_checks(mode="live", budget_usd=0.0)
    assert main(["--live", "--budget-usd", "1.0"]) == 1
