"""Tests for the cli_benchmark package. They make no API calls."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

CLAUDE_FIXTURE = {
    "type": "result",
    "subtype": "success",
    "result": "Here are the concepts...",
    "total_cost_usd": 0.0234,
    "duration_ms": 5432,
    "num_turns": 1,
    "usage": {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    },
    "modelUsage": {
        "claude-sonnet-4-6": {
            "inputTokens": 12500,
            "outputTokens": 450,
            "cacheReadInputTokens": 5000,
            "cacheCreationInputTokens": 7500,
            "costUSD": 0.0234,
        }
    },
}

GEMINI_FIXTURE = {
    "response": "Here are the concepts...",
    "stats": {
        "models": {
            "gemini-2.5-flash": {
                "api": {"totalRequests": 1, "totalErrors": 0, "totalLatencyMs": 4200},
                "tokens": {
                    "input": 9800,  # Billed tokens without the cached ones
                    "prompt": 12800,  # All tokens of the prompt, cached or not
                    "candidates": 400,
                    "total": 13200,
                    "cached": 3000,
                    "thoughts": 0,
                    "tool": 0,
                },
            }
        },
        "tools": {"totalCalls": 0},
    },
}

CORPUS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "corpus"


class TestLoadManifest:
    def test_load_corpus_manifest(self):
        from src.cli_benchmark.corpus import load_manifest

        manifest = load_manifest(CORPUS_DIR)
        assert "files" in manifest
        assert isinstance(manifest["files"], list)
        assert len(manifest["files"]) > 0

    def test_manifest_has_prompt_template(self):
        from src.cli_benchmark.corpus import load_manifest

        manifest = load_manifest(CORPUS_DIR)
        assert "prompt_template" in manifest
        assert "{context}" in manifest["prompt_template"]


class TestCorpusFiles:
    def test_corpus_files_exist(self):
        from src.cli_benchmark.corpus import load_manifest

        manifest = load_manifest(CORPUS_DIR)
        for entry in manifest["files"]:
            file_path = CORPUS_DIR / entry["file"]
            assert file_path.exists(), f"Corpus file missing: {file_path}"
            assert file_path.stat().st_size > 0, f"Corpus file is empty: {file_path}"

    def test_small_corpus_line_count(self):
        small = CORPUS_DIR / "small.txt"
        assert small.read_text(encoding="utf-8").count("\n") >= 80

    def test_medium_corpus_line_count(self):
        medium = CORPUS_DIR / "medium.txt"
        assert medium.read_text(encoding="utf-8").count("\n") >= 400

    def test_large_corpus_line_count(self):
        large = CORPUS_DIR / "large.txt"
        assert large.read_text(encoding="utf-8").count("\n") >= 1500


class TestLoadCorpus:
    def test_load_corpus_by_name(self):
        from src.cli_benchmark.corpus import load_corpus

        entry = load_corpus("small", CORPUS_DIR)
        assert entry.name == "small"
        assert len(entry.content) > 0
        assert entry.line_count > 0
        assert entry.file_path.exists()
        assert entry.description

    def test_load_corpus_medium(self):
        from src.cli_benchmark.corpus import load_corpus

        entry = load_corpus("medium", CORPUS_DIR)
        assert entry.name == "medium"
        assert entry.line_count > 400

    def test_load_corpus_large(self):
        from src.cli_benchmark.corpus import load_corpus

        entry = load_corpus("large", CORPUS_DIR)
        assert entry.name == "large"
        assert entry.line_count > 1500

    def test_load_corpus_unknown_raises(self):
        from src.cli_benchmark.corpus import load_corpus

        with pytest.raises(ValueError, match="nonexistent"):
            load_corpus("nonexistent", CORPUS_DIR)

    def test_load_corpus_unknown_mentions_valid(self):
        from src.cli_benchmark.corpus import load_corpus

        with pytest.raises(ValueError, match="small"):
            load_corpus("bogus", CORPUS_DIR)

    def test_load_all_corpus_returns_all(self):
        from src.cli_benchmark.corpus import load_all_corpus, load_manifest

        manifest = load_manifest(CORPUS_DIR)
        entries = load_all_corpus(CORPUS_DIR)
        assert len(entries) == len(manifest["files"])

    def test_corpus_entry_line_count_matches_content(self):
        from src.cli_benchmark.corpus import load_corpus

        entry = load_corpus("small", CORPUS_DIR)
        assert entry.line_count == len(entry.content.splitlines())


class TestBuildPrompt:
    def test_prompt_template_substitution(self):
        from src.cli_benchmark.corpus import build_prompt

        result = build_prompt("MY_CONTEXT_STRING", CORPUS_DIR)
        assert "MY_CONTEXT_STRING" in result

    def test_prompt_template_no_raw_placeholder(self):
        from src.cli_benchmark.corpus import build_prompt

        result = build_prompt("some context", CORPUS_DIR)
        assert "{context}" not in result

    def test_prompt_template_preserves_template_text(self):
        from src.cli_benchmark.corpus import build_prompt

        result = build_prompt("data", CORPUS_DIR)
        assert len(result) > len("data")


class TestParseJsonOutput:
    def test_parse_json_direct(self):
        from src.cli_benchmark.providers import _parse_json_output

        data = {"key": "value"}
        assert _parse_json_output(json.dumps(data)) == data

    def test_parse_json_with_prefix(self):
        from src.cli_benchmark.providers import _parse_json_output

        stdout = 'Some log line\nAnother line\n{"key": "value"}'
        result = _parse_json_output(stdout)
        assert result == {"key": "value"}

    def test_parse_json_with_suffix(self):
        from src.cli_benchmark.providers import _parse_json_output

        stdout = '{"key": "value"}\nTrailing log output'
        result = _parse_json_output(stdout)
        assert result == {"key": "value"}

    def test_parse_empty_json(self):
        from src.cli_benchmark.providers import _parse_json_output

        assert _parse_json_output("not json at all") == {}
        assert _parse_json_output("") == {}
        assert _parse_json_output("   ") == {}

    def test_parse_json_nested(self):
        from src.cli_benchmark.providers import _parse_json_output

        data = {"a": {"b": 1}, "c": [1, 2, 3]}
        assert _parse_json_output(json.dumps(data)) == data


class TestParseClaudeResult:
    def test_parse_claude_json(self):
        from src.cli_benchmark.providers import _parse_claude_result

        result = _parse_claude_result(CLAUDE_FIXTURE)
        assert result.provider == "claude"
        # 12,500 uncached tokens + 7,500 written to the cache + 5,000 read from it = 25,000.
        assert result.input_tokens == 25000
        assert result.output_tokens == 450
        assert result.cache_read_tokens == 5000
        assert result.total_cost_usd == 0.0234
        assert result.wall_time_ms == 5432
        assert result.num_turns == 1
        assert result.model == "claude-sonnet-4-6"
        assert result.raw_response == "Here are the concepts..."

    def test_parse_claude_missing_fields(self):
        from src.cli_benchmark.providers import _parse_claude_result

        result = _parse_claude_result({})
        assert result.input_tokens == 0
        assert result.output_tokens == 0
        assert result.total_cost_usd == 0.0


class TestParseGeminiResult:
    def test_parse_gemini_json(self):
        from src.cli_benchmark.providers import _parse_gemini_result

        result = _parse_gemini_result(GEMINI_FIXTURE, "gemini-2.5-flash")
        assert result.provider == "gemini"
        assert result.input_tokens == 12800
        assert result.output_tokens == 400
        assert result.cache_read_tokens == 3000
        assert result.wall_time_ms == 4200
        assert result.tool_calls == 0
        assert result.raw_response == "Here are the concepts..."
        assert result.total_cost_usd >= 0.0

    def test_parse_gemini_missing_fields(self):
        from src.cli_benchmark.providers import _parse_gemini_result

        result = _parse_gemini_result({}, "gemini-2.5-flash")
        assert result.input_tokens == 0
        assert result.output_tokens == 0


class TestIsAvailable:
    def test_is_available_no_cli(self):
        from src.cli_benchmark.providers import is_available

        with patch("src.cli_benchmark.providers._find_cli", return_value=None):
            assert not is_available("claude")
            assert not is_available("gemini")

    def test_is_available_unknown_provider(self):
        from src.cli_benchmark.providers import is_available

        with patch("src.cli_benchmark.providers._find_cli", return_value="/usr/bin/claude"):
            assert not is_available("openai")
            assert not is_available("")


class TestRunPromptDryRun:
    def test_dry_run_returns_mock_result(self):
        from src.cli_benchmark.providers import run_prompt

        result = run_prompt("claude", "Hello", model="claude-sonnet-4-6", dry_run=True)
        assert result.is_dry_run is True
        assert result.provider == "claude"
        assert result.input_tokens == 0
        assert result.total_cost_usd == 0.0

    def test_dry_run_gemini(self):
        from src.cli_benchmark.providers import run_prompt

        result = run_prompt("gemini", "Hello", dry_run=True)
        assert result.is_dry_run is True
        assert result.provider == "gemini"

    def test_dry_run_preserves_model(self):
        from src.cli_benchmark.providers import run_prompt

        result = run_prompt("claude", "Hi", model="claude-opus-4-6", dry_run=True)
        assert result.model == "claude-opus-4-6"


class TestPricing:
    def test_pricing_claude(self):
        from src.cli_benchmark.pricing import compute_cost

        # 1 million input tokens at $3 and 1 million output tokens at $15.
        cost = compute_cost("claude-sonnet-4-6", 1_000_000, 1_000_000)
        assert abs(cost - 18.0) < 0.001

    def test_pricing_gemini(self):
        from src.cli_benchmark.pricing import compute_cost

        # 1 million input tokens at $0.30 and 1 million output tokens at $2.50.
        cost = compute_cost("gemini-2.5-flash", 1_000_000, 1_000_000)
        assert abs(cost - 2.80) < 0.001

    def test_pricing_unknown_model(self):
        from src.cli_benchmark.pricing import compute_cost

        cost_unknown = compute_cost("unknown-model-xyz", 1_000_000, 0)
        cost_default = compute_cost("default", 1_000_000, 0)
        assert cost_unknown == cost_default

    def test_pricing_zero_tokens(self):
        from src.cli_benchmark.pricing import compute_cost

        assert compute_cost("claude-sonnet-4-6", 0, 0) == 0.0
        assert compute_cost("gemini-2.5-flash", 0, 0, 0) == 0.0

    def test_pricing_cache_read_tokens(self):
        from src.cli_benchmark.pricing import compute_cost

        cost_with_cache = compute_cost("claude-sonnet-4-6", 0, 0, 1_000_000)
        assert cost_with_cache > 0.0
        cost_without = compute_cost("claude-sonnet-4-6", 0, 0, 0)
        assert cost_with_cache > cost_without

    def test_get_model_rates_returns_dict(self):
        from src.cli_benchmark.pricing import get_model_rates

        rates = get_model_rates("claude-sonnet-4-6")
        assert "input" in rates
        assert "output" in rates
        assert rates["input"] > 0
        assert rates["output"] > 0

    def test_get_model_rates_fallback(self):
        from src.cli_benchmark.pricing import get_model_rates, PRICING

        rates = get_model_rates("does-not-exist")
        assert rates == PRICING["default"]


class TestCLIResult:
    def test_cli_result_defaults(self):
        from src.cli_benchmark.results import CLIResult

        r = CLIResult()
        assert r.provider == ""
        assert r.model == ""
        assert r.input_tokens == 0
        assert r.output_tokens == 0
        assert r.cache_read_tokens == 0
        assert r.total_cost_usd == 0.0
        assert r.wall_time_ms == 0.0
        assert r.tool_calls == 0
        assert r.num_turns == 0
        assert r.raw_response == ""
        assert r.raw_json == {}
        assert r.is_dry_run is False


class TestComparisonResult:
    def _make_result(self, baseline_tokens: int, compressed_tokens: int):
        from src.cli_benchmark.results import CLIResult, ComparisonResult

        baseline = CLIResult(
            input_tokens=baseline_tokens,
            total_cost_usd=baseline_tokens * 3.0 / 1_000_000,
        )
        compressed = CLIResult(
            input_tokens=compressed_tokens,
            total_cost_usd=compressed_tokens * 3.0 / 1_000_000,
        )
        return ComparisonResult(
            corpus_name="test",
            provider="claude",
            mode="skill",
            baseline=baseline,
            compressed=compressed,
        )

    def _make_result_with_doc(
        self,
        baseline_tokens: int,
        compressed_tokens: int,
        doc_original: int,
        doc_compressed: int,
    ):
        from src.cli_benchmark.results import CLIResult, ComparisonResult

        baseline = CLIResult(
            input_tokens=baseline_tokens,
            total_cost_usd=baseline_tokens * 3.0 / 1_000_000,
        )
        compressed = CLIResult(
            input_tokens=compressed_tokens,
            total_cost_usd=compressed_tokens * 3.0 / 1_000_000,
        )
        return ComparisonResult(
            corpus_name="test",
            provider="claude",
            mode="skill",
            baseline=baseline,
            compressed=compressed,
            document_original_tokens=doc_original,
            document_compressed_tokens=doc_compressed,
        )

    def test_comparison_savings_calculation(self):
        result = self._make_result(10000, 1000)
        assert result.input_token_savings_pct == pytest.approx(90.0, abs=0.1)

    def test_comparison_cost_savings_calculation(self):
        result = self._make_result(10000, 1000)
        assert result.cost_savings_pct == pytest.approx(90.0, abs=0.1)

    def test_comparison_zero_baseline(self):
        result = self._make_result(0, 0)
        assert result.input_token_savings_pct == 0.0
        assert result.cost_savings_pct == 0.0

    def test_comparison_no_savings(self):
        result = self._make_result(5000, 5000)
        assert result.input_token_savings_pct == 0.0

    def test_comparison_negative_savings(self):
        result = self._make_result(1000, 1200)
        assert result.input_token_savings_pct < 0

    def test_document_savings_pct_computed(self):
        result = self._make_result_with_doc(10000, 1000, 5000, 500)
        assert result.document_savings_pct == pytest.approx(90.0, abs=0.1)

    def test_document_savings_partial(self):
        result = self._make_result_with_doc(10000, 5000, 2000, 1000)
        assert result.document_savings_pct == pytest.approx(50.0, abs=0.1)

    def test_document_savings_zero_original(self):
        result = self._make_result_with_doc(10000, 1000, 0, 0)
        assert result.document_savings_pct == 0.0

    def test_document_savings_defaults_to_zero(self):
        result = self._make_result(10000, 1000)
        assert result.document_original_tokens == 0
        assert result.document_compressed_tokens == 0
        assert result.document_savings_pct == 0.0


class TestBenchmarkReport:
    def _make_comparison(self, name: str = "small"):
        from src.cli_benchmark.results import CLIResult, ComparisonResult

        return ComparisonResult(
            corpus_name=name,
            provider="claude",
            mode="skill",
            baseline=CLIResult(input_tokens=10000, total_cost_usd=0.03),
            compressed=CLIResult(input_tokens=1000, total_cost_usd=0.003),
        )

    def test_report_to_json(self, tmp_path):
        from src.cli_benchmark.results import BenchmarkReport

        report = BenchmarkReport()
        report.add(self._make_comparison("small"))
        out_path = tmp_path / "results.json"
        report.to_json(out_path)

        assert out_path.exists()
        data = json.loads(out_path.read_text())
        assert "results" in data
        assert len(data["results"]) == 1
        assert data["results"][0]["corpus_name"] == "small"

    def test_report_to_table(self):
        from src.cli_benchmark.results import BenchmarkReport

        report = BenchmarkReport()
        report.add(self._make_comparison("medium"))
        table = report.to_table()
        assert isinstance(table, str)
        assert "Corpus" in table
        assert "Provider" in table
        assert "Savings" in table
        assert "medium" in table

    def test_report_empty(self):
        from src.cli_benchmark.results import BenchmarkReport

        report = BenchmarkReport()
        result = report.to_table()
        assert "No results" in result

    def test_report_multiple_results(self):
        from src.cli_benchmark.results import BenchmarkReport

        report = BenchmarkReport()
        for name in ("small", "medium", "large"):
            report.add(self._make_comparison(name))
        assert len(report.results) == 3

    def test_report_json_is_reversible(self, tmp_path):
        from src.cli_benchmark.results import BenchmarkReport

        report = BenchmarkReport(metadata={"test": True})
        report.add(self._make_comparison())
        out_path = tmp_path / "r.json"
        report.to_json(out_path)
        data = json.loads(out_path.read_text())
        assert data["metadata"]["test"] is True
        assert "timestamp" in data

    def test_report_table_single_run_label(self):
        from src.cli_benchmark.results import BenchmarkReport

        report = BenchmarkReport()
        report.add(self._make_comparison("small"))
        table = report.to_table()
        assert "(1 run)" in table

    def test_report_table_methodology_footer(self):
        from src.cli_benchmark.results import BenchmarkReport

        report = BenchmarkReport()
        report.add(self._make_comparison("small"))
        table = report.to_table()
        assert "Total API Savings" in table
        assert "Doc Compression" in table

    def test_report_table_doc_savings_shown(self):
        from src.cli_benchmark.results import CLIResult, ComparisonResult, BenchmarkReport

        r = ComparisonResult(
            corpus_name="small",
            provider="claude",
            mode="skill",
            baseline=CLIResult(input_tokens=10000, total_cost_usd=0.03),
            compressed=CLIResult(input_tokens=1000, total_cost_usd=0.003),
            document_original_tokens=5000,
            document_compressed_tokens=500,
        )
        report = BenchmarkReport()
        report.add(r)
        table = report.to_table()
        assert "90.0%" in table

    def test_to_summary_table_delegates_to_to_table(self):
        from src.cli_benchmark.results import BenchmarkReport

        report = BenchmarkReport()
        report.add(self._make_comparison("small"))
        assert report.to_summary_table() == report.to_table()


class TestAggregateRepeats:
    def _make_comp(
        self,
        name: str,
        provider: str,
        mode: str,
        baseline_tokens: int,
        compressed_tokens: int,
        doc_orig: int = 0,
        doc_comp: int = 0,
    ):
        from src.cli_benchmark.results import CLIResult, ComparisonResult

        return ComparisonResult(
            corpus_name=name,
            provider=provider,
            mode=mode,
            baseline=CLIResult(
                input_tokens=baseline_tokens,
                total_cost_usd=baseline_tokens * 3.0 / 1_000_000,
            ),
            compressed=CLIResult(
                input_tokens=compressed_tokens,
                total_cost_usd=compressed_tokens * 3.0 / 1_000_000,
            ),
            document_original_tokens=doc_orig,
            document_compressed_tokens=doc_comp,
        )

    def test_single_run_aggregates_correctly(self):
        from src.cli_benchmark.results import _aggregate_repeats

        r = self._make_comp("small", "claude", "skill", 10000, 1000)
        agg = _aggregate_repeats([r])
        key = ("small", "claude", "skill")
        assert key in agg
        assert agg[key]["n"] == 1
        assert agg[key]["median"] == pytest.approx(90.0, abs=0.1)

    def test_multi_run_median(self):
        from src.cli_benchmark.results import _aggregate_repeats

        runs = [
            self._make_comp("small", "claude", "skill", 10000, 800),  # 92%
            self._make_comp("small", "claude", "skill", 10000, 1000),  # 90%
            self._make_comp("small", "claude", "skill", 10000, 1200),  # 88%
        ]
        agg = _aggregate_repeats(runs)
        key = ("small", "claude", "skill")
        assert agg[key]["n"] == 3
        assert agg[key]["median"] == pytest.approx(90.0, abs=0.1)
        assert agg[key]["min"] == pytest.approx(88.0, abs=0.1)
        assert agg[key]["max"] == pytest.approx(92.0, abs=0.1)

    def test_multi_run_groups_by_key(self):
        from src.cli_benchmark.results import _aggregate_repeats

        runs = [
            self._make_comp("small", "claude", "skill", 10000, 1000),
            self._make_comp("medium", "claude", "skill", 20000, 2000),
            self._make_comp("small", "gemini", "skill", 10000, 1000),
        ]
        agg = _aggregate_repeats(runs)
        assert len(agg) == 3
        assert ("small", "claude", "skill") in agg
        assert ("medium", "claude", "skill") in agg
        assert ("small", "gemini", "skill") in agg

    def test_zero_baseline_handled(self):
        from src.cli_benchmark.results import _aggregate_repeats

        r = self._make_comp("small", "claude", "skill", 0, 0)
        agg = _aggregate_repeats([r])
        key = ("small", "claude", "skill")
        assert agg[key]["n"] == 1
        assert agg[key]["median"] == 0

    def test_runs_without_a_baseline_do_not_change_the_medians(self):
        """A run without input tokens failed, so its zeros are not measurements."""
        from src.cli_benchmark.results import _aggregate_repeats

        good = self._make_comp("small", "claude", "skill", 10000, 1000)
        failed = self._make_comp("small", "claude", "skill", 0, 0)
        (values,) = _aggregate_repeats([good, failed, failed]).values()
        assert values == _aggregate_repeats([good])[("small", "claude", "skill")]

    def test_document_savings_do_not_need_a_baseline(self):
        from src.cli_benchmark.results import _aggregate_repeats

        run = self._make_comp("small", "claude", "skill", 0, 0)
        run.document_savings_pct, run.document_original_tokens = 80.0, 100
        assert _aggregate_repeats([run])[("small", "claude", "skill")]["doc_savings_median"] == 80.0

    def test_doc_savings_aggregated(self):
        from src.cli_benchmark.results import _aggregate_repeats

        runs = [
            self._make_comp("small", "claude", "skill", 10000, 1000, 5000, 400),  # 92%
            self._make_comp("small", "claude", "skill", 10000, 1000, 5000, 500),  # 90%
            self._make_comp("small", "claude", "skill", 10000, 1000, 5000, 600),  # 88%
        ]
        agg = _aggregate_repeats(runs)
        key = ("small", "claude", "skill")
        assert agg[key]["doc_savings_median"] == pytest.approx(90.0, abs=0.1)

    def test_multi_run_table_shows_runs_label(self):
        from src.cli_benchmark.results import BenchmarkReport

        report = BenchmarkReport()
        for _ in range(3):
            from src.cli_benchmark.results import CLIResult, ComparisonResult

            report.add(
                ComparisonResult(
                    corpus_name="small",
                    provider="claude",
                    mode="skill",
                    baseline=CLIResult(input_tokens=10000, total_cost_usd=0.03),
                    compressed=CLIResult(input_tokens=1000, total_cost_usd=0.003),
                )
            )
        table = report.to_table()
        assert "(3 runs)" in table
        assert "median" in table.lower()

    def test_multi_run_table_single_row_per_key(self):
        from src.cli_benchmark.results import BenchmarkReport, CLIResult, ComparisonResult

        report = BenchmarkReport()
        for _ in range(3):
            report.add(
                ComparisonResult(
                    corpus_name="small",
                    provider="claude",
                    mode="skill",
                    baseline=CLIResult(input_tokens=10000, total_cost_usd=0.03),
                    compressed=CLIResult(input_tokens=1000, total_cost_usd=0.003),
                )
            )
        table = report.to_table()
        # Header and footer lines are not counted.
        data_lines = [
            line
            for line in table.splitlines()
            if "small" in line and "Corpus" not in line and not line.startswith("*")
        ]
        assert len(data_lines) == 1


class TestProjectScaffold:
    def test_scaffold_vanilla_creates_corpus(self, tmp_path):
        from src.cli_benchmark.project_scaffold import create_vanilla

        corpus_path = CORPUS_DIR / "small.txt"
        scaffold = create_vanilla(corpus_path, provider="claude")
        try:
            assert (scaffold / "corpus.txt").exists()
            content = (scaffold / "corpus.txt").read_text(encoding="utf-8")
            assert len(content) > 0
        finally:
            import shutil

            shutil.rmtree(scaffold, ignore_errors=True)

    def test_claude_loads_the_server_of_the_scaffold(self, tmp_path):
        from src.cli_benchmark import providers

        (tmp_path / ".mcp.json").write_text("{}")
        with patch.object(providers, "_find_cli", return_value="claude"):
            with_server = providers._build_command("claude", None, tmp_path)
            without = providers._build_command("claude", None, tmp_path / "other")

        assert with_server[with_server.index("--mcp-config") + 1] == str(tmp_path / ".mcp.json")
        assert "--mcp-config" not in without
        assert "--strict-mcp-config" in without  # The servers of the user do not count.

    def test_scaffold_mcp_claude_has_settings(self, tmp_path):
        from src.cli_benchmark.project_scaffold import create_with_mcp

        corpus_path = CORPUS_DIR / "small.txt"
        scaffold = create_with_mcp(corpus_path, provider="claude")
        try:
            settings = scaffold / ".mcp.json"
            assert settings.exists()
            data = json.loads(settings.read_text())
            assert "mcpServers" in data
            assert "token-saver" in data["mcpServers"]
        finally:
            import shutil

            shutil.rmtree(scaffold, ignore_errors=True)

    def test_scaffold_mcp_claude_has_claude_md(self, tmp_path):
        from src.cli_benchmark.project_scaffold import create_with_mcp

        corpus_path = CORPUS_DIR / "small.txt"
        scaffold = create_with_mcp(corpus_path, provider="claude")
        try:
            assert (scaffold / "CLAUDE.md").exists()
            content = (scaffold / "CLAUDE.md").read_text(encoding="utf-8")
            assert "ingest_context" in content
        finally:
            import shutil

            shutil.rmtree(scaffold, ignore_errors=True)

    def test_scaffold_mcp_gemini_has_settings(self, tmp_path):
        from src.cli_benchmark.project_scaffold import create_with_mcp

        corpus_path = CORPUS_DIR / "small.txt"
        scaffold = create_with_mcp(corpus_path, provider="gemini")
        try:
            settings = scaffold / ".gemini" / "settings.json"
            assert settings.exists()
            data = json.loads(settings.read_text())
            assert "mcpServers" in data
        finally:
            import shutil

            shutil.rmtree(scaffold, ignore_errors=True)

    def test_scaffold_mcp_gemini_has_gemini_md(self, tmp_path):
        from src.cli_benchmark.project_scaffold import create_with_mcp

        corpus_path = CORPUS_DIR / "small.txt"
        scaffold = create_with_mcp(corpus_path, provider="gemini")
        try:
            assert (scaffold / "GEMINI.md").exists()
        finally:
            import shutil

            shutil.rmtree(scaffold, ignore_errors=True)

    def test_scaffold_cleanup_removes_dir(self):
        from src.cli_benchmark.project_scaffold import cleanup, create_vanilla

        corpus_path = CORPUS_DIR / "small.txt"
        scaffold = create_vanilla(corpus_path, provider="claude")
        assert scaffold.exists()
        cleanup(scaffold)
        assert not scaffold.exists()

    def test_scaffold_cleanup_nonexistent_is_noop(self, tmp_path):
        from src.cli_benchmark.project_scaffold import cleanup

        ghost = tmp_path / "does_not_exist"
        cleanup(ghost)

    def test_scaffold_mcp_settings_has_command(self, tmp_path):
        from src.cli_benchmark.project_scaffold import create_with_mcp

        corpus_path = CORPUS_DIR / "small.txt"
        scaffold = create_with_mcp(corpus_path, provider="claude")
        try:
            settings_path = scaffold / ".mcp.json"
            data = json.loads(settings_path.read_text())
            server_config = data["mcpServers"]["token-saver"]
            assert "command" in server_config
            assert server_config["command"] == "token-saver-mcp"
        finally:
            import shutil

            shutil.rmtree(scaffold, ignore_errors=True)


class TestRunBenchmarkDryRun:
    def test_dry_run_skill_mode_returns_report(self):
        from src.cli_benchmark.runner import run_benchmark

        report = run_benchmark(
            mode="skill",
            sizes=["small"],
            providers=["claude"],
            corpus_dir=CORPUS_DIR,
            dry_run=True,
        )
        from src.cli_benchmark.results import BenchmarkReport

        assert isinstance(report, BenchmarkReport)

    def test_dry_run_mcp_mode_returns_report(self):
        from src.cli_benchmark.runner import run_benchmark

        report = run_benchmark(
            mode="mcp",
            sizes=["small"],
            providers=["claude"],
            corpus_dir=CORPUS_DIR,
            dry_run=True,
        )
        from src.cli_benchmark.results import BenchmarkReport

        assert isinstance(report, BenchmarkReport)

    def test_dry_run_both_mode_doubles_results(self):
        from src.cli_benchmark.runner import run_benchmark

        report = run_benchmark(
            mode="both",
            sizes=["small"],
            providers=["claude"],
            corpus_dir=CORPUS_DIR,
            dry_run=True,
        )
        assert len(report.results) == 2
        modes = {r.mode for r in report.results}
        assert "skill" in modes
        assert "mcp" in modes

    def test_dry_run_report_has_metadata(self):
        from src.cli_benchmark.runner import run_benchmark

        report = run_benchmark(
            mode="skill",
            sizes=["small"],
            providers=["claude"],
            corpus_dir=CORPUS_DIR,
            dry_run=True,
        )
        assert report.metadata["mode"] == "skill"
        assert report.metadata["dry_run"] is True

    def test_dry_run_all_sizes_produces_multiple_results(self):
        from src.cli_benchmark.runner import run_benchmark

        report = run_benchmark(
            mode="skill",
            providers=["claude"],
            corpus_dir=CORPUS_DIR,
            dry_run=True,
        )
        assert len(report.results) >= 3

    def test_dry_run_includes_providers_that_are_not_installed(self):
        from src.cli_benchmark.runner import run_benchmark

        report = run_benchmark(
            mode="skill",
            sizes=["small"],
            providers=["claude", "gemini"],
            corpus_dir=CORPUS_DIR,
            dry_run=True,
        )
        assert {r.provider for r in report.results} == {"claude", "gemini"}


def test_compressed_size_is_counted_in_tokens_like_the_original():
    """Counting the words of the refined text would report a ratio that is much too high."""
    from src.cli_benchmark.compressor import compress_text
    from src.token_estimation import TokenEstimator

    count_tokens = TokenEstimator().count_tokens
    text = (Path(__file__).parents[1] / "docs/reference/TOKEN_ECONOMY.md").read_text("utf-8")
    result = compress_text(text, refine=True)
    assert result.original_tokens == count_tokens(text)
    assert result.compressed_tokens == count_tokens(result.compressed_text)


@pytest.mark.parametrize(
    ("spelling", "listed"),
    [("claude-opus-4.8", "claude-opus-4-8"), ("claude-sonnet-4.6", "claude-sonnet-4-6")],
)
def test_other_spellings_of_a_model_have_its_prices(spelling, listed):
    from src.cli_benchmark.pricing import PRICING, compute_cost, get_model_rates

    assert get_model_rates(spelling) == PRICING[listed]
    assert compute_cost(spelling, 1_000_000, 0) == PRICING[listed]["input"]


def test_models_with_a_provider_profile_have_their_own_prices():
    from src.cli_benchmark.pricing import get_model_rates, is_known_model, list_priced_models
    from src.provider_profiles import list_provider_profiles

    models = list_priced_models()
    assert "default" not in models and len(models) == len(set(models))
    for profile in list_provider_profiles():
        assert is_known_model(profile["model"])
        assert get_model_rates(profile["model"])["input"] == profile["input_cost_per_million"]
    assert not is_known_model("unknown-model") and not is_known_model("default")
