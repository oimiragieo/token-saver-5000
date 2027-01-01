"""Support for the Codex CLI.

- parsing of the output of `codex exec --json`
- context windows, compression triggers and prices of the Codex models
- detection of the program, its command line and dry runs
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

# `codex exec --json` prints one JSON object per line, and each line is an event. The event
# turn.completed contains the usage, and item.completed with agent_message the answer.
CODEX_JSONL_FIXTURE = """{"type":"thread.started","session_id":"sess_123"}
{"type":"turn.started"}
{"type":"item.started","id":"item_1","details":{"type":"agent_message"}}
{"type":"item.updated","id":"item_1","details":{"type":"agent_message","content":[{"type":"output_text","text":"Here are the concepts..."}]}}
{"type":"item.completed","id":"item_1","details":{"type":"agent_message","content":[{"type":"output_text","text":"Here are the concepts..."}]}}
{"type":"turn.completed","usage":{"input_tokens":15000,"cached_input_tokens":8000,"output_tokens":500}}"""


class TestParseCodexJsonl:
    def test_parse_codex_jsonl(self):
        from src.cli_benchmark.providers import _parse_codex_result

        result = _parse_codex_result(CODEX_JSONL_FIXTURE)
        assert result.provider == "codex"
        assert result.input_tokens == 15000
        assert result.output_tokens == 500
        assert result.cache_read_tokens == 8000

    def test_parse_codex_extracts_response(self):
        """The answer is the text of the event item.completed."""
        from src.cli_benchmark.providers import _parse_codex_result

        result = _parse_codex_result(CODEX_JSONL_FIXTURE)
        assert "Here are the concepts..." in result.raw_response

    def test_parse_codex_empty_output(self):
        """Empty output gives zeros instead of an exception."""
        from src.cli_benchmark.providers import _parse_codex_result

        result = _parse_codex_result("")
        assert result.provider == "codex"
        assert result.input_tokens == 0
        assert result.output_tokens == 0
        assert result.cache_read_tokens == 0
        assert result.raw_response == ""

    def test_parse_codex_no_turn_completed(self):
        """Without the event turn.completed all token counts are zero."""
        from src.cli_benchmark.providers import _parse_codex_result

        partial_jsonl = (
            '{"type":"thread.started","session_id":"sess_x"}\n'
            '{"type":"turn.started"}\n'
            '{"type":"item.completed","id":"i1","details":{"type":"agent_message",'
            '"content":[{"type":"output_text","text":"hello"}]}}'
        )
        result = _parse_codex_result(partial_jsonl)
        assert result.input_tokens == 0
        assert result.output_tokens == 0
        # The answer does not depend on the event turn.completed.
        assert "hello" in result.raw_response

    def test_parse_codex_cost_is_non_negative(self):
        from src.cli_benchmark.providers import _parse_codex_result

        result = _parse_codex_result(CODEX_JSONL_FIXTURE)
        assert result.total_cost_usd >= 0.0

    def test_parse_codex_model_name(self):
        """The output does not name the model, so the default model is recorded."""
        from src.cli_benchmark.providers import _parse_codex_result

        result = _parse_codex_result(CODEX_JSONL_FIXTURE)
        assert result.model == "gpt-5.1-codex"

    def test_parse_codex_invalid_json_lines_skipped(self):
        from src.cli_benchmark.providers import _parse_codex_result

        mixed = (
            "not json at all\n"
            '{"type":"turn.completed","usage":{"input_tokens":100,"cached_input_tokens":0,"output_tokens":10}}\n'
            "also not json"
        )
        result = _parse_codex_result(mixed)
        assert result.input_tokens == 100
        assert result.output_tokens == 10


class TestCodexModelsInDatabase:
    def test_gpt_5_1_codex_in_database(self):
        from src.constants import KNOWN_MODEL_CONTEXT_WINDOWS

        assert "gpt-5.1-codex" in KNOWN_MODEL_CONTEXT_WINDOWS

    def test_codex_mini_in_database(self):
        from src.constants import KNOWN_MODEL_CONTEXT_WINDOWS

        assert "codex-mini" in KNOWN_MODEL_CONTEXT_WINDOWS

    def test_gpt_5_1_codex_context_window(self):
        from src.constants import KNOWN_MODEL_CONTEXT_WINDOWS

        assert KNOWN_MODEL_CONTEXT_WINDOWS["gpt-5.1-codex"] == 200_000

    def test_codex_mini_context_window(self):
        from src.constants import KNOWN_MODEL_CONTEXT_WINDOWS

        assert KNOWN_MODEL_CONTEXT_WINDOWS["codex-mini"] == 200_000


class TestCodexCompressionTriggers:
    def test_gpt_5_1_codex_trigger(self):
        from src.constants import KNOWN_MODEL_COMPRESSION_TRIGGERS

        assert "gpt-5.1-codex" in KNOWN_MODEL_COMPRESSION_TRIGGERS
        assert KNOWN_MODEL_COMPRESSION_TRIGGERS["gpt-5.1-codex"] == pytest.approx(0.80)

    def test_codex_mini_trigger(self):
        from src.constants import KNOWN_MODEL_COMPRESSION_TRIGGERS

        assert "codex-mini" in KNOWN_MODEL_COMPRESSION_TRIGGERS
        assert KNOWN_MODEL_COMPRESSION_TRIGGERS["codex-mini"] == pytest.approx(0.80)

    def test_o3_trigger(self):
        from src.constants import KNOWN_MODEL_COMPRESSION_TRIGGERS

        assert "o3" in KNOWN_MODEL_COMPRESSION_TRIGGERS
        assert KNOWN_MODEL_COMPRESSION_TRIGGERS["o3"] == pytest.approx(0.80)

    def test_o4_mini_trigger(self):
        from src.constants import KNOWN_MODEL_COMPRESSION_TRIGGERS

        assert "o4-mini" in KNOWN_MODEL_COMPRESSION_TRIGGERS
        assert KNOWN_MODEL_COMPRESSION_TRIGGERS["o4-mini"] == pytest.approx(0.80)


class TestCodexPricing:
    def test_codex_pricing_exists(self):
        from src.cli_benchmark.pricing import PRICING

        assert "gpt-5.1-codex" in PRICING

    def test_codex_mini_pricing_exists(self):
        from src.cli_benchmark.pricing import PRICING

        assert "codex-mini" in PRICING

    def test_codex_pricing_computation(self):
        from src.cli_benchmark.pricing import compute_cost

        # 1 million input tokens at $1.25 and 1 million output tokens at $10.00
        cost = compute_cost("gpt-5.1-codex", 1_000_000, 1_000_000)
        assert abs(cost - 11.25) < 0.001

    def test_codex_mini_pricing_computation(self):
        from src.cli_benchmark.pricing import compute_cost

        # 1 million input tokens at $1.50 and 1 million output tokens at $6.00
        cost = compute_cost("codex-mini", 1_000_000, 1_000_000)
        assert abs(cost - 7.50) < 0.001

    def test_codex_cache_read_pricing(self):
        """Reading from the cache costs 10% of the input price."""
        from src.cli_benchmark.pricing import PRICING

        rates = PRICING["gpt-5.1-codex"]
        assert rates["cache_read"] == pytest.approx(0.125)

    def test_codex_mini_cache_read_pricing(self):
        """Reading from the cache costs 25% of the input price."""
        from src.cli_benchmark.pricing import PRICING

        rates = PRICING["codex-mini"]
        assert rates["cache_read"] == pytest.approx(0.375)


class TestCodexIsAvailable:
    def test_codex_is_available_check_present(self):
        from src.cli_benchmark.providers import is_available

        with patch("src.cli_benchmark.providers._find_cli", return_value="/usr/bin/codex"):
            assert is_available("codex") is True

    def test_codex_is_available_check_absent(self):
        from src.cli_benchmark.providers import is_available

        with patch("src.cli_benchmark.providers._find_cli", return_value=None):
            assert is_available("codex") is False

    def test_codex_does_not_affect_other_providers(self):
        from src.cli_benchmark.providers import is_available

        with patch("src.cli_benchmark.providers._find_cli", return_value="/usr/bin/claude"):
            assert is_available("claude") is True
            assert is_available("gemini") is True


class TestCodexBuildCommand:
    def test_codex_build_command_no_model(self):
        from src.cli_benchmark.providers import _build_command

        with patch("src.cli_benchmark.providers._find_cli", return_value="/usr/local/bin/codex"):
            cmd = _build_command("codex", None)

        assert cmd[0] == "/usr/local/bin/codex"
        assert "exec" in cmd
        assert "--json" in cmd
        assert "--dangerously-bypass-approvals-and-sandbox" in cmd

    def test_codex_build_command_with_model(self):
        from src.cli_benchmark.providers import _build_command

        with patch("src.cli_benchmark.providers._find_cli", return_value="/usr/local/bin/codex"):
            cmd = _build_command("codex", "codex-mini")

        assert "--model" in cmd
        assert "codex-mini" in cmd

    def test_codex_build_command_raises_when_not_found(self):
        from src.cli_benchmark.providers import _build_command

        with patch("src.cli_benchmark.providers._find_cli", return_value=None):
            with pytest.raises(RuntimeError, match="codex CLI not found"):
                _build_command("codex", None)


class TestCodexDryRun:
    def test_codex_dry_run(self):
        """A dry run reports zero tokens and no cost."""
        from src.cli_benchmark.providers import run_prompt

        with patch("src.cli_benchmark.providers._find_cli", return_value="/usr/local/bin/codex"):
            result = run_prompt("codex", "Summarize this.", model="gpt-5.1-codex", dry_run=True)

        assert result.is_dry_run is True
        assert result.provider == "codex"
        assert result.input_tokens == 0
        assert result.total_cost_usd == 0.0

    def test_codex_dry_run_preserves_model(self):
        from src.cli_benchmark.providers import run_prompt

        with patch("src.cli_benchmark.providers._find_cli", return_value="/usr/local/bin/codex"):
            result = run_prompt("codex", "Hello", model="codex-mini", dry_run=True)

        assert result.model == "codex-mini"


def test_codex_cost_counts_cached_tokens_once_and_uses_the_model():
    from src.cli_benchmark.pricing import compute_cost
    from src.cli_benchmark.providers import _parse_codex_result

    result = _parse_codex_result(CODEX_JSONL_FIXTURE, "codex-mini")

    assert result.model == "codex-mini"
    assert result.total_cost_usd == compute_cost("codex-mini", 7000, 500, 8000)
