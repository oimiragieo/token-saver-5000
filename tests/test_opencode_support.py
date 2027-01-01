"""Models, cache strategies, prices and the benchmark provider for OpenCode."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch


class TestModelDatabase(unittest.TestCase):
    def setUp(self) -> None:
        from src.constants import KNOWN_MODEL_CONTEXT_WINDOWS, KNOWN_MODEL_COMPRESSION_TRIGGERS

        self.windows = KNOWN_MODEL_CONTEXT_WINDOWS
        self.triggers = KNOWN_MODEL_COMPRESSION_TRIGGERS

    def test_gpt41_in_database(self) -> None:
        assert "gpt-4.1" in self.windows
        assert self.windows["gpt-4.1"] >= 1_000_000

    def test_gpt41_mini_in_database(self) -> None:
        assert "gpt-4.1-mini" in self.windows
        assert self.windows["gpt-4.1-mini"] == 200_000

    def test_gpt41_nano_in_database(self) -> None:
        assert "gpt-4.1-nano" in self.windows
        assert self.windows["gpt-4.1-nano"] == 200_000

    def test_groq_models_in_database(self) -> None:
        assert "groq-llama-4-scout" in self.windows
        assert self.windows["groq-llama-4-scout"] == 512_000
        assert "groq-llama-4-maverick" in self.windows
        assert self.windows["groq-llama-4-maverick"] == 512_000

    def test_grok_models_in_database(self) -> None:
        assert "grok-3" in self.windows
        assert self.windows["grok-3"] == 131_072
        assert "grok-3-mini" in self.windows
        assert self.windows["grok-3-mini"] == 131_072

    def test_claude_opencode_models_in_database(self) -> None:
        for model in ("claude-4-opus", "claude-4-sonnet", "claude-4.5-sonnet", "claude-3.7-sonnet"):
            assert model in self.windows, f"Missing model: {model}"
            assert self.windows[model] == 200_000

    def test_opencode_compression_triggers_95pct(self) -> None:
        models_at_95 = [
            "claude-4-opus",
            "claude-4-sonnet",
            "claude-4.5-sonnet",
            "claude-3.7-sonnet",
            "claude-3.5-sonnet",
            "gpt-4.1",
            "gpt-4.1-mini",
            "gpt-4.1-nano",
            "groq-llama-4-scout",
            "groq-llama-4-maverick",
            "groq-deepseek-r1",
            "groq-qwq",
            "grok-3",
            "grok-3-mini",
        ]
        for model in models_at_95:
            assert model in self.triggers, f"Missing trigger for: {model}"
            assert (
                self.triggers[model] == 0.95
            ), f"Expected 0.95 trigger for {model}, got {self.triggers[model]}"

    def test_o1_pro_trigger_80pct(self) -> None:
        assert "o1-pro" in self.triggers
        assert self.triggers["o1-pro"] == 0.80

    def test_gemini_flash_lite_in_database(self) -> None:
        assert "gemini-2.0-flash-lite" in self.windows
        assert self.windows["gemini-2.0-flash-lite"] == 1_000_000


class TestCacheStrategyAdvisor(unittest.TestCase):
    def setUp(self) -> None:
        from src.cache_strategy_advisor import advise_cache_strategy

        self.advise = advise_cache_strategy

    def test_anthropic_strategy_explicit(self) -> None:
        strategy = self.advise("claude-4-sonnet")
        assert strategy.cache_type == "explicit"
        assert strategy.provider == "anthropic"

    def test_anthropic_strategy_discount_90(self) -> None:
        strategy = self.advise("claude-4-opus")
        assert strategy.cache_discount_pct == 90

    def test_anthropic_supports_cache(self) -> None:
        strategy = self.advise("claude-3.5-sonnet")
        assert strategy.supports_cache is True

    def test_openai_strategy_automatic(self) -> None:
        strategy = self.advise("gpt-4.1")
        assert strategy.cache_type == "automatic"
        assert strategy.provider == "openai"

    def test_openai_discount_comes_from_the_profile_of_the_model(self) -> None:
        assert self.advise("gpt-4.1-mini").cache_discount_pct == 75

    def test_openai_model_without_a_profile_has_the_typical_discount(self) -> None:
        assert self.advise("gpt-4o").cache_discount_pct == 50

    def test_openai_supports_cache(self) -> None:
        strategy = self.advise("gpt-4o")
        assert strategy.supports_cache is True

    def test_gemini_25_strategy_implicit(self) -> None:
        strategy = self.advise("gemini-2.5-flash")
        assert strategy.cache_type == "implicit"
        assert strategy.provider == "google"

    def test_gemini_25_discount_90(self) -> None:
        strategy = self.advise("gemini-2.5-pro")
        assert strategy.cache_discount_pct == 90

    def test_gemini_20_strategy_explicit(self) -> None:
        strategy = self.advise("gemini-2.0-flash")
        assert strategy.cache_type == "explicit"
        assert strategy.cache_discount_pct == 75

    def test_gemini_31_strategy_implicit(self) -> None:
        strategy = self.advise("gemini-3.1-flash")
        assert strategy.cache_type == "implicit"

    def test_groq_strategy_no_cache(self) -> None:
        strategy = self.advise("groq-llama-4-scout")
        assert strategy.supports_cache is False
        assert strategy.provider == "groq"

    def test_groq_cache_type_automatic(self) -> None:
        """The type is "automatic", although the discount is 0 and supports_cache is False."""
        strategy = self.advise("groq-deepseek-r1")
        assert strategy.cache_type == "automatic"
        assert strategy.cache_discount_pct == 0

    def test_grok_strategy_no_cache(self) -> None:
        strategy = self.advise("grok-3")
        assert strategy.supports_cache is False
        assert strategy.provider == "xai"

    def test_grok_cache_type_none(self) -> None:
        strategy = self.advise("grok-3-mini")
        assert strategy.cache_type == "none"

    def test_local_strategy_no_cache(self) -> None:
        strategy = self.advise("local-llama3")
        assert strategy.supports_cache is False
        assert strategy.provider == "local"

    def test_ollama_strategy_no_cache(self) -> None:
        """Ollama models belong to the provider "local"."""
        strategy = self.advise("ollama-mistral")
        assert strategy.supports_cache is False
        assert strategy.provider == "local"

    def test_unknown_strategy_fallback(self) -> None:
        strategy = self.advise("some-weird-model-xyz")
        assert strategy.cache_type == "unknown"
        assert strategy.provider == "unknown"

    def test_strategy_has_tips(self) -> None:
        for model_id in [
            "claude-4-sonnet",
            "gpt-4.1",
            "gemini-2.5-flash",
            "groq-llama-4-scout",
            "grok-3",
            "local-llama3",
            "some-unknown-model",
        ]:
            strategy = self.advise(model_id)
            assert len(strategy.tips) >= 1, f"No tips for {model_id}"

    def test_strategy_has_client_action(self) -> None:
        for model_id in ["claude-4-sonnet", "gpt-4.1", "gemini-2.5-flash", "grok-3"]:
            strategy = self.advise(model_id)
            assert isinstance(strategy.client_action, str)
            assert len(strategy.client_action) > 0, f"Empty client_action for {model_id}"

    def test_strategy_model_field_preserved(self) -> None:
        model_id = "claude-4-opus"
        strategy = self.advise(model_id)
        assert strategy.model == model_id


class TestPricing(unittest.TestCase):
    def setUp(self) -> None:
        from src.cli_benchmark.pricing import PRICING, compute_cost

        self.pricing = PRICING
        self.compute_cost = compute_cost

    def test_gpt41_pricing(self) -> None:
        assert "gpt-4.1" in self.pricing
        assert self.pricing["gpt-4.1"]["input"] == 2.0

    def test_gpt41_output_pricing(self) -> None:
        assert self.pricing["gpt-4.1"]["output"] == 8.0

    def test_gpt41_mini_pricing(self) -> None:
        assert "gpt-4.1-mini" in self.pricing
        assert self.pricing["gpt-4.1-mini"]["input"] == 0.40

    def test_groq_pricing(self) -> None:
        assert "groq-llama-4-scout" in self.pricing
        assert self.pricing["groq-llama-4-scout"]["input"] == 0.11

    def test_groq_maverick_pricing(self) -> None:
        assert "groq-llama-4-maverick" in self.pricing
        assert self.pricing["groq-llama-4-maverick"]["input"] == 0.50

    def test_grok_pricing(self) -> None:
        assert "grok-3" in self.pricing
        assert self.pricing["grok-3"]["input"] == 3.0

    def test_grok_mini_pricing(self) -> None:
        assert "grok-3-mini" in self.pricing
        assert self.pricing["grok-3-mini"]["input"] == 0.30

    def test_o1_pro_pricing(self) -> None:
        assert "o1-pro" in self.pricing
        assert self.pricing["o1-pro"]["input"] == 150.0

    def test_compute_cost_gpt41(self) -> None:
        # 1 million input tokens at $2.00 per million
        cost = self.compute_cost("gpt-4.1", 1_000_000, 0)
        assert abs(cost - 2.0) < 0.001

    def test_groq_cache_read_zero(self) -> None:
        assert self.pricing["groq-llama-4-scout"]["cache_read"] == 0.0
        assert self.pricing["groq-llama-4-maverick"]["cache_read"] == 0.0

    def test_grok_cache_read_zero(self) -> None:
        assert self.pricing["grok-3"]["cache_read"] == 0.0
        assert self.pricing["grok-3-mini"]["cache_read"] == 0.0


class TestBenchmarkProvider(unittest.TestCase):
    def test_opencode_is_available_check_found(self) -> None:
        with patch("src.cli_benchmark.providers.shutil.which", return_value="/usr/bin/opencode"):
            from src.cli_benchmark.providers import is_available

            assert is_available("opencode") is True

    def test_opencode_is_available_check_not_found(self) -> None:
        with patch("src.cli_benchmark.providers.shutil.which", return_value=None):
            from src.cli_benchmark.providers import is_available

            assert is_available("opencode") is False

    def test_opencode_build_command_base(self) -> None:
        with patch("src.cli_benchmark.providers._find_cli", return_value="/usr/bin/opencode"):
            from src.cli_benchmark.providers import _build_command

            cmd = _build_command("opencode", None)
            assert cmd[0] == "/usr/bin/opencode"
            assert "run" in cmd
            assert "--format" in cmd
            assert "json" in cmd

    def test_opencode_build_command_with_model(self) -> None:
        with patch("src.cli_benchmark.providers._find_cli", return_value="/usr/bin/opencode"):
            from src.cli_benchmark.providers import _build_command

            cmd = _build_command("opencode", "gpt-4.1")
            assert "--model" in cmd
            assert "gpt-4.1" in cmd

    def test_opencode_build_command_missing_binary_raises(self) -> None:
        with patch("src.cli_benchmark.providers._find_cli", return_value=None):
            from src.cli_benchmark.providers import _build_command

            with self.assertRaises(RuntimeError):
                _build_command("opencode", None)

    def test_unknown_provider_is_not_available(self) -> None:
        from src.cli_benchmark.providers import is_available

        assert is_available("notareal_provider") is False

    def test_runner_accepts_model_opencode(self) -> None:
        import inspect
        from src.cli_benchmark.runner import run_benchmark

        sig = inspect.signature(run_benchmark)
        assert "model_opencode" in sig.parameters


class TestMCPCacheStrategyTool(unittest.TestCase):
    def test_tool_registered_in_schema(self) -> None:
        from src.handlers.mcp_core import setup_mcp_tools

        tools = setup_mcp_tools()
        names = {t.name for t in tools}
        assert "advise_cache_strategy" in names

    def test_tool_schema_has_model_id_required(self) -> None:
        from src.handlers.mcp_core import setup_mcp_tools

        tools = setup_mcp_tools()
        tool = next(t for t in tools if t.name == "advise_cache_strategy")
        assert "model_id" in tool.inputSchema.get("required", [])

    def _call_handler_sync(self, model_id: str) -> dict:
        import asyncio
        from src.handlers.token_optimization_handlers import handle_advise_cache_strategy

        async def _inner() -> dict:
            result = await handle_advise_cache_strategy({}, {"model_id": model_id})
            return json.loads(result)

        return asyncio.run(_inner())

    def test_handler_returns_anthropic_strategy(self) -> None:
        data = self._call_handler_sync("claude-4-sonnet")
        assert data["status"] == "success"
        assert data["provider"] == "anthropic"
        assert data["cache_type"] == "explicit"

    def test_handler_returns_openai_strategy(self) -> None:
        data = self._call_handler_sync("gpt-4.1")
        assert data["status"] == "success"
        assert data["provider"] == "openai"
        assert data["supports_cache"] is True

    def test_handler_returns_groq_strategy(self) -> None:
        data = self._call_handler_sync("groq-llama-4-scout")
        assert data["status"] == "success"
        assert data["provider"] == "groq"
        assert data["supports_cache"] is False


if __name__ == "__main__":
    unittest.main()
