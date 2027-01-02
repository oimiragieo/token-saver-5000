"""Prices of models and the cost of token counts."""

from __future__ import annotations

from ..provider_profiles import get_provider_profile, list_provider_profiles

# Monthly price in USD of one seat of the hosted Pro plan, for comparison in reports.
PRO_PLAN_PRICE = 49.0

# Prices in USD per million tokens. The Claude, GPT-4o, GPT-4.1, GPT-5.1 Codex, Gemini 3.1 Pro and
# Gemini 3.5 Flash prices were compared with OpenRouter on 2027-01-01. The other models are not
# listed there or are sold by several providers, so check their price before you rely on it.
PRICING: dict[str, dict[str, float]] = {
    "claude-fable-5": {"input": 10.0, "output": 50.0, "cache_read": 1.0},
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0, "cache_read": 0.30},
    "claude-opus-4-8": {"input": 5.0, "output": 25.0, "cache_read": 0.50},
    "claude-opus-4-6": {"input": 5.0, "output": 25.0, "cache_read": 0.50},
    "claude-haiku-4-5": {"input": 1.0, "output": 5.0, "cache_read": 0.10},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.0, "cache_read": 0.125},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50, "cache_read": 0.03},
    # Rates for prompts of up to 200K tokens.
    "gemini-3.1-pro": {"input": 2.0, "output": 12.0, "cache_read": 0.20},
    "gemini-3.1-flash": {"input": 0.30, "output": 2.50, "cache_read": 0.03},
    "gemini-3.5-flash": {"input": 1.50, "output": 9.0, "cache_read": 0.15},
    "gpt-4o": {"input": 2.50, "output": 10.0, "cache_read": 1.25},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60, "cache_read": 0.075},
    "gpt-5.1-codex": {"input": 1.25, "output": 10.0, "cache_read": 0.125},
    "codex-mini": {"input": 1.50, "output": 6.0, "cache_read": 0.375},
    "gpt-4.1": {"input": 2.0, "output": 8.0, "cache_read": 0.50},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60, "cache_read": 0.10},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40, "cache_read": 0.025},
    "o1-pro": {"input": 150.0, "output": 600.0, "cache_read": 0.0},
    "groq-llama-4-scout": {"input": 0.11, "output": 0.34, "cache_read": 0.0},
    "groq-llama-4-maverick": {"input": 0.50, "output": 2.0, "cache_read": 0.0},
    "groq-deepseek-r1": {"input": 0.75, "output": 0.99, "cache_read": 0.0},
    "grok-3": {"input": 3.0, "output": 15.0, "cache_read": 0.0},
    "grok-3-mini": {"input": 0.30, "output": 0.50, "cache_read": 0.0},
    # Used for a model that is not listed.
    "default": {"input": 3.0, "output": 15.0, "cache_read": 0.30},
}


def compute_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> float:
    """Return the cost in USD of the given token counts."""
    rates = get_model_rates(model)
    cost = (
        input_tokens * rates["input"]
        + output_tokens * rates["output"]
        + cache_read_tokens * rates.get("cache_read", 0.0)
    ) / 1_000_000
    return round(cost, 6)


def get_model_rates(model: str) -> dict[str, float]:
    """Return the prices of a model, or the default prices for an unknown model."""
    if model in PRICING:
        return PRICING[model]
    try:
        profile = get_provider_profile(model)
    except ValueError:
        return PRICING["default"]
    return {
        "input": profile.input_cost_per_million,
        "output": profile.output_cost_per_million,
        "cache_read": profile.cached_input_cost_per_million,
    }


def is_known_model(model: str) -> bool:
    """Return whether the prices of a model are known."""
    return model != "default" and get_model_rates(model) is not PRICING["default"]


def list_priced_models() -> list[str]:
    """Return the names of the models with known prices, without other spellings of a name."""
    names = PRICING.keys() - {"default"}
    spellings = {name.replace(".", "-") for name in names}
    profiles = {profile["model"] for profile in list_provider_profiles()}
    return sorted(names | {name for name in profiles if name.replace(".", "-") not in spellings})
