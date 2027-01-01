import pytest

from src.cli_benchmark.pricing import PRICING
from src.provider_profiles import _PROFILES, get_provider_profile, list_provider_profiles


def test_get_provider_profile_returns_known_model():
    profile = get_provider_profile("claude-sonnet-4.6")

    assert profile.model == "claude-sonnet-4.6"
    assert profile.provider == "anthropic"
    assert profile.cache_read_field == "cache_read_input_tokens"
    assert profile.input_cost_per_million > 0


def test_provider_profile_supports_alias_lookup():
    profile = get_provider_profile("gpt-5.4")

    assert profile.provider == "openai"
    assert profile.cache_read_field == "cached_tokens"


def test_provider_profile_supports_gemini_3_alias_lookup():
    profile = get_provider_profile("gemini-3")

    assert profile.provider == "google"
    assert profile.model == "gemini-3.1-pro-preview"
    assert profile.cache_read_field == "cachedContentTokenCount"


def test_provider_profile_supports_codex_alias_lookup():
    profile = get_provider_profile("gpt-5.3-codex")

    assert profile.provider == "openai"
    assert profile.model == "gpt-5.4"
    assert profile.cache_read_field == "cached_tokens"
    assert profile.supports_prompt_cache_key is True


def test_provider_profile_exposes_cache_threshold_guidance():
    profile = get_provider_profile("gpt-5.4")

    assert profile.minimum_cacheable_tokens >= 1024
    assert profile.cache_token_increment > 0


def test_unknown_model_raises_value_error():
    with pytest.raises(ValueError, match="Unknown model"):
        get_provider_profile("totally-unknown-model")


def test_list_provider_profiles_includes_multiple_providers():
    profiles = list_provider_profiles()
    providers = {profile["provider"] for profile in profiles}

    assert {"anthropic", "openai", "google"} <= providers


# ---------------------------------------------------------------------------
# Smaller models of each provider
# ---------------------------------------------------------------------------


def test_gemini_flash_is_cheaper_than_pro():
    pro = get_provider_profile("gemini-3.1-pro-preview")
    flash = get_provider_profile("gemini-3.1-flash")
    assert flash.provider == "google"
    assert flash.input_cost_per_million < pro.input_cost_per_million


def test_gemini_auto_priced_between_pro_and_flash():
    pro = get_provider_profile("gemini-3.1-pro-preview")
    flash = get_provider_profile("gemini-3.1-flash")
    auto = get_provider_profile("gemini-auto")
    assert auto.provider == "google"
    assert flash.input_cost_per_million <= auto.input_cost_per_million <= pro.input_cost_per_million


def test_gemini_flash_alias_resolves():
    # Generation at the time of the last price update.
    assert get_provider_profile("gemini-flash").model == "gemini-3.5-flash"
    assert get_provider_profile("gemini-3.5").model == "gemini-3.5-flash"
    # The id "gemini-3.1-flash" still works and has the price of 2.5 Flash.
    assert get_provider_profile("gemini-2.5-flash").model == "gemini-2.5-flash"
    assert get_provider_profile("gemini-3.1-flash").model == "gemini-2.5-flash"


def test_gpt5_mini_cheaper_than_full():
    full = get_provider_profile("gpt-5.4")
    mini = get_provider_profile("gpt-5.4-mini")
    assert mini.provider == "openai"
    assert mini.input_cost_per_million < full.input_cost_per_million
    assert mini.supports_prompt_cache_key is True


def test_gpt41_mini_cheaper_than_full():
    full = get_provider_profile("gpt-4.1")
    mini = get_provider_profile("gpt-4.1-mini")
    assert mini.provider == "openai"
    assert mini.input_cost_per_million < full.input_cost_per_million


def test_mini_aliases_resolve():
    assert get_provider_profile("gpt-5-mini").model == "gpt-5.4-mini"
    assert get_provider_profile("gpt-4o-mini").model == "gpt-4.1-mini"


# ---------------------------------------------------------------------------
# Claude Opus 4.7 — flagship model, 1M-token context.
# ---------------------------------------------------------------------------


def test_opus_4_7_is_registered():
    profile = get_provider_profile("claude-opus-4.7")
    assert profile.provider == "anthropic"
    assert profile.model == "claude-opus-4.7"
    assert profile.input_cost_per_million == 5.0
    assert profile.output_cost_per_million == 25.0
    assert profile.context_window == 1_000_000


def test_opus_4_7_aliases_resolve():
    # Names without a minor version select the newest Opus profile.
    assert get_provider_profile("claude-opus").model == "claude-opus-4.8"
    assert get_provider_profile("claude-opus-4").model == "claude-opus-4.8"
    # Hyphenated 4.7 (MCP _meta.model convention in some clients) stays pinned.
    assert get_provider_profile("claude-opus-4-7").model == "claude-opus-4.7"


def test_opus_4_6_still_resolves_with_hyphen_alias():
    """Pinned 4.6 users keep working."""
    assert get_provider_profile("claude-opus-4-6").model == "claude-opus-4.6"
    assert get_provider_profile("claude-opus-4.6").model == "claude-opus-4.6"


# ---------------------------------------------------------------------------
# GPT-5.6 models: Sol, Terra and Luna
# ---------------------------------------------------------------------------


def test_gpt_5_6_family_registered():
    sol = get_provider_profile("gpt-5.6-sol")
    terra = get_provider_profile("gpt-5.6-terra")
    luna = get_provider_profile("gpt-5.6-luna")
    for p in (sol, terra, luna):
        assert p.provider == "openai"
        assert p.cache_read_field == "cached_tokens"
        assert p.context_window == 1_050_000
        assert p.supports_prompt_cache_key is True
    # Prices per million tokens in US dollars.
    assert (sol.input_cost_per_million, sol.output_cost_per_million) == (5.5, 33.0)
    assert sol.cached_input_cost_per_million == 0.55
    assert (terra.input_cost_per_million, terra.output_cost_per_million) == (2.0, 12.0)
    assert (luna.input_cost_per_million, luna.output_cost_per_million) == (0.2, 1.2)
    assert terra.cached_input_cost_per_million == 0.20
    assert luna.cached_input_cost_per_million == 0.02
    # Tier ordering: Sol > Terra > Luna on input and output price.
    assert luna.input_cost_per_million < terra.input_cost_per_million < sol.input_cost_per_million
    assert (
        luna.output_cost_per_million < terra.output_cost_per_million < sol.output_cost_per_million
    )


def test_gpt_5_6_alias_resolves_to_sol():
    # The name without a variant selects Sol.
    assert get_provider_profile("gpt-5.6").model == "gpt-5.6-sol"
    assert get_provider_profile("gpt-5-6").model == "gpt-5.6-sol"
    assert get_provider_profile("gpt-5-6-terra").model == "gpt-5.6-terra"
    assert get_provider_profile("gpt-5-6-luna").model == "gpt-5.6-luna"


# ---------------------------------------------------------------------------
# Minimum number of tokens that a provider caches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model,expected_minimum",
    [
        # Anthropic.
        ("claude-fable-5", 512),
        ("claude-opus-4.8", 1024),
        ("claude-opus-4.7", 2048),
        ("claude-opus-4.6", 4096),
        ("claude-sonnet-5", 1024),
        ("claude-sonnet-4.6", 1024),
        ("claude-haiku-4.5", 4096),
        # OpenAI: 1024 for every model.
        ("gpt-5.4", 1024),
        ("gpt-4.1", 1024),
        ("gpt-5.4-mini", 1024),
        ("gpt-4.1-mini", 1024),
        ("gpt-5.5", 1024),
        ("gpt-5.6-sol", 1024),
        ("gpt-5.6-terra", 1024),
        ("gpt-5.6-luna", 1024),
        # Gemini: depends on the model.
        ("gemini-3.1-pro-preview", 4096),
        ("gemini-3.5-flash", 4096),
        ("gemini-2.5-flash", 2048),
        ("gemini-auto", 4096),
    ],
)
def test_minimum_cacheable_tokens_matches_verified_provider_docs(model, expected_minimum):
    profile = get_provider_profile(model)
    assert profile.minimum_cacheable_tokens == expected_minimum


def test_claude_mythos_5_minimum_cacheable_tokens_is_unverified_placeholder():
    # The provider does not publish this value; the profile contains an assumption.
    profile = get_provider_profile("claude-mythos-5")
    assert profile.minimum_cacheable_tokens == 1024


def test_gpt_5_5_instant_profile():
    profile = get_provider_profile("gpt-5.5-instant")
    assert profile.provider == "openai"
    assert profile.model == "gpt-5.5-instant"
    assert profile.context_window == 1_000_000
    assert profile.input_cost_per_million == 2.50
    assert profile.output_cost_per_million == 15.0
    assert profile.cached_input_cost_per_million == 0.25

    # Check aliases
    assert get_provider_profile("instant").model == "gpt-5.5-instant"
    assert get_provider_profile("chatgpt-instant").model == "gpt-5.5-instant"


def test_both_price_tables_agree():
    """Reports and recommendations must not use different prices for the same model."""
    profiles = {model.replace(".", "-"): model for model in _PROFILES}
    shared = {m: profiles[m.replace(".", "-")] for m in PRICING if m.replace(".", "-") in profiles}

    assert len(shared) >= 8
    for model, name in shared.items():
        profile = _PROFILES[name]
        assert PRICING[model] == {
            "input": profile.input_cost_per_million,
            "output": profile.output_cost_per_million,
            "cache_read": profile.cached_input_cost_per_million,
        }, model
