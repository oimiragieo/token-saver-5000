"""Advice on prompt caching for the provider of a model.

``client_config`` derives the provider from the start of the model name. ``provider_profiles`` holds
the prices and the minimum cacheable length of each model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .client_config import _detect_provider
from .provider_profiles import get_provider_profile


@dataclass
class CacheStrategy:
    """Advice on prompt caching for a model."""

    provider: str
    model: str
    cache_type: str  # "explicit", "automatic", "implicit", "none", "unknown"
    min_prefix_tokens: int  # shortest prefix that the provider caches
    cache_discount_pct: int  # discount on the input price for cached tokens, in percent
    ttl_description: str  # lifetime of a cache entry
    client_action: str  # what the client must do to use the cache
    tips: list[str]
    supports_cache: bool


def _gemini_caches_automatically(model_id: str) -> bool:
    """Return whether the Gemini version is 2.5 or later. A name without a version is current."""
    version = re.search(r"(\d+)(?:[.-](\d)(?!\d))?", model_id)
    return version is None or (int(version[1]), int(version[2] or 0)) >= (2, 5)


def advise_cache_strategy(model_id: str) -> CacheStrategy:
    """Return advice on prompt caching for a model.

    The minimum prefix and the discount come from the profile of the model. A model without a
    profile gets the typical values of its provider. A model name without a known provider gives a
    strategy with the provider ``"unknown"``.
    """
    strategy = _provider_strategy(model_id)
    try:
        profile = get_provider_profile(model_id.lower())
    except ValueError:
        return strategy
    if not strategy.supports_cache or profile.provider != strategy.provider:
        return strategy
    price = profile.cached_input_cost_per_million / profile.input_cost_per_million
    return replace(
        strategy,
        min_prefix_tokens=profile.minimum_cacheable_tokens,
        cache_discount_pct=round((1 - price) * 100),
    )


def _provider_strategy(model_id: str) -> CacheStrategy:
    """Return the advice for the provider of a model, with typical values for the numbers."""
    provider = _detect_provider(model_id)

    if provider == "anthropic":
        return CacheStrategy(
            provider="anthropic",
            model=model_id,
            cache_type="explicit",
            min_prefix_tokens=1024,
            cache_discount_pct=90,
            ttl_description="The provider sets the lifetime of a cache entry",
            client_action=(
                "Add cache_control markers to content that does not change, such as the system "
                "prompt."
            ),
            tips=[
                "Place content that does not change, such as instructions and examples, before content that changes",
                "Keep the tool definitions in the same order in every request",
                "A cache entry is reused only when the prefix is identical",
                "Writing to the cache costs more than regular input, and reading from it costs less",
                "The minimum length of a prefix depends on the model. get_provider_profile returns it",
                "Use capture_cache_telemetry to check whether a request used the cache",
            ],
            supports_cache=True,
        )

    if provider == "openai":
        return CacheStrategy(
            provider="openai",
            model=model_id,
            cache_type="automatic",
            min_prefix_tokens=1024,
            cache_discount_pct=50,
            ttl_description="The provider removes cache entries automatically",
            client_action=(
                "No action is required. Prefixes of 1024 tokens or more are cached automatically."
            ),
            tips=[
                "Place the system prompt and the tool definitions at the start of the prompt",
                "Place content that changes, such as user input, at the end of the prompt",
                "Above 1024 tokens, the cached length grows in steps of 128 tokens",
                "The discount on cached tokens depends on the model. get_provider_profile returns it",
                "Use the same prompt_cache_key for requests of the same workflow",
                "Use capture_cache_telemetry to check whether a request used the cache",
            ],
            supports_cache=True,
        )

    if provider == "google":
        if _gemini_caches_automatically(model_id):
            return CacheStrategy(
                provider="google",
                model=model_id,
                cache_type="implicit",
                min_prefix_tokens=0,
                cache_discount_pct=90,
                ttl_description="The provider removes cache entries automatically",
                client_action=(
                    "No action is required. Gemini 2.5 and later versions cache prefixes automatically."
                ),
                tips=[
                    "Place large content that does not change at the start of the prompt",
                    "Keep the start of the prompt identical between requests",
                    "The minimum length of a prefix depends on the model. get_provider_profile returns it",
                    "The usage data of a response reports cached tokens in cachedContentTokenCount",
                    "Use capture_cache_telemetry to check whether a request used the cache",
                ],
                supports_cache=True,
            )
        return CacheStrategy(
            provider="google",
            model=model_id,
            cache_type="explicit",
            min_prefix_tokens=4096,
            cache_discount_pct=75,
            ttl_description="The client sets the lifetime of a cache entry",
            client_action=(
                "Create a cache entry through the API of the provider for large content that does "
                "not change."
            ),
            tips=[
                "A cache entry must exist before a request can refer to it",
                "Cache large reference documents that do not change between requests",
                "Use capture_cache_telemetry to check whether a request used the cache",
            ],
            supports_cache=True,
        )

    if provider == "groq":
        return CacheStrategy(
            provider="groq",
            model=model_id,
            cache_type="automatic",
            min_prefix_tokens=0,
            cache_discount_pct=0,
            ttl_description="No data on the lifetime of cache entries",
            client_action=(
                "No action is available. Reduce the size of the prompt to lower the cost."
            ),
            tips=[
                "This server has no prompt cache data for Groq",
                "Use recommend_compression to find the smallest profile that meets a quality floor",
                "Use the compression profile minimal or summary for the smallest skeletons",
                "See the documentation of the provider for the models that support prompt caching",
            ],
            supports_cache=False,
        )

    if provider == "xai":
        return CacheStrategy(
            provider="xai",
            model=model_id,
            cache_type="none",
            min_prefix_tokens=0,
            cache_discount_pct=0,
            ttl_description="No data on the lifetime of cache entries",
            client_action=(
                "No action is available. Reduce the size of the prompt to lower the cost."
            ),
            tips=[
                "This server has no prompt cache data for xAI",
                "Use the compression profile minimal or summary for the smallest skeletons",
                "See the documentation of the provider for the models that support prompt caching",
            ],
            supports_cache=False,
        )

    if provider == "local":
        return CacheStrategy(
            provider="local",
            model=model_id,
            cache_type="none",
            min_prefix_tokens=0,
            cache_discount_pct=0,
            ttl_description="N/A (local inference)",
            client_action="No action is required. This server has no prompt cache data for local models.",
            tips=[
                "A smaller prompt has fewer tokens for the model to process",
                "Use compression to fit more content into the context window of the model",
                "Pass context_window_tokens to configure_for_client to get a ratio for the window of the model",
                "Use the compression profile minimal or summary for the smallest skeletons",
            ],
            supports_cache=False,
        )

    return CacheStrategy(
        provider="unknown",
        model=model_id,
        cache_type="unknown",
        min_prefix_tokens=1024,
        cache_discount_pct=0,
        ttl_description="Unknown",
        client_action="See the documentation of the provider for its support of prompt caching.",
        tips=[
            "Place content that does not change at the start of the prompt",
            "Use compression to reduce the number of input tokens",
        ],
        supports_cache=False,
    )
