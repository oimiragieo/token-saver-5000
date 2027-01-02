"""Advice on prompt caching for a combination of model and client."""

from __future__ import annotations

from typing import Any

from .provider_profiles import get_provider_profile

_HARNESS_LABELS = {
    "anthropic_api": "Anthropic API",
    "claude_code": "Claude Code",
    "openai_api": "OpenAI API",
    "codex_cli": "Codex CLI",
    "gemini_api": "Gemini API",
    "gemini_cli": "Gemini CLI",
}

_HARNESS_SOURCES = {
    "anthropic_api": ["provider response"],
    "claude_code": ["provider response", "usage logs"],
    "openai_api": ["provider response"],
    "codex_cli": ["provider response", "verbose cache statistics"],
    "gemini_api": ["provider response"],
    "gemini_cli": ["provider response", "/stats"],
}

_HARNESS_RISKS = {
    "anthropic_api": [
        "A framework can change the order of the tools or the system prompt before it sends the request."
    ],
    "claude_code": [
        "A longer conversation and changed project instructions can change the stable prefix.",
        "The usage data of the provider can be read only from logs or provider responses.",
    ],
    "openai_api": [
        "A different order of system prompt and tools, or added metadata, prevents reuse of the prefix."
    ],
    "codex_cli": [
        "Resuming or compacting a conversation and changing the model can change the stable prefix.",
        "Cache hits are visible only in the raw usage data or in verbose statistics of the client.",
    ],
    "gemini_api": [
        "The authentication mode and the way the prompt is built can change which cache data is visible."
    ],
    "gemini_cli": [
        "The client can put changing metadata in front of the stable prefix.",
        "Some authentication modes do not report the same cache data as the API.",
    ],
}


def _normalize_harness(harness: str) -> str:
    normalized = harness.strip().lower()
    if normalized not in _HARNESS_LABELS:
        raise ValueError(
            f"Unknown harness '{harness}'. Use anthropic_api, claude_code, openai_api, codex_cli, "
            "gemini_api or gemini_cli."
        )
    return normalized


def assess_cache_compatibility(
    *,
    model: str,
    harness: str,
    raw_usage_available: bool = False,
    cli_stats_available: bool = False,
) -> dict[str, Any]:
    """Return the cache fields, risks and recommendations for a model and a client (harness).

    The support level is "supported" when raw usage data or CLI statistics show cache hits, and
    "conditional" otherwise.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("assess_cache_compatibility requires non-empty 'model'")
    if not isinstance(harness, str) or not harness.strip():
        raise ValueError("assess_cache_compatibility requires non-empty 'harness'")
    if not isinstance(raw_usage_available, bool):
        raise ValueError("assess_cache_compatibility requires boolean 'raw_usage_available'")
    if not isinstance(cli_stats_available, bool):
        raise ValueError("assess_cache_compatibility requires boolean 'cli_stats_available'")

    profile = get_provider_profile(model.strip())
    normalized_harness = _normalize_harness(harness)
    acceptable_sources = list(_HARNESS_SOURCES[normalized_harness])
    visibility_available = raw_usage_available or cli_stats_available
    visibility_status = "available" if visibility_available else "missing"
    if raw_usage_available:
        visibility_status = "raw"
    elif cli_stats_available:
        visibility_status = "stats"

    support_level = "supported" if visibility_available else "conditional"
    recommendations = [
        "Keep tool definitions, system instructions and large retrieved context unchanged at the start of the prompt.",
        "Check cache hits with capture_cache_telemetry. Do not infer them from costs.",
    ]
    if normalized_harness in {"codex_cli", "openai_api"} and profile.supports_prompt_cache_key:
        recommendations.append(
            "Use a stable prompt_cache_key for each workflow and prefix, so that repeated requests reach the same cache."
        )
    if normalized_harness == "gemini_cli":
        recommendations.append(
            "Read the number of cached tokens in the output of /stats if the usage data of the provider is not available."
        )
    if normalized_harness == "claude_code":
        recommendations.append(
            "Check that logs or provider responses show cache_read_input_tokens and cache_creation_input_tokens before you rely on prompt caching."
        )

    return {
        "model": profile.model,
        "provider": profile.provider,
        "harness": normalized_harness,
        "harness_label": _HARNESS_LABELS[normalized_harness],
        "support_level": support_level,
        "risk_level": "high" if normalized_harness.endswith("_cli") else "medium",
        "telemetry": {
            "primary_fields": [profile.cache_read_field],
            "acceptable_sources": acceptable_sources,
            "visibility_status": visibility_status,
            "raw_usage_available": raw_usage_available,
            "cli_stats_available": cli_stats_available,
        },
        "risks": list(_HARNESS_RISKS[normalized_harness]),
        "recommendations": recommendations,
    }
