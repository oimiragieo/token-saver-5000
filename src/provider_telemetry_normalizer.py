"""Conversion of the cache telemetry of different providers to the same fields."""

from __future__ import annotations

from typing import Any


def _nested(data: dict[str, Any], key: str) -> dict[str, Any]:
    """Return the dictionary under a key, or an empty one if the value has another type."""
    value = data.get(key)
    return value if isinstance(value, dict) else {}


def normalize_cache_telemetry(telemetry: dict[str, Any]) -> dict[str, Any]:
    """Return the cache telemetry as a flat dictionary with the same keys for every provider.

    Missing values become 0, False, ``"unknown"`` or ``"unvalidated"``.
    """
    if not isinstance(telemetry, dict):
        raise ValueError("normalize_cache_telemetry requires dict 'telemetry'")

    cache_read_field = telemetry.get("cache_read_field")
    cached_input_tokens = 0
    if isinstance(cache_read_field, str):
        value = telemetry.get(cache_read_field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            cached_input_tokens = int(value)

    validation = _nested(telemetry, "validation")
    prefix_integrity = _nested(validation, "prefix_integrity")
    cache_creation_churn = _nested(validation, "cache_creation_churn")
    section_interleaving = _nested(validation, "section_interleaving")
    partial_reuse = _nested(_nested(validation, "diagnostic"), "partial_reuse")
    stale_expectation = _nested(validation, "stale_expectation")
    session_metrics = _nested(telemetry, "session_metrics")
    cache_health = telemetry.get("cache_health")
    if not isinstance(cache_health, list):
        cache_health = []
    degraded_label_count = 0
    cache_health_skew_detected = False
    for item in cache_health:
        if not isinstance(item, dict):
            continue
        if item.get("degraded") is True:
            degraded_label_count += 1
        coherence = item.get("coherence")
        if isinstance(coherence, dict) and coherence.get("skew_detected") is True:
            cache_health_skew_detected = True

    return {
        "model": telemetry.get("model") or "unknown",
        "provider": telemetry.get("provider") or "unknown",
        "cache_read_field": cache_read_field or "unknown",
        "cached_input_tokens": cached_input_tokens,
        "total_input_tokens": int(telemetry.get("total_input_tokens") or 0),
        "total_output_tokens": int(telemetry.get("total_output_tokens") or 0),
        "cache_creation_input_tokens": int(telemetry.get("cache_creation_input_tokens") or 0),
        "cache_hit_detected": bool(telemetry.get("cache_hit_detected", False)),
        "cache_hit_ratio": float(telemetry.get("cache_hit_ratio") or 0.0),
        "estimated_cache_savings_usd": float(telemetry.get("estimated_cache_savings_usd") or 0.0),
        "validation_status": str(validation.get("status") or "unvalidated"),
        "prefix_changed": bool(prefix_integrity.get("prefix_changed", False)),
        "cache_creation_churn_detected": bool(cache_creation_churn.get("churn_detected", False)),
        "section_layout_changed": bool(section_interleaving.get("layout_changed", False)),
        "partial_reuse_detected": bool(partial_reuse.get("partial_reuse_detected", False)),
        "stale_expectation_detected": bool(stale_expectation),
        "session_cache_hit_ratio": float(session_metrics.get("cache_hit_ratio") or 0.0),
        "degraded_label_count": degraded_label_count,
        "cache_health_skew_detected": cache_health_skew_detected,
        "warning_present": isinstance(telemetry.get("warning"), str),
    }
