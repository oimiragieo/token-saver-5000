"""Compression settings that depend on the context window of a model."""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.account_registry import AccountMapping, group_scope, without_scope
from src.bounded_registry import BoundedDict
from src.constants import (
    KNOWN_MODEL_COMPRESSION_TRIGGERS,
    KNOWN_MODEL_CONTEXT_WINDOWS,
    MAX_SAVINGS_TRACKERS,
)
from src.provider_profiles import get_provider_profile


def _detect_provider(model_id: str) -> str:
    """Return the provider that the start of a model name indicates, or ``"unknown"``."""
    model_lower = model_id.lower()
    if model_lower.startswith("claude") or model_lower.startswith("haiku"):
        return "anthropic"
    if model_lower.startswith("gemini"):
        return "google"
    if any(model_lower.startswith(p) for p in ("gpt", "o1", "o3", "o4", "codex")):
        return "openai"
    if model_lower.startswith("groq"):
        return "groq"
    if model_lower.startswith("grok"):
        return "xai"
    if any(model_lower.startswith(p) for p in ("local", "ollama")):
        return "local"
    return "unknown"


def get_recommended_ratio(context_window_tokens: int, compression_trigger: float = 0.80) -> float:
    """Return the recommended skeleton ratio for a context window, from 0.01 to 0.90.

    The ratio grows with the logarithm of the window: 0.10 for 50,000 tokens and 0.50 for
    1,000,000 tokens.

    Args:
        context_window_tokens: Size of the context window.
        compression_trigger: Share of the window at which the client starts to compress. A value
            below 0.80 lowers the ratio in proportion.
    """
    _A = 0.40 / (math.log(1_000_000) - math.log(50_000))
    _B = 0.10 - _A * math.log(50_000)

    tokens = max(1, context_window_tokens)
    ratio = _A * math.log(tokens) + _B

    if compression_trigger < 0.80:
        ratio = ratio * (compression_trigger / 0.80)

    return round(max(0.01, min(0.90, ratio)), 4)


def _context_window(model_id: str) -> int:
    """Return the context window of a client's model, or the default for an unknown model."""
    if model_id in KNOWN_MODEL_CONTEXT_WINDOWS:
        return KNOWN_MODEL_CONTEXT_WINDOWS[model_id]
    try:
        return get_provider_profile(model_id).context_window
    except ValueError:
        return KNOWN_MODEL_CONTEXT_WINDOWS["default"]


@dataclass
class ClientConfig:
    """Settings for a model.

    Attributes:
        model_id: Model identifier.
        context_window_tokens: Size of the context window.
        recommended_skeleton_ratio: Suggested skeleton ratio for this window.
        compression_trigger: Share of the window at which the client starts to compress.
        provider: Result of ``_detect_provider``.
        preferred_output_format: ``"toon"`` or ``"json"``.
        truncation_strategy: ``"paginate"``, ``"proportional"`` or ``"head"``.
        cache_stable_ordering: Whether the keys in responses should have a fixed order.
    """

    model_id: str
    context_window_tokens: int
    recommended_skeleton_ratio: float
    compression_trigger: float = 0.80
    provider: str = "unknown"
    preferred_output_format: str = "json"
    truncation_strategy: str = "paginate"
    cache_stable_ordering: bool = True

    @classmethod
    def from_model(
        cls,
        model_id: str,
        context_window_tokens: int | None = None,
    ) -> ClientConfig:
        """Return the settings for a model.

        Args:
            model_id: Model identifier.
            context_window_tokens: Size of the context window, or None for the known size of the
                model.

        Raises:
            ValueError: If context_window_tokens is 0 or less.
        """
        if context_window_tokens is not None:
            if context_window_tokens <= 0:
                raise ValueError(f"context_window_tokens must be > 0, got {context_window_tokens}")
            window = context_window_tokens
        else:
            window = _context_window(model_id)

        trigger = KNOWN_MODEL_COMPRESSION_TRIGGERS.get(
            model_id, KNOWN_MODEL_COMPRESSION_TRIGGERS["default"]
        )
        ratio = get_recommended_ratio(window, compression_trigger=trigger)

        provider = _detect_provider(model_id)

        if provider == "anthropic":
            preferred_output_format = "toon"
            truncation_strategy = "paginate"
        elif provider == "google":
            preferred_output_format = "json"
            truncation_strategy = "proportional"
        elif provider == "openai":
            preferred_output_format = "toon"
            truncation_strategy = "head"
        else:
            preferred_output_format = "json"
            truncation_strategy = "paginate"

        return cls(
            model_id=model_id,
            context_window_tokens=window,
            recommended_skeleton_ratio=ratio,
            compression_trigger=trigger,
            provider=provider,
            preferred_output_format=preferred_output_format,
            truncation_strategy=truncation_strategy,
            cache_stable_ordering=True,
        )

    def get_recommended_ratio(self) -> float:
        """Return ``recommended_skeleton_ratio``."""
        return self.recommended_skeleton_ratio


class SessionConfigStore:
    """Settings of each session, separate for each account and scope.

    Settings that a session has without a scope also apply to its calls with a scope, unless the
    scope has its own. The number of sessions is limited.
    """

    def __init__(self) -> None:
        self._store: AccountMapping = AccountMapping(
            lambda: BoundedDict(MAX_SAVINGS_TRACKERS), scope=group_scope
        )

    def set_config(self, session_id: str, config: ClientConfig) -> None:
        """Store the settings of a session."""
        self._store[session_id] = config

    def get_config(self, session_id: str) -> ClientConfig:
        """Return the settings of a session, or default settings for an unknown session."""
        config = self._store.get(session_id)
        if config is None:
            with without_scope():
                config = self._store.get(session_id)
        return config or ClientConfig.from_model("default")
