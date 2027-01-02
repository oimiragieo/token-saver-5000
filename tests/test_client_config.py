"""Tests for src/client_config.py.

ClientConfig.from_model() computes the recommended skeleton ratio from the context window of the
model. SessionConfigStore keeps one configuration per session and returns the default for others.
"""

import pytest

from src.client_config import ClientConfig, SessionConfigStore
from src.constants import KNOWN_MODEL_CONTEXT_WINDOWS
from src.provider_profiles import get_provider_profile


def test_configure_for_known_claude_model():
    cfg = ClientConfig.from_model("claude-opus-4-6")
    assert cfg.model_id == "claude-opus-4-6"
    assert cfg.context_window_tokens == 200_000


def test_configure_for_known_gpt_model():
    cfg = ClientConfig.from_model("gpt-4o")
    assert cfg.model_id == "gpt-4o"
    assert cfg.context_window_tokens == 128_000


def test_configure_for_unknown_model_uses_default():
    cfg = ClientConfig.from_model("some-future-model-xyz")
    assert cfg.context_window_tokens == KNOWN_MODEL_CONTEXT_WINDOWS["default"]


def test_configure_with_explicit_context_window():
    cfg = ClientConfig.from_model("my-model", context_window_tokens=500_000)
    assert cfg.context_window_tokens == 500_000


def test_explicit_window_overrides_model_lookup():
    cfg = ClientConfig.from_model("claude-opus-4-6", context_window_tokens=50_000)
    assert cfg.context_window_tokens == 50_000


def test_skeleton_ratio_is_in_valid_range():
    for model_id in ["claude-opus-4-6", "gpt-4o", "gpt-4", "gemini-2.0-pro"]:
        cfg = ClientConfig.from_model(model_id)
        assert (
            0.0 <= cfg.recommended_skeleton_ratio <= 1.0
        ), f"ratio out of range for {model_id}: {cfg.recommended_skeleton_ratio}"


def test_skeleton_ratio_scales_with_window_size():
    small_cfg = ClientConfig.from_model("gpt-4")  # About 8,000 tokens
    large_cfg = ClientConfig.from_model("gemini-2.0-pro")  # 2 million tokens
    assert large_cfg.recommended_skeleton_ratio >= small_cfg.recommended_skeleton_ratio


def test_1m_window_ratio():
    """A window of 1 million tokens gives a ratio between 0.4 and 0.6."""
    cfg = ClientConfig.from_model("claude-opus-4-6[1m]")
    assert 0.4 <= cfg.recommended_skeleton_ratio <= 0.6


def test_50k_window_ratio():
    """A window of 50,000 tokens gives a ratio between 0.05 and 0.15."""
    cfg = ClientConfig.from_model("some-model", context_window_tokens=50_000)
    assert 0.05 <= cfg.recommended_skeleton_ratio <= 0.15


def test_get_recommended_ratio():
    cfg = ClientConfig.from_model("claude-sonnet-4-6")
    assert cfg.get_recommended_ratio() == cfg.recommended_skeleton_ratio
    assert isinstance(cfg.get_recommended_ratio(), float)


def test_invalid_context_window_zero_rejected():
    with pytest.raises(ValueError):
        ClientConfig.from_model("my-model", context_window_tokens=0)


def test_invalid_context_window_negative_rejected():
    with pytest.raises(ValueError):
        ClientConfig.from_model("my-model", context_window_tokens=-1)


def test_a_model_with_a_price_profile_uses_its_context_window():
    cfg = ClientConfig.from_model("claude-opus-5")
    assert cfg.context_window_tokens == get_provider_profile("claude-opus-5").context_window


def test_model_database_has_defaults():
    assert "default" in KNOWN_MODEL_CONTEXT_WINDOWS


def test_model_database_default_is_100k():
    assert KNOWN_MODEL_CONTEXT_WINDOWS["default"] == 100_000


def test_session_config_persists():
    store = SessionConfigStore()
    cfg = ClientConfig.from_model("gpt-4o")
    store.set_config("session-abc", cfg)
    retrieved = store.get_config("session-abc")
    assert retrieved.model_id == "gpt-4o"
    assert retrieved.context_window_tokens == 128_000


def test_session_config_isolated():
    store = SessionConfigStore()
    cfg_a = ClientConfig.from_model("gpt-4o")
    cfg_b = ClientConfig.from_model("claude-opus-4-6")

    store.set_config("session-a", cfg_a)
    store.set_config("session-b", cfg_b)

    assert store.get_config("session-a").model_id == "gpt-4o"
    assert store.get_config("session-b").model_id == "claude-opus-4-6"


def test_get_config_returns_default_when_unset():
    store = SessionConfigStore()
    cfg = store.get_config("never-set-session")
    assert cfg is not None
    assert isinstance(cfg, ClientConfig)


def test_session_config_overwrite():
    store = SessionConfigStore()
    store.set_config("s1", ClientConfig.from_model("gpt-4o"))
    store.set_config("s1", ClientConfig.from_model("claude-opus-4-6"))
    assert store.get_config("s1").model_id == "claude-opus-4-6"


def test_session_store_isolated_across_instances():
    store_a = SessionConfigStore()
    store_b = SessionConfigStore()

    store_a.set_config("shared", ClientConfig.from_model("gpt-4o"))
    cfg_b = store_b.get_config("shared")

    # store_b has no such session and returns the default.
    assert cfg_b.model_id != "gpt-4o" or store_b.get_config("shared") is not store_a.get_config(
        "shared"
    )
