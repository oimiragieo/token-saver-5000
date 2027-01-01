"""Tests for the compression profiles and the profile of a session."""

import pytest

from src.compression_profiles import (
    CompressionProfile,
    ProfileManager,
    apply_profile,
    get_default_profile,
    get_profile,
    list_profiles,
)
from src.constants import COMPRESSION_PROFILES, DEFAULT_COMPRESSION_PROFILE


def test_minimal_profile_values():
    p = get_profile("minimal")
    assert p.skeleton_ratio == pytest.approx(0.05)
    assert p.fidelity == "ABSTRACT"
    assert p.chunk_size == 256


def test_summary_profile_values():
    p = get_profile("summary")
    assert p.skeleton_ratio == pytest.approx(0.15)
    assert p.fidelity == "OUTLINE"
    assert p.chunk_size == 512


def test_balanced_profile_values():
    """The "balanced" profile has the same ratio as the other presets with this name."""
    p = get_profile("balanced")
    assert p.skeleton_ratio == pytest.approx(0.20)
    assert p.fidelity == "STRUCTURE"
    assert p.chunk_size == 512


def test_detailed_profile_values():
    p = get_profile("detailed")
    assert p.skeleton_ratio == pytest.approx(0.50)
    assert p.fidelity == "DETAILED"
    assert p.chunk_size == 1024


def test_full_profile_values():
    p = get_profile("full")
    assert p.skeleton_ratio == pytest.approx(0.80)
    assert p.fidelity == "RAW"
    assert p.chunk_size == 2048


def test_get_profile_by_name():
    p = get_profile("minimal")
    assert isinstance(p, CompressionProfile)
    assert p.name == "minimal"


def test_unknown_profile_raises():
    with pytest.raises(ValueError, match="nonexistent"):
        get_profile("nonexistent")


def test_unknown_profile_error_mentions_valid_names():
    with pytest.raises(ValueError) as exc_info:
        get_profile("does_not_exist")
    error_msg = str(exc_info.value)
    assert any(name in error_msg for name in ["minimal", "balanced", "full", "summary", "detailed"])


def test_default_profile_is_balanced():
    p = get_default_profile()
    assert p.name == DEFAULT_COMPRESSION_PROFILE
    assert p.name == "balanced"


def test_default_profile_matches_constants():
    p = get_default_profile()
    expected = COMPRESSION_PROFILES[DEFAULT_COMPRESSION_PROFILE]
    assert p.skeleton_ratio == pytest.approx(expected["skeleton_ratio"])
    assert p.fidelity == expected["fidelity"]
    assert p.chunk_size == expected["chunk_size"]


def test_list_profiles():
    names = list_profiles()
    assert isinstance(names, list)
    assert len(names) == 5
    assert set(names) == {"minimal", "summary", "balanced", "detailed", "full"}


def test_list_profiles_no_duplicates():
    names = list_profiles()
    assert len(names) == len(set(names))


def test_all_skeleton_ratios_in_range():
    for name in list_profiles():
        p = get_profile(name)
        assert (
            0 < p.skeleton_ratio <= 1.0
        ), f"Profile '{name}' skeleton_ratio={p.skeleton_ratio} out of (0, 1]"


def test_all_chunk_sizes_positive():
    for name in list_profiles():
        p = get_profile(name)
        assert p.chunk_size > 0, f"Profile '{name}' chunk_size={p.chunk_size} is not positive"


def test_skeleton_ratios_increase_with_profile_intensity():
    ratios = [
        get_profile(n).skeleton_ratio
        for n in ["minimal", "summary", "balanced", "detailed", "full"]
    ]
    assert ratios == sorted(ratios), f"Skeleton ratios are not monotonically increasing: {ratios}"


def test_profile_manager_set_and_get():
    mgr = ProfileManager()
    mgr.set_profile("session-1", "detailed")
    p = mgr.get_profile("session-1")
    assert p.name == "detailed"


def test_profile_manager_isolated_sessions():
    mgr = ProfileManager()
    mgr.set_profile("s1", "minimal")
    mgr.set_profile("s2", "full")

    assert mgr.get_profile("s1").name == "minimal"
    assert mgr.get_profile("s2").name == "full"


def test_profile_manager_default_when_unset():
    mgr = ProfileManager()
    p = mgr.get_profile("never-configured-session")
    assert p.name == DEFAULT_COMPRESSION_PROFILE


def test_profile_manager_overwrite():
    mgr = ProfileManager()
    mgr.set_profile("s1", "minimal")
    mgr.set_profile("s1", "full")
    assert mgr.get_profile("s1").name == "full"


def test_profile_manager_rejects_unknown_profile():
    mgr = ProfileManager()
    with pytest.raises(ValueError):
        mgr.set_profile("s1", "not-a-real-profile")


def test_profile_manager_isolated_across_instances():
    mgr_a = ProfileManager()
    mgr_b = ProfileManager()

    mgr_a.set_profile("shared-session", "minimal")
    p = mgr_b.get_profile("shared-session")
    assert p.name == DEFAULT_COMPRESSION_PROFILE  # The default, not "minimal"


def test_apply_profile_to_params():
    """A profile supplies the parameters that the caller has not set."""
    profile = get_profile("minimal")
    params = {}
    result = apply_profile(params, profile)

    assert result["skeleton_ratio"] == pytest.approx(0.05)
    assert result["fidelity"] == "ABSTRACT"
    assert result["chunk_size"] == 256


def test_explicit_params_override_profile():
    profile = get_profile("minimal")
    params = {"skeleton_ratio": 0.99, "fidelity": "RAW"}
    result = apply_profile(params, profile)

    assert result["skeleton_ratio"] == pytest.approx(0.99)
    assert result["fidelity"] == "RAW"
    # The value of the profile, because chunk_size was not set
    assert result["chunk_size"] == 256


def test_apply_profile_partial_override():
    """A single parameter can be set while the others come from the profile."""
    profile = get_profile("balanced")
    params = {"chunk_size": 2048}  # Only chunk_size is set.
    result = apply_profile(params, profile)

    assert result["chunk_size"] == 2048
    # The other values come from the balanced profile.
    assert result["skeleton_ratio"] == pytest.approx(0.20)
    assert result["fidelity"] == "STRUCTURE"


def test_apply_profile_does_not_mutate_params():
    profile = get_profile("full")
    params = {"skeleton_ratio": 0.5}
    original_keys = set(params.keys())
    original_val = params["skeleton_ratio"]

    apply_profile(params, profile)

    assert set(params.keys()) == original_keys
    assert params["skeleton_ratio"] == original_val


def test_apply_profile_returns_new_dict():
    profile = get_profile("summary")
    params = {}
    result = apply_profile(params, profile)
    assert result is not params


def test_compression_profile_has_description():
    for name in list_profiles():
        p = get_profile(name)
        assert (
            p.description and len(p.description.strip()) > 0
        ), f"Profile '{name}' has empty description"


def test_compression_profile_name_matches_key():
    for name in list_profiles():
        p = get_profile(name)
        assert p.name == name
