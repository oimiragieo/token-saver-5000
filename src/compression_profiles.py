"""Named compression profiles.

A profile sets the skeleton ratio and the fidelity level. Parameters of a call take precedence.
"""

from __future__ import annotations

from dataclasses import dataclass


from src.account_registry import AccountMapping, group_scope, without_scope
from src.bounded_registry import BoundedDict
from src.constants import COMPRESSION_PROFILES, DEFAULT_COMPRESSION_PROFILE, MAX_SAVINGS_TRACKERS


@dataclass
class CompressionProfile:
    """Compression parameters of a profile.

    Attributes:
        name: Name of the profile, for example "balanced"
        skeleton_ratio: Fraction of the nodes that the skeleton keeps
        fidelity: Fidelity level, for example "STRUCTURE"
        chunk_size: Chunk size in tokens. It is reported, but chunking does not use it.
        description: Purpose of the profile
    """

    name: str
    skeleton_ratio: float
    fidelity: str
    chunk_size: int
    description: str


def _build_profile(name: str) -> CompressionProfile:
    """Return the profile with the given key in COMPRESSION_PROFILES."""
    spec = COMPRESSION_PROFILES[name]
    return CompressionProfile(
        name=name,
        skeleton_ratio=spec["skeleton_ratio"],
        fidelity=spec["fidelity"],
        chunk_size=spec["chunk_size"],
        description=spec["description"],
    )


def get_profile(name: str) -> CompressionProfile:
    """Return the profile with the given name.

    Raises:
        ValueError: If there is no profile with this name
    """
    if name not in COMPRESSION_PROFILES:
        valid = sorted(COMPRESSION_PROFILES.keys())
        raise ValueError(
            f"Unknown compression profile {name!r}. " f"Available profiles: {', '.join(valid)}"
        )
    return _build_profile(name)


def get_default_profile() -> CompressionProfile:
    """Return the profile that DEFAULT_COMPRESSION_PROFILE names."""
    return _build_profile(DEFAULT_COMPRESSION_PROFILE)


def list_profiles() -> list[str]:
    """Return the names of all profiles in alphabetical order."""
    return sorted(COMPRESSION_PROFILES.keys())


class ProfileManager:
    """Stores the selected profile of each session, separately for each account and scope.

    A profile that a session has without a scope also applies to its calls with a scope, unless the
    scope has its own.
    """

    def __init__(self) -> None:
        self._store: AccountMapping = AccountMapping(
            lambda: BoundedDict(MAX_SAVINGS_TRACKERS), scope=group_scope
        )

    def set_profile(self, session_id: str, profile_name: str) -> None:
        """Set the profile of a session.

        Raises:
            ValueError: If there is no profile with this name
        """
        get_profile(profile_name)
        self._store[session_id] = profile_name

    def get_profile(self, session_id: str) -> CompressionProfile:
        """Return the profile of a session, or the default profile if none is set."""
        return self.selected_profile(session_id) or get_default_profile()

    def selected_profile(self, session_id: str) -> CompressionProfile | None:
        """Return the profile that was set for a session, or None."""
        name = self._store.get(session_id)
        if name is None:
            with without_scope():
                name = self._store.get(session_id)
        return None if name is None else get_profile(name)


_FIDELITY_COMPACTNESS_ORDER = ["RAW", "DETAILED", "STRUCTURE", "OUTLINE", "ABSTRACT"]
"""Fidelity levels, from the least compact to the most compact."""


def apply_urgency(params: dict, urgency: str) -> dict:
    """Return a copy of the compression parameters, changed for the given urgency.

    Args:
        params: Compression parameters
        urgency: "normal" changes nothing. "compact" limits the skeleton ratio to 0.15 and uses
            OUTLINE for less compact fidelity levels. "emergency" sets the skeleton ratio to 0.05,
            the fidelity to ABSTRACT and the chunk size to 256.

    Raises:
        ValueError: If the urgency has another value
    """
    valid = {"normal", "compact", "emergency"}
    if urgency not in valid:
        raise ValueError(
            f"Unknown urgency {urgency!r}. Available values: {', '.join(sorted(valid))}"
        )

    result = dict(params)

    if urgency == "normal":
        return result

    if urgency == "emergency":
        result["skeleton_ratio"] = 0.05
        result["fidelity"] = "ABSTRACT"
        result["chunk_size"] = 256
        return result

    current_ratio = result.get("skeleton_ratio", 1.0)
    result["skeleton_ratio"] = min(current_ratio, 0.15)

    current_fidelity = result.get("fidelity", "RAW")
    try:
        current_idx = _FIDELITY_COMPACTNESS_ORDER.index(current_fidelity)
        outline_idx = _FIDELITY_COMPACTNESS_ORDER.index("OUTLINE")
        if current_idx < outline_idx:
            result["fidelity"] = "OUTLINE"
    except ValueError:
        result["fidelity"] = "OUTLINE"

    return result


def apply_profile(params: dict, profile: CompressionProfile) -> dict:
    """Return a copy of *params* in which the profile supplies missing values.

    The profile supplies ``skeleton_ratio``, ``fidelity`` and ``chunk_size``.
    """
    result = dict(params)
    if "skeleton_ratio" not in result:
        result["skeleton_ratio"] = profile.skeleton_ratio
    if "fidelity" not in result:
        result["fidelity"] = profile.fidelity
    if "chunk_size" not in result:
        result["chunk_size"] = profile.chunk_size
    return result


def auto_select_profile(
    text: str,
    quality_floor: float = 0.7,
    query: str | None = None,
) -> str:
    """Return the name of the most compressed profile whose predicted quality is sufficient.

    Args:
        text: Original text
        quality_floor: Minimum predicted quality, from 0.0 to 1.0
        query: Query whose relevance the prediction takes into account

    Returns:
        Name of the profile, or ``'full'`` if no profile reaches ``quality_floor``
    """
    from src.quality_predictor import QualityPredictor

    predictor = QualityPredictor()

    # Ordered from the most compressed to the least compressed profile.
    ordered = ["minimal", "summary", "balanced", "detailed", "full"]

    for profile_name in ordered:
        if profile_name not in COMPRESSION_PROFILES:
            continue
        simulated = predictor.simulate_compression(text, profile_name)
        score = predictor.predict_quality(text, simulated, query)
        if score >= quality_floor:
            return profile_name

    return ordered[-1]
