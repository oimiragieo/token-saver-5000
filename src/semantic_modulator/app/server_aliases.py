"""Names of the classes that can be replaced when the server objects are created.

``ServerFactoryService`` uses the classes in ``class_overrides`` instead of its defaults.
"""

from __future__ import annotations

from collections.abc import Mapping

# Classes that src.server imports. A test can replace them in that module.
SERVER_ALIAS_KEYS: tuple[str, ...] = (
    "CodeCompressionAdapter",
    "BlindSpotDetector",
    "HaloEffectDetector",
    "ContextWindowAdapter",
    "MultiLevelSemanticEncoder",
    "AFMConfig",
    "FocusManager",
    "PersistenceManager",
    "ResourceLimits",
    "ResourceManager",
    "FileSyncManager",
    "VersionManager",
    "ACEFramework",
    "ACEContextManager",
    "MCPToolingGateway",
)

# Classes that only the class_overrides argument can replace.
APP_FACTORY_ONLY_KEYS: tuple[str, ...] = (
    "PathValidator",
    "ServerContextService",
    "ServerLifecycleService",
    "ProgressRenderService",
    "PersistenceOrchestrationService",
    "ToolProfileBootstrapService",
    "RuntimeService",
    "ServerServiceAdapter",
)

ALLOWED_FACTORY_OVERRIDE_KEYS: frozenset[str] = frozenset(
    (*SERVER_ALIAS_KEYS, *APP_FACTORY_ONLY_KEYS)
)


def validate_override_keys(
    *,
    overrides: Mapping[str, object] | None,
    allowed_keys: frozenset[str],
) -> None:
    """Raise ValueError if ``overrides`` contains a key that is not allowed."""
    if not overrides:
        return

    unknown_keys = sorted(set(overrides) - set(allowed_keys))
    if unknown_keys:
        unknown_csv = ", ".join(unknown_keys)
        raise ValueError(f"Unknown keys in class_overrides: {unknown_csv}")


def build_server_class_overrides(namespace: Mapping[str, object]) -> dict[str, object]:
    """Return the classes in ``SERVER_ALIAS_KEYS`` from the namespace of a module.

    Args:
        namespace: Names of the module, such as ``globals()``

    Raises:
        KeyError: If a class is missing
    """
    missing = [key for key in SERVER_ALIAS_KEYS if key not in namespace]
    if missing:
        missing_csv = ", ".join(missing)
        raise KeyError(f"Classes missing in the namespace: {missing_csv}")

    return {key: namespace[key] for key in SERVER_ALIAS_KEYS}
