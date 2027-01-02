"""Creation of the objects that SemanticModulatorServer uses."""

from __future__ import annotations

from typing import Any, TypedDict, cast

from ...path_validator import local_access_rules
from .server_aliases import ALLOWED_FACTORY_OVERRIDE_KEYS, validate_override_keys

ALLOWED_OVERRIDE_KEYS: frozenset[str] = ALLOWED_FACTORY_OVERRIDE_KEYS


class FactoryClassMap(TypedDict):
    """Classes of the server objects by class name."""

    CodeCompressionAdapter: Any
    BlindSpotDetector: Any
    HaloEffectDetector: Any
    ContextWindowAdapter: Any
    MultiLevelSemanticEncoder: Any
    AFMConfig: Any
    FocusManager: Any
    PersistenceManager: Any
    ResourceLimits: Any
    ResourceManager: Any
    FileSyncManager: Any
    VersionManager: Any
    PathValidator: Any
    ACEFramework: Any
    ACEContextManager: Any
    MCPToolingGateway: Any
    ServerContextService: Any
    ServerLifecycleService: Any
    ProgressRenderService: Any
    PersistenceOrchestrationService: Any
    ToolProfileBootstrapService: Any
    RuntimeService: Any
    ServerServiceAdapter: Any


class BuildKwargsMap(TypedDict):
    """Class arguments of ServerFactoryService.build()."""

    code_adapter_cls: Any
    blind_spot_cls: Any
    halo_cls: Any
    context_window_adapter_cls: Any
    multilevel_encoder_cls: Any
    afm_config_cls: Any
    focus_manager_cls: Any
    persistence_cls: Any
    resource_limits_cls: Any
    resource_manager_cls: Any
    file_sync_cls: Any
    version_manager_cls: Any
    path_validator_cls: Any
    ace_framework_cls: Any
    ace_context_manager_cls: Any
    tooling_gateway_cls: Any
    context_service_cls: Any
    lifecycle_service_cls: Any
    progress_service_cls: Any
    persistence_service_cls: Any
    tool_profile_service_cls: Any
    runtime_service_cls: Any
    server_service_adapter_cls: Any


class CoreRuntimeArtifacts(TypedDict):
    """Managers that build_core_runtime_layer creates."""

    focus_manager: Any
    persistence: Any
    resource_manager: Any
    sync_manager: Any
    version_manager: Any
    path_validator: Any
    ace_framework: Any
    ace_contexts: Any


class ServiceLayerArtifacts(TypedDict):
    """Services that build_service_layer creates."""

    context_service: Any
    lifecycle_service: Any
    progress_service: Any
    persistence_service: Any
    tool_profile_service: Any
    runtime_service: Any
    service_adapter: Any


class BuildArtifacts(CoreRuntimeArtifacts, ServiceLayerArtifacts):
    """All objects that the build methods return."""

    compressor: Any
    blind_spot_detector: Any
    halo_detector: Any
    context_window_adapter: Any
    multilevel_encoder: Any
    tooling: Any
    context_window_monitor: dict[str, Any]
    retrieval_history: dict[str, Any]


class ServerFactoryService:
    """Create the objects and the shared state of the server."""

    @staticmethod
    def default_class_map() -> FactoryClassMap:
        """Return the classes that build_default() uses without overrides."""
        from ...ace_framework import ACEFramework
        from ...adaptive_rate_allocator import ContextWindowAdapter, MultiLevelSemanticEncoder
        from ...afm import AFMConfig, FocusManager
        from ...blind_spot_detector import BlindSpotDetector, HaloEffectDetector
        from ...code_compression_adapter import CodeCompressionAdapter
        from ...file_sync_manager import FileSyncManager
        from ...path_validator import PathValidator
        from ...persistence import PersistenceManager
        from ...resource_manager import ResourceLimits, ResourceManager
        from ...version_manager import VersionManager
        from .ace_context_manager import ACEContextManager
        from .context_service import ServerContextService
        from .lifecycle_service import ServerLifecycleService
        from .persistence_orchestration_service import PersistenceOrchestrationService
        from .progress_service import ProgressRenderService
        from .runtime_service import RuntimeService
        from .server_service_adapter import ServerServiceAdapter
        from .tool_profile_service import ToolProfileBootstrapService
        from .tooling import MCPToolingGateway

        return {
            "CodeCompressionAdapter": CodeCompressionAdapter,
            "BlindSpotDetector": BlindSpotDetector,
            "HaloEffectDetector": HaloEffectDetector,
            "ContextWindowAdapter": ContextWindowAdapter,
            "MultiLevelSemanticEncoder": MultiLevelSemanticEncoder,
            "AFMConfig": AFMConfig,
            "FocusManager": FocusManager,
            "PersistenceManager": PersistenceManager,
            "ResourceLimits": ResourceLimits,
            "ResourceManager": ResourceManager,
            "FileSyncManager": FileSyncManager,
            "VersionManager": VersionManager,
            "PathValidator": PathValidator,
            "ACEFramework": ACEFramework,
            "ACEContextManager": ACEContextManager,
            "MCPToolingGateway": MCPToolingGateway,
            "ServerContextService": ServerContextService,
            "ServerLifecycleService": ServerLifecycleService,
            "ProgressRenderService": ProgressRenderService,
            "PersistenceOrchestrationService": PersistenceOrchestrationService,
            "ToolProfileBootstrapService": ToolProfileBootstrapService,
            "RuntimeService": RuntimeService,
            "ServerServiceAdapter": ServerServiceAdapter,
        }

    @staticmethod
    def resolve_class_overrides(
        *,
        defaults: FactoryClassMap,
        overrides: dict[str, Any] | None,
    ) -> FactoryClassMap:
        """Replace default classes with overrides. An unknown key raises ValueError."""
        validate_override_keys(overrides=overrides, allowed_keys=ALLOWED_OVERRIDE_KEYS)
        active_overrides = overrides or {}
        return cast(FactoryClassMap, {**defaults, **active_overrides})

    @staticmethod
    def build_kwargs_from_resolved_classes(resolved_classes: FactoryClassMap) -> BuildKwargsMap:
        """Return the class arguments of build()."""
        return {
            "code_adapter_cls": resolved_classes["CodeCompressionAdapter"],
            "blind_spot_cls": resolved_classes["BlindSpotDetector"],
            "halo_cls": resolved_classes["HaloEffectDetector"],
            "context_window_adapter_cls": resolved_classes["ContextWindowAdapter"],
            "multilevel_encoder_cls": resolved_classes["MultiLevelSemanticEncoder"],
            "afm_config_cls": resolved_classes["AFMConfig"],
            "focus_manager_cls": resolved_classes["FocusManager"],
            "persistence_cls": resolved_classes["PersistenceManager"],
            "resource_limits_cls": resolved_classes["ResourceLimits"],
            "resource_manager_cls": resolved_classes["ResourceManager"],
            "file_sync_cls": resolved_classes["FileSyncManager"],
            "version_manager_cls": resolved_classes["VersionManager"],
            "path_validator_cls": resolved_classes["PathValidator"],
            "ace_framework_cls": resolved_classes["ACEFramework"],
            "ace_context_manager_cls": resolved_classes["ACEContextManager"],
            "tooling_gateway_cls": resolved_classes["MCPToolingGateway"],
            "context_service_cls": resolved_classes["ServerContextService"],
            "lifecycle_service_cls": resolved_classes["ServerLifecycleService"],
            "progress_service_cls": resolved_classes["ProgressRenderService"],
            "persistence_service_cls": resolved_classes["PersistenceOrchestrationService"],
            "tool_profile_service_cls": resolved_classes["ToolProfileBootstrapService"],
            "runtime_service_cls": resolved_classes["RuntimeService"],
            "server_service_adapter_cls": resolved_classes["ServerServiceAdapter"],
        }

    @staticmethod
    def code_adapter_config(*, preload_code_model: bool) -> dict[str, Any]:
        """Return the arguments of the code compression adapter.

        ``skeleton_ratio="auto"`` keeps a larger share of short documents than of long ones, see
        ``compute_adaptive_ratio``.
        """
        from ...constants import DEFAULT_TEXT_MODEL

        return {
            "text_model": DEFAULT_TEXT_MODEL,
            "code_model": "microsoft/codebert-base",
            "similarity_threshold": 0.75,
            "skeleton_ratio": "auto",
            "preload_code_model": preload_code_model,
        }

    @staticmethod
    def afm_config_kwargs() -> dict[str, Any]:
        """Return the configuration of the dialogue memory (AFM)."""
        return {
            "tau_high": 0.45,
            "tau_mid": 0.25,
            "half_life": 12,
            "use_llm_importance": False,
            "use_llm_compression": False,
        }

    @staticmethod
    def resource_limits_kwargs() -> dict[str, Any]:
        """Return the resource limits."""
        return {
            "max_document_size_mb": 100.0,
            "max_total_storage_mb": 1024.0,
            "max_documents": 1000,
            "max_memory_mb": 2048.0,
        }

    @staticmethod
    def ace_framework_kwargs() -> dict[str, Any]:
        """Return the configuration of the ACE framework."""
        return {
            "deduplication_threshold": 0.85,
            "max_bullets": 100,
        }

    @staticmethod
    def default_context_window_monitor() -> dict[str, Any]:
        """Return the initial state of the context window monitor."""
        return {"max_tokens": 100000, "used_tokens": 0, "history": []}

    @staticmethod
    def file_sync_log_kwargs() -> dict[str, Any]:
        """Return the log fields for the start of file synchronization."""
        return {"status": "enabled"}

    @staticmethod
    def path_validator_log_kwargs(*, allowed_base_dirs: list[str]) -> dict[str, Any]:
        """Return the log fields for the start of the path validator."""
        return {
            "allowed_directories_count": len(allowed_base_dirs),
            "security_feature": "CWE-22 path traversal prevention",
        }

    @staticmethod
    def ace_framework_log_kwargs(*, max_ace_contexts: int) -> dict[str, Any]:
        """Return the log fields for the start of the ACE framework."""
        return {
            **ServerFactoryService.ace_framework_kwargs(),
            "max_contexts": max_ace_contexts,
        }

    @classmethod
    def build_core_runtime_layer(
        cls,
        *,
        cwd: str,
        home_dir: str,
        max_ace_contexts: int,
        afm_config,
        focus_manager_cls,
        persistence_cls,
        resource_limits_cls,
        resource_manager_cls,
        file_sync_cls,
        version_manager_cls,
        path_validator_cls,
        ace_framework_cls,
        ace_context_manager_cls,
        logger: Any,
    ) -> CoreRuntimeArtifacts:
        """Create the managers for dialogue memory, storage, limits, files and paths."""
        from ...handlers.token_optimization_handlers import get_context_visibility_manager

        context_visibility = get_context_visibility_manager()
        try:
            focus_manager = focus_manager_cls(afm_config, context_visibility=context_visibility)
        except TypeError:
            focus_manager = focus_manager_cls(afm_config)

        persistence = persistence_cls()
        resource_manager = resource_manager_cls(resource_limits_cls(**cls.resource_limits_kwargs()))

        sync_manager = file_sync_cls()
        version_manager = version_manager_cls()
        logger.info("file_sync_initialized", **cls.file_sync_log_kwargs())

        access_rules = local_access_rules(cwd, home_dir)
        path_validator = path_validator_cls(**access_rules)
        logger.info(
            "path_validator_initialized",
            **cls.path_validator_log_kwargs(allowed_base_dirs=access_rules["allowed_base_dirs"]),
        )

        ace_framework = ace_framework_cls(**cls.ace_framework_kwargs())
        ace_contexts = ace_context_manager_cls(max_contexts=max_ace_contexts)
        logger.info(
            "ace_framework_initialized",
            **cls.ace_framework_log_kwargs(max_ace_contexts=max_ace_contexts),
        )

        return {
            "focus_manager": focus_manager,
            "persistence": persistence,
            "resource_manager": resource_manager,
            "sync_manager": sync_manager,
            "version_manager": version_manager,
            "path_validator": path_validator,
            "ace_framework": ace_framework,
            "ace_contexts": ace_contexts,
        }

    @classmethod
    def build_service_layer(
        cls,
        *,
        context_service_cls,
        lifecycle_service_cls,
        progress_service_cls,
        persistence_service_cls,
        tool_profile_service_cls,
        runtime_service_cls,
        server_service_adapter_cls,
        logger: Any,
    ) -> ServiceLayerArtifacts:
        """Create the services and the adapter that connects them."""
        context_service = context_service_cls()
        lifecycle_service = lifecycle_service_cls()
        progress_service = progress_service_cls()
        persistence_service = persistence_service_cls()
        tool_profile_service = tool_profile_service_cls()
        runtime_service = runtime_service_cls()
        service_adapter = server_service_adapter_cls(
            persistence_service=persistence_service,
            context_service=context_service,
            progress_service=progress_service,
            logger=logger,
        )

        return {
            "context_service": context_service,
            "lifecycle_service": lifecycle_service,
            "progress_service": progress_service,
            "persistence_service": persistence_service,
            "tool_profile_service": tool_profile_service,
            "runtime_service": runtime_service,
            "service_adapter": service_adapter,
        }

    @classmethod
    def build_default(
        cls,
        *,
        preload_code_model: bool,
        cwd: str,
        home_dir: str,
        max_ace_contexts: int,
        logger: Any,
        class_overrides: dict[str, Any] | None = None,
    ) -> BuildArtifacts:
        """Create the server objects with the default classes, or the ones in ``class_overrides``.

        Raises:
            ValueError: If ``class_overrides`` contains an unknown class name
        """
        classes = cls.resolve_class_overrides(
            defaults=cls.default_class_map(), overrides=class_overrides
        )
        return cls.build(
            preload_code_model=preload_code_model,
            cwd=cwd,
            home_dir=home_dir,
            max_ace_contexts=max_ace_contexts,
            logger=logger,
            **cls.build_kwargs_from_resolved_classes(classes),
        )

    @classmethod
    def build(
        cls,
        *,
        preload_code_model: bool,
        cwd: str,
        home_dir: str,
        max_ace_contexts: int,
        code_adapter_cls,
        blind_spot_cls,
        halo_cls,
        context_window_adapter_cls,
        multilevel_encoder_cls,
        afm_config_cls,
        focus_manager_cls,
        persistence_cls,
        resource_limits_cls,
        resource_manager_cls,
        file_sync_cls,
        version_manager_cls,
        path_validator_cls,
        ace_framework_cls,
        ace_context_manager_cls,
        tooling_gateway_cls,
        context_service_cls,
        lifecycle_service_cls,
        progress_service_cls,
        persistence_service_cls,
        tool_profile_service_cls,
        runtime_service_cls,
        server_service_adapter_cls,
        logger: Any,
    ) -> BuildArtifacts:
        compressor = code_adapter_cls(
            **cls.code_adapter_config(preload_code_model=preload_code_model)
        )
        blind_spot_detector = blind_spot_cls(compressor)
        halo_detector = halo_cls(compressor)
        context_window_adapter = context_window_adapter_cls(compressor)
        multilevel_encoder = multilevel_encoder_cls(compressor)

        afm_config = afm_config_cls(**cls.afm_config_kwargs())

        core = cls.build_core_runtime_layer(
            cwd=cwd,
            home_dir=home_dir,
            max_ace_contexts=max_ace_contexts,
            afm_config=afm_config,
            focus_manager_cls=focus_manager_cls,
            persistence_cls=persistence_cls,
            resource_limits_cls=resource_limits_cls,
            resource_manager_cls=resource_manager_cls,
            file_sync_cls=file_sync_cls,
            version_manager_cls=version_manager_cls,
            path_validator_cls=path_validator_cls,
            ace_framework_cls=ace_framework_cls,
            ace_context_manager_cls=ace_context_manager_cls,
            logger=logger,
        )

        services = cls.build_service_layer(
            context_service_cls=context_service_cls,
            lifecycle_service_cls=lifecycle_service_cls,
            progress_service_cls=progress_service_cls,
            persistence_service_cls=persistence_service_cls,
            tool_profile_service_cls=tool_profile_service_cls,
            runtime_service_cls=runtime_service_cls,
            server_service_adapter_cls=server_service_adapter_cls,
            logger=logger,
        )

        return {
            "compressor": compressor,
            "blind_spot_detector": blind_spot_detector,
            "halo_detector": halo_detector,
            "context_window_adapter": context_window_adapter,
            "multilevel_encoder": multilevel_encoder,
            **core,
            "tooling": tooling_gateway_cls(),
            **services,
            "context_window_monitor": cls.default_context_window_monitor(),
            "retrieval_history": {},
        }
