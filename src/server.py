#!/usr/bin/env python3
"""MCP server that compresses documents and returns them at a requested level of detail.

``SemanticModulatorServer`` connects the compression engine, the storage and the tool handlers. It
serves one client over standard input and output, or several clients over HTTP when
``McpHttpSettings`` is configured.
"""

import os
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent

from . import __version__

# build_server_class_overrides() reads the classes that are marked with noqa from this module. Tests
# replace them here.
from .ace_framework import ACEFramework  # noqa: F401
from .adaptive_rate_allocator import ContextWindowAdapter, MultiLevelSemanticEncoder  # noqa: F401
from .afm import AFMConfig, FocusManager  # noqa: F401
from .blind_spot_detector import BlindSpotDetector, HaloEffectDetector  # noqa: F401
from .code_compression_adapter import CodeCompressionAdapter  # noqa: F401
from .constants import MAX_ACE_CONTEXTS
from .file_sync_manager import FileSyncManager  # noqa: F401
from .mcp_http import McpHttpSettings, serve_mcp_http
from .metrics import get_metrics
from .path_validator import PathValidator
from .persistence import PersistenceManager  # noqa: F401
from .resource_manager import ResourceLimits, ResourceManager  # noqa: F401
from .semantic_modulator.app.ace_context_manager import ACEContextManager  # noqa: F401
from .semantic_modulator.app.bootstrap import async_main as bootstrap_async_main
from .semantic_modulator.app.bootstrap import main as bootstrap_main
from .semantic_modulator.app.lifecycle_service import ServerLifecycleService
from .semantic_modulator.app.router_binding import bind_mcp_handlers
from .semantic_modulator.app.runtime_service import RuntimeService
from .semantic_modulator.app.server_aliases import build_server_class_overrides
from .semantic_modulator.app.server_factory_service import ServerFactoryService
from .semantic_modulator.app.server_service_adapter import ServerServiceAdapter
from .semantic_modulator.app.tool_profile_service import ToolProfileBootstrapService
from .semantic_modulator.app.tooling import MCPToolingGateway  # noqa: F401
from .structured_logging import configure_structlog, get_logger
from .types import HandlerContext
from .version_manager import VersionManager  # noqa: F401

configure_structlog(log_level="INFO")
logger = get_logger("semantic-modulator")


class SemanticModulatorServer:
    """MCP server with its compression engine, storage and tool handlers."""

    # ServerFactoryService.build_default() creates these objects.
    compressor: CodeCompressionAdapter
    blind_spot_detector: BlindSpotDetector
    halo_detector: HaloEffectDetector
    context_window_adapter: ContextWindowAdapter
    multilevel_encoder: MultiLevelSemanticEncoder
    focus_manager: FocusManager
    persistence: PersistenceManager
    resource_manager: ResourceManager
    sync_manager: FileSyncManager
    version_manager: VersionManager
    path_validator: PathValidator
    ace_framework: ACEFramework
    ace_contexts: ACEContextManager
    retrieval_history: dict[str, list[str]]
    context_window_monitor: dict[str, Any]
    tooling: MCPToolingGateway
    lifecycle_service: ServerLifecycleService
    tool_profile_service: ToolProfileBootstrapService
    runtime_service: RuntimeService
    service_adapter: ServerServiceAdapter

    def __init__(self):
        self.http_settings = McpHttpSettings.from_env()
        self.server = Server("semantic-modulator", version=__version__)

        self.factory_service = ServerFactoryService()
        components = self.factory_service.build_default(
            preload_code_model=os.environ.get("PRELOAD_CODE_MODEL", "").lower() == "true",
            cwd=os.getcwd(),
            home_dir=os.path.expanduser("~"),
            max_ace_contexts=MAX_ACE_CONTEXTS,
            logger=logger,
            class_overrides=build_server_class_overrides(globals()),
        )
        self.__dict__.update(components)
        get_metrics().track_active_documents(lambda: len(self.compressor.graphs))
        if self.http_settings is not None:
            self.path_validator = PathValidator(self.http_settings.readable_dirs)
        configured_profile = os.environ.get("MCP_TOOL_PROFILE", "full")
        self.tool_profile, self.enabled_tool_names = self.tool_profile_service.bootstrap(
            configured_profile=configured_profile,
            tooling=self.tooling,
            logger=logger,
        )

        self._setup_handlers()

    def _load_persisted_documents(self):
        """Load the stored documents."""
        self.service_adapter.load_persisted_documents(
            compressor=self.compressor,
            persistence=self.persistence,
            resource_manager=self.resource_manager,
        )

    def _load_file_sync_metadata(self):
        """Load the file sync metadata from storage."""
        self.service_adapter.load_file_sync_metadata(
            persistence=self.persistence,
            sync_manager=self.sync_manager,
        )

    def _save_file_sync_metadata(self):
        """Save the file sync metadata to storage."""
        self.service_adapter.save_file_sync_metadata(
            sync_manager=self.sync_manager,
            persistence=self.persistence,
        )

    def _build_context(self) -> HandlerContext:
        """Return the objects and functions that the tool handlers use."""
        return self.service_adapter.build_context(
            compressor=self.compressor,
            blind_spot_detector=self.blind_spot_detector,
            halo_detector=self.halo_detector,
            context_window_adapter=self.context_window_adapter,
            multilevel_encoder=self.multilevel_encoder,
            focus_manager=self.focus_manager,
            persistence=self.persistence,
            resource_manager=self.resource_manager,
            sync_manager=self.sync_manager,
            version_manager=self.version_manager,
            path_validator=self.path_validator,
            ace_framework=self.ace_framework,
            ace_contexts=self.ace_contexts,
            validate_file_id=self._validate_file_id,
            validate_node_ids=self._validate_node_ids,
            validate_token_count=self._validate_token_count,
            save_file_sync_metadata=self._save_file_sync_metadata,
            tool_profile=self.tool_profile,
            enabled_tool_names=self.enabled_tool_names,
            retrieval_history=self.retrieval_history,
        )

    def _setup_handlers(self):
        """Register the tool, prompt and resource handlers with the MCP server."""
        bind_mcp_handlers(
            server=self.server,
            tooling=self.tooling,
            tool_profile=self.tool_profile,
            build_context=self._build_context,
            logger=logger,
            text_content_cls=TextContent,
        )

    def _extract_file_id_from_node(self, node_id: str) -> str:
        """Return the document identifier of a node.

        Nodes of text documents have identifiers such as ``doc_n0``, which belongs to ``doc``. Nodes
        of source files have identifiers such as ``file.py::name``, which belongs to ``file.py``.
        """
        return self.service_adapter.extract_file_id_from_node(node_id)

    def _validate_file_id(self, file_id: str, must_exist: bool = True) -> None:
        """Raise ValueError if ``file_id`` is empty or, with ``must_exist``, unknown."""
        self.service_adapter.validate_file_id(
            compressor=self.compressor,
            file_id=file_id,
            must_exist=must_exist,
        )

    def _validate_node_ids(self, node_ids: list[str]) -> None:
        """Raise ValueError if the list is empty or contains an unknown node ID."""
        self.service_adapter.validate_node_ids(compressor=self.compressor, node_ids=node_ids)

    def _validate_token_count(self, available_tokens: int, max_tokens: int | None = None) -> None:
        """Raise ValueError unless ``available_tokens`` is between 1 and ``max_tokens``."""
        self.service_adapter.validate_token_count(
            available_tokens=available_tokens,
            max_tokens=max_tokens,
        )

    def _create_progress_bar(self, percentage: float, width: int = 40) -> str:
        """Return a progress bar as text."""
        return self.service_adapter.create_progress_bar(percentage=percentage, width=width)

    async def __aenter__(self):
        """Load the stored documents and the file sync metadata before the first request."""
        self.lifecycle_service.startup(
            load_persisted_documents=self._load_persisted_documents,
            load_file_sync_metadata=self._load_file_sync_metadata,
            logger=logger,
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Save the file sync metadata. An exception of the server is not suppressed."""
        return self.lifecycle_service.shutdown(
            save_file_sync_metadata=self._save_file_sync_metadata,
            logger=logger,
        )

    async def run(self):
        """Serve requests over HTTP if it is configured, otherwise over standard input and output."""
        if self.http_settings is not None:
            await serve_mcp_http(self.server, self.http_settings)
            return
        await self.runtime_service.run(
            server=self.server,
            logger=logger,
            stdio_server_fn=stdio_server,
        )


async def async_main():
    """Create the server and run it until the client disconnects or a signal arrives."""
    await bootstrap_async_main()


def main():
    """Start the server process."""
    bootstrap_main()


if __name__ == "__main__":
    main()
