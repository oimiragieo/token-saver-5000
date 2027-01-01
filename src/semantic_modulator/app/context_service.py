"""Creation of the handler context and checks of tool arguments."""

from __future__ import annotations

from typing import Any, Callable

from src.node_identity import extract_file_id_from_node
from src.semantic_modulator.app.contract_validation import (
    contract_key_mismatch_message as _contract_key_mismatch_message,
    validate_contract_keys as _validate_contract_keys,
)
from src.types import HandlerContext


class ServerContextService:
    """Create the context of the tool handlers and check tool arguments."""

    CONTEXT_MAP_KEYS: frozenset[str] = frozenset(
        {
            "compressor",
            "blind_spot_detector",
            "halo_detector",
            "context_window_adapter",
            "multilevel_encoder",
            "focus_manager",
            "persistence",
            "resource_manager",
            "sync_manager",
            "version_manager",
            "path_validator",
            "ace_framework",
            "ace_contexts",
            "validate_file_id",
            "validate_node_ids",
            "validate_token_count",
            "save_file_sync_metadata",
            "tool_profile",
            "enabled_tool_names",
            "retrieval_history",
        }
    )

    @staticmethod
    def contract_key_mismatch_message(
        *,
        contract_name: str,
        missing: list[str],
        extra: list[str],
    ) -> str:
        """Return the error message for missing and unexpected keys."""
        return _contract_key_mismatch_message(
            contract_name=contract_name, missing=missing, extra=extra
        )

    @classmethod
    def validate_contract_keys(
        cls,
        *,
        contract_name: str,
        payload: dict[str, Any],
        expected_keys: frozenset[str],
    ) -> None:
        """Raise ValueError unless ``payload`` has exactly the expected keys."""
        _validate_contract_keys(
            contract_name=contract_name, payload=payload, expected_keys=expected_keys
        )

    @classmethod
    def validate_context_map(cls, context: dict[str, Any]) -> HandlerContext:
        """Raise ValueError unless the context has exactly the keys in ``CONTEXT_MAP_KEYS``."""
        cls.validate_contract_keys(
            contract_name="context_map",
            payload=context,
            expected_keys=cls.CONTEXT_MAP_KEYS,
        )
        return context

    @staticmethod
    def extract_file_id_from_node(node_id: str) -> str:
        return extract_file_id_from_node(node_id)

    def build_context(
        self,
        *,
        compressor: Any,
        blind_spot_detector: Any,
        halo_detector: Any,
        context_window_adapter: Any,
        multilevel_encoder: Any,
        focus_manager: Any,
        persistence: Any,
        resource_manager: Any,
        sync_manager: Any,
        version_manager: Any,
        path_validator: Any,
        ace_framework: Any,
        ace_contexts: Any,
        validate_file_id: Callable[..., None],
        validate_node_ids: Callable[..., None],
        validate_token_count: Callable[..., None],
        save_file_sync_metadata: Callable[[], None],
        tool_profile: str,
        enabled_tool_names: list[str],
        retrieval_history: dict[str, list[str]],
    ) -> HandlerContext:
        return self.validate_context_map(
            {
                "compressor": compressor,
                "blind_spot_detector": blind_spot_detector,
                "halo_detector": halo_detector,
                "context_window_adapter": context_window_adapter,
                "multilevel_encoder": multilevel_encoder,
                "focus_manager": focus_manager,
                "persistence": persistence,
                "resource_manager": resource_manager,
                "sync_manager": sync_manager,
                "version_manager": version_manager,
                "path_validator": path_validator,
                "ace_framework": ace_framework,
                "ace_contexts": ace_contexts,
                "validate_file_id": validate_file_id,
                "validate_node_ids": validate_node_ids,
                "validate_token_count": validate_token_count,
                "save_file_sync_metadata": save_file_sync_metadata,
                "tool_profile": tool_profile,
                "enabled_tool_names": enabled_tool_names,
                "retrieval_history": retrieval_history,
            }
        )

    def validate_file_id(self, *, compressor: Any, file_id: str, must_exist: bool = True) -> None:
        """Raise ValueError if ``file_id`` is empty or, with ``must_exist``, unknown."""
        if not file_id:
            raise ValueError("file_id cannot be empty")

        if must_exist and file_id not in compressor.chunks:
            available = list(
                {self.extract_file_id_from_node(node_id) for node_id in compressor.chunks.keys()}
            )
            raise ValueError(
                f"Document '{file_id}' not found. "
                f"Available documents: {available if available else '(none)'}\n"
                f"Add the document with ingest_context() first."
            )

    def validate_node_ids(self, *, compressor: Any, node_ids: list[str]) -> None:
        """Raise ValueError if the list is empty or contains an unknown node ID.

        The message lists valid node IDs of the document to which the first ID belongs.
        """
        if not node_ids:
            raise ValueError("node_ids list cannot be empty")

        invalid_nodes = [node_id for node_id in node_ids if node_id not in compressor.chunks]
        if invalid_nodes:
            file_id = self.extract_file_id_from_node(node_ids[0])
            valid_nodes = [
                node_id
                for node_id in compressor.chunks.keys()
                if self.extract_file_id_from_node(node_id) == file_id
            ]
            raise ValueError(
                f"Invalid node IDs: {invalid_nodes[:3]}\n"
                f"Use read_skeleton('{file_id}') to see the valid node IDs.\n"
                f"Valid nodes for '{file_id}': {valid_nodes[:5]}..."
                if valid_nodes
                else f"No nodes found for '{file_id}'. The document may not be ingested."
            )

    @staticmethod
    def validate_token_count(*, available_tokens: int, max_tokens: int | None = None) -> None:
        """Raise ValueError unless ``available_tokens`` is between 1 and ``max_tokens``."""
        if available_tokens < 0:
            raise ValueError(f"available_tokens must be non-negative, got {available_tokens}")

        if available_tokens == 0:
            raise ValueError(
                "available_tokens is 0, so there is no space for content.\n"
                "Provide a positive number, for example 10000."
            )

        if max_tokens is not None and available_tokens > max_tokens:
            raise ValueError(
                f"available_tokens ({available_tokens}) exceeds max_tokens ({max_tokens})\n"
                "available_tokens should be ≤ max_tokens."
            )
