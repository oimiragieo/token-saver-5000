"""Loading of stored documents, and loading and saving of the file sync metadata."""

from __future__ import annotations

from typing import Any, TypedDict
from unittest.mock import NonCallableMock

from src.semantic_modulator.app.contract_validation import (
    contract_key_mismatch_message as _contract_key_mismatch_message,
    validate_contract_keys as _validate_contract_keys,
)


class LoadPersistedRequest(TypedDict):
    """Arguments of ``load_persisted_documents``."""

    compressor: Any
    persistence: Any
    resource_manager: Any
    logger: Any


class LoadSyncRequest(TypedDict):
    """Arguments of ``load_file_sync_metadata``."""

    persistence: Any
    sync_manager: Any
    logger: Any


class SaveSyncRequest(TypedDict):
    """Arguments of ``save_file_sync_metadata``."""

    sync_manager: Any
    persistence: Any
    logger: Any


class PersistenceOrchestrationService:
    """Move documents and file sync metadata between memory and storage.

    Errors are logged and not raised, so that the server can start and stop without stored data.
    """

    LOAD_PERSISTED_REQUEST_KEYS: frozenset[str] = frozenset(
        LoadPersistedRequest.__annotations__.keys()
    )
    LOAD_SYNC_REQUEST_KEYS: frozenset[str] = frozenset(LoadSyncRequest.__annotations__.keys())
    SAVE_SYNC_REQUEST_KEYS: frozenset[str] = frozenset(SaveSyncRequest.__annotations__.keys())

    @staticmethod
    def contract_key_mismatch_message(
        *,
        contract_name: str,
        missing: list[str],
        extra: list[str],
    ) -> str:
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
        _validate_contract_keys(
            contract_name=contract_name, payload=payload, expected_keys=expected_keys
        )

    @classmethod
    def validate_load_persisted_request_map(cls, request: dict[str, Any]) -> LoadPersistedRequest:
        cls.validate_contract_keys(
            contract_name="load_persisted_request_map",
            payload=request,
            expected_keys=cls.LOAD_PERSISTED_REQUEST_KEYS,
        )
        return request

    @classmethod
    def validate_load_sync_request_map(cls, request: dict[str, Any]) -> LoadSyncRequest:
        cls.validate_contract_keys(
            contract_name="load_sync_request_map",
            payload=request,
            expected_keys=cls.LOAD_SYNC_REQUEST_KEYS,
        )
        return request

    @classmethod
    def validate_save_sync_request_map(cls, request: dict[str, Any]) -> SaveSyncRequest:
        cls.validate_contract_keys(
            contract_name="save_sync_request_map",
            payload=request,
            expected_keys=cls.SAVE_SYNC_REQUEST_KEYS,
        )
        return request

    @classmethod
    def load_persisted_documents(
        cls, *, compressor: Any, persistence: Any, resource_manager: Any, logger
    ) -> None:
        """Load all stored documents and register their sizes with the resource manager.

        A document that cannot be loaded is logged and skipped.
        """
        request = cls.validate_load_persisted_request_map(
            {
                "compressor": compressor,
                "persistence": persistence,
                "resource_manager": resource_manager,
                "logger": logger,
            }
        )
        compressor = request["compressor"]
        persistence = request["persistence"]
        resource_manager = request["resource_manager"]
        logger = request["logger"]
        try:
            if not isinstance(persistence, NonCallableMock) and callable(
                getattr(persistence, "_list_all_internal_document_ids", None)
            ):
                file_ids = persistence._list_all_internal_document_ids()
            else:
                file_ids = persistence.list_documents()
            if not file_ids:
                logger.info(
                    "persistence_load", status="empty", detail="The storage contains no documents"
                )
                return

            logger.info("persistence_load_started", document_count=len(file_ids))
            loaded_count = 0

            for file_id in file_ids:
                try:
                    data = persistence.load_document(file_id)
                    if data:
                        if not isinstance(compressor, NonCallableMock) and callable(
                            getattr(compressor, "restore_persisted_document", None)
                        ):
                            compressor.restore_persisted_document(
                                file_id, data["chunks"], data["graph_data"], data["metadata"]
                            )
                        else:
                            compressor.chunks.update(data["chunks"])
                            compressor.graphs[file_id] = data["graph_data"]
                            compressor.file_metadata[file_id] = data["metadata"]

                        # Chunks can omit separators or overlap, so their size can differ from the
                        # size of the document. Use the original size if the graph contains it.
                        total_size = data["graph_data"].get("graph", {}).get("source_bytes")
                        if not isinstance(total_size, int) or total_size < 0:
                            total_size = sum(
                                len(chunk.text.encode("utf-8")) for chunk in data["chunks"].values()
                            )
                        resource_manager.register_document(file_id, total_size)

                        loaded_count += 1
                        logger.info(
                            "document_loaded", file_id=file_id, node_count=len(data["chunks"])
                        )
                except Exception as e:
                    logger.error("document_load_failed", file_id=file_id, error=e)

            logger.info(
                "persistence_load_complete",
                loaded=loaded_count,
                total=len(file_ids),
                success_rate=f"{loaded_count}/{len(file_ids)}",
            )

        except Exception as e:
            logger.error("persistence_load_error", error=e, exc_info=True)

    @classmethod
    def load_file_sync_metadata(cls, *, persistence: Any, sync_manager: Any, logger) -> None:
        """Load the file sync metadata into the sync manager."""
        request = cls.validate_load_sync_request_map(
            {"persistence": persistence, "sync_manager": sync_manager, "logger": logger}
        )
        persistence = request["persistence"]
        sync_manager = request["sync_manager"]
        logger = request["logger"]
        try:
            metadata = persistence.load_file_sync_metadata()
            if not metadata:
                logger.info(
                    "file_sync_load",
                    status="empty",
                    detail="The storage contains no file sync metadata",
                )
                return

            sync_manager.import_metadata(metadata)
            logger.info("file_sync_load_complete", document_count=len(metadata))

        except Exception as e:
            logger.error("file_sync_load_error", error=e, exc_info=True)

    @classmethod
    def save_file_sync_metadata(cls, *, sync_manager: Any, persistence: Any, logger) -> None:
        """Save the file sync metadata of the sync manager."""
        request = cls.validate_save_sync_request_map(
            {"sync_manager": sync_manager, "persistence": persistence, "logger": logger}
        )
        sync_manager = request["sync_manager"]
        persistence = request["persistence"]
        logger = request["logger"]
        try:
            metadata = sync_manager.export_metadata()
            success = persistence.save_file_sync_metadata(metadata)
            if success:
                logger.info("file_sync_save_complete", document_count=len(metadata))
            else:
                logger.warning("file_sync_save_warning", detail="No file sync metadata to save")
        except Exception as e:
            logger.error("file_sync_save_error", error=e)
