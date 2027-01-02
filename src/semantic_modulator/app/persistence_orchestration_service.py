"""Loading of stored documents, and loading and saving of the file sync metadata."""

from __future__ import annotations

from typing import Any


class PersistenceOrchestrationService:
    """Move documents and file sync metadata between memory and storage.

    Errors are logged, so that a damaged file does not prevent the start of the server.
    """

    @staticmethod
    def load_persisted_documents(
        *, compressor: Any, persistence: Any, resource_manager: Any, logger: Any
    ) -> None:
        """Load all stored documents and register their sizes with the resource manager.

        A document that cannot be loaded is logged and skipped.
        """
        try:
            file_ids = persistence.list_stored_document_ids()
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
                        compressor.restore_persisted_document(
                            file_id, data["chunks"], data["graph_data"], data["metadata"]
                        )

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

    @staticmethod
    def load_file_sync_metadata(*, persistence: Any, sync_manager: Any, logger: Any) -> None:
        """Load the file sync metadata into the sync manager."""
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

    @staticmethod
    def save_file_sync_metadata(*, sync_manager: Any, persistence: Any, logger: Any) -> None:
        """Save the file sync metadata of the sync manager."""
        try:
            metadata = sync_manager.export_metadata()
            success = persistence.save_file_sync_metadata(metadata)
            if success:
                logger.info("file_sync_save_complete", document_count=len(metadata))
            else:
                logger.warning("file_sync_save_warning", detail="No file sync metadata to save")
        except Exception as e:
            logger.error("file_sync_save_error", error=e)
