"""Steps that the server runs when it starts and stops."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class ServerLifecycleService:
    """Load the stored state at the start and save the file sync metadata at the end."""

    @staticmethod
    def startup(
        *,
        load_persisted_documents: Callable[[], None],
        load_file_sync_metadata: Callable[[], None],
        logger: Any,
    ) -> None:
        """Load the stored documents, then the file sync metadata."""
        logger.info("server_startup", phase="initializing")
        load_persisted_documents()
        load_file_sync_metadata()
        logger.info("server_startup", phase="complete")

    @staticmethod
    def shutdown(*, save_file_sync_metadata: Callable[[], None], logger: Any) -> bool:
        """Save the file sync metadata. An error is logged and does not stop the shutdown.

        Returns:
            False, so that ``__aexit__`` does not suppress an exception of the server.
        """
        logger.info("server_shutdown", phase="started")
        try:
            save_file_sync_metadata()
            logger.info("server_shutdown", phase="state_persisted")
        except Exception as e:  # pragma: no cover - exercised via server integration tests
            logger.error("server_shutdown_error", error=e, exc_info=True)

        logger.info("server_shutdown", phase="complete")
        return False
