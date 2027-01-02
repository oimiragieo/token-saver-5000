"""The persistence service restores stored documents and file sync records at start."""

from __future__ import annotations

import asyncio
import importlib
from unittest.mock import Mock

from src.code_compression_adapter import CodeCompressionAdapter
from src.handlers.ingest_state import save_document
from src.persistence import PersistenceManager
from src.semantic_modulator.app.persistence_orchestration_service import (
    PersistenceOrchestrationService,
)


def test_load_file_sync_metadata_imports_when_present():
    module = importlib.import_module("src.semantic_modulator.app.persistence_orchestration_service")
    service = module.PersistenceOrchestrationService()

    persistence = Mock()
    persistence.load_file_sync_metadata.return_value = {"doc1": {"checksum": "abc"}}
    sync_manager = Mock()
    logger = Mock()

    service.load_file_sync_metadata(
        persistence=persistence,
        sync_manager=sync_manager,
        logger=logger,
    )

    sync_manager.import_metadata.assert_called_once_with({"doc1": {"checksum": "abc"}})


def test_save_file_sync_metadata_warns_when_not_saved():
    module = importlib.import_module("src.semantic_modulator.app.persistence_orchestration_service")
    service = module.PersistenceOrchestrationService()

    sync_manager = Mock()
    sync_manager.export_metadata.return_value = {}
    persistence = Mock()
    persistence.save_file_sync_metadata.return_value = False
    logger = Mock()

    service.save_file_sync_metadata(
        sync_manager=sync_manager,
        persistence=persistence,
        logger=logger,
    )

    logger.warning.assert_called_once_with(
        "file_sync_save_warning", detail="No file sync metadata to save"
    )


def _stored_documents(tmp_path, *file_ids):
    """Save one document for each identifier and return the storage."""
    compressor = CodeCompressionAdapter()
    persistence = PersistenceManager(storage_dir=str(tmp_path))
    context = {"compressor": compressor, "persistence": persistence}
    for file_id in file_ids:
        compressor.ingest_file("The café opens at nine. Breakfast ends at eleven.", file_id)
        assert asyncio.run(save_document(context, file_id))
    return persistence


def _load(persistence):
    compressor, resource_manager, logger = CodeCompressionAdapter(), Mock(), Mock()
    PersistenceOrchestrationService.load_persisted_documents(
        compressor=compressor,
        persistence=persistence,
        resource_manager=resource_manager,
        logger=logger,
    )
    return compressor, resource_manager, logger


def test_stored_documents_are_available_after_a_restart(tmp_path):
    scoped = "scope__w=acme__f=minutes"
    compressor, resource_manager, logger = _load(_stored_documents(tmp_path, "menu", scoped))

    assert {"menu", scoped} <= set(compressor.graphs)
    registered = {
        call.args[0]: call.args[1] for call in resource_manager.register_document.mock_calls
    }
    assert set(registered) == {"menu", scoped}
    assert min(registered.values()) > 0
    logger.error.assert_not_called()


def test_a_damaged_document_does_not_prevent_the_start(tmp_path, monkeypatch):
    persistence = _stored_documents(tmp_path, "broken", "menu")
    load = persistence.load_document

    def load_document(file_id):
        if file_id == "broken":
            raise ValueError("damaged")
        return load(file_id)

    monkeypatch.setattr(persistence, "load_document", load_document)
    compressor, _, logger = _load(persistence)

    assert set(compressor.graphs) == {"menu"}
    assert logger.error.call_args.args == ("document_load_failed",)
    assert logger.error.call_args.kwargs["file_id"] == "broken"
