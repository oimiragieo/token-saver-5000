"""The server loads its state at the start and saves it at shutdown, also after an error."""

import pytest
from unittest.mock import MagicMock

from src.server import SemanticModulatorServer


class TestServerLifecycle:
    @pytest.mark.asyncio
    async def test_server_lifespan_context_manager(self):
        server = SemanticModulatorServer()

        async with server as instance:
            assert instance is server, "Context manager should return server instance"

            assert hasattr(server, "compressor"), "Compressor should be initialized"
            assert hasattr(server, "server"), "MCP server should be initialized"

    @pytest.mark.asyncio
    async def test_server_persists_on_shutdown(self):
        server = SemanticModulatorServer()

        server._save_file_sync_metadata = MagicMock()

        async with server:
            # The saved state is not empty.
            server.compressor.chunks["test_n0"] = MagicMock()

        server._save_file_sync_metadata.assert_called_once()

    @pytest.mark.asyncio
    async def test_server_loads_state_on_startup(self):
        server = SemanticModulatorServer()

        server._load_persisted_documents = MagicMock()
        server._load_file_sync_metadata = MagicMock()

        async with server:
            server._load_persisted_documents.assert_called_once()
            server._load_file_sync_metadata.assert_called_once()

    @pytest.mark.asyncio
    async def test_server_handles_shutdown_errors(self):
        server = SemanticModulatorServer()

        server._save_file_sync_metadata = MagicMock(side_effect=RuntimeError("Save failed"))

        async with server:
            pass

        server._save_file_sync_metadata.assert_called_once()

    @pytest.mark.asyncio
    async def test_server_cleanup_on_exception(self):
        server = SemanticModulatorServer()

        server._save_file_sync_metadata = MagicMock()

        with pytest.raises(ValueError, match="Test exception"):
            async with server:
                raise ValueError("Test exception")

        server._save_file_sync_metadata.assert_called_once()


@pytest.mark.asyncio
async def test_server_initialization_sequence():
    server = SemanticModulatorServer()

    call_order = []

    original_load_docs = server._load_persisted_documents
    original_load_meta = server._load_file_sync_metadata
    original_save_meta = server._save_file_sync_metadata

    server._load_persisted_documents = lambda: call_order.append("load_docs")
    server._load_file_sync_metadata = lambda: call_order.append("load_meta")
    server._save_file_sync_metadata = lambda: call_order.append("save_meta")

    async with server:
        call_order.append("running")

    assert call_order == [
        "load_docs",
        "load_meta",
        "running",
        "save_meta",
    ], f"Incorrect initialization sequence: {call_order}"

    server._load_persisted_documents = original_load_docs
    server._load_file_sync_metadata = original_load_meta
    server._save_file_sync_metadata = original_save_meta


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
