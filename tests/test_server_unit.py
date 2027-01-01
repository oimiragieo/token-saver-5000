"""Initialization, loading of documents and validation helpers of the server, and ACE contexts."""

import pytest
from unittest.mock import Mock, patch

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.server import SemanticModulatorServer, ACEContextManager
from src.semantic_compressor import SemanticNode
import numpy as np


class TestACEContextManager:
    def test_initialization_with_default_limit(self):
        manager = ACEContextManager()
        assert manager.max_contexts == 100
        assert len(manager) == 0

    def test_initialization_with_custom_limit(self):
        manager = ACEContextManager(max_contexts=50)
        assert manager.max_contexts == 50
        assert len(manager) == 0

    def test_initialization_with_unlimited(self):
        manager = ACEContextManager(max_contexts=0)
        assert manager.max_contexts == 0
        assert len(manager) == 0

    def test_add_context_below_limit(self):
        manager = ACEContextManager(max_contexts=3)

        manager["ctx1"] = {"bullets": ["bullet1"]}
        manager["ctx2"] = {"bullets": ["bullet2"]}

        assert len(manager) == 2
        assert "ctx1" in manager
        assert "ctx2" in manager

    def test_lru_eviction_when_limit_exceeded(self):
        manager = ACEContextManager(max_contexts=3)

        manager["ctx1"] = {"bullets": ["bullet1"]}
        manager["ctx2"] = {"bullets": ["bullet2"]}
        manager["ctx3"] = {"bullets": ["bullet3"]}

        assert len(manager) == 3

        # ctx1 is the oldest context and is removed.
        manager["ctx4"] = {"bullets": ["bullet4"]}

        assert len(manager) == 3
        assert "ctx1" not in manager
        assert "ctx2" in manager
        assert "ctx3" in manager
        assert "ctx4" in manager

    def test_update_existing_context_moves_to_end(self):
        manager = ACEContextManager(max_contexts=3)

        manager["ctx1"] = {"bullets": ["bullet1"]}
        manager["ctx2"] = {"bullets": ["bullet2"]}
        manager["ctx3"] = {"bullets": ["bullet3"]}

        manager["ctx1"] = {"bullets": ["updated_bullet1"]}

        # ctx2 is the oldest context after the update of ctx1.
        manager["ctx4"] = {"bullets": ["bullet4"]}

        assert len(manager) == 3
        assert "ctx1" in manager
        assert "ctx2" not in manager
        assert "ctx3" in manager
        assert "ctx4" in manager

    def test_get_context_moves_to_end(self):
        manager = ACEContextManager(max_contexts=3)

        manager["ctx1"] = {"bullets": ["bullet1"]}
        manager["ctx2"] = {"bullets": ["bullet2"]}
        manager["ctx3"] = {"bullets": ["bullet3"]}

        _ = manager["ctx1"]

        # ctx2 is the oldest context after the access to ctx1.
        manager["ctx4"] = {"bullets": ["bullet4"]}

        assert len(manager) == 3
        assert "ctx1" in manager
        assert "ctx2" not in manager
        assert "ctx3" in manager
        assert "ctx4" in manager

    def test_unlimited_contexts_no_eviction(self):
        manager = ACEContextManager(max_contexts=0)

        for i in range(10):
            manager[f"ctx{i}"] = {"bullets": [f"bullet{i}"]}

        assert len(manager) == 10
        for i in range(10):
            assert f"ctx{i}" in manager

    def test_get_stats_with_contexts(self):
        manager = ACEContextManager(max_contexts=5)

        manager["ctx1"] = {"bullets": ["bullet1"]}
        manager["ctx2"] = {"bullets": ["bullet2"]}

        stats = manager.get_stats()

        assert stats["total_contexts"] == 2
        assert stats["max_contexts_limit"] == 5
        assert "ctx1" in stats["context_ids"]
        assert "ctx2" in stats["context_ids"]
        assert stats["approaching_limit"] is False  # 40%, the warning starts above 90%

    def test_get_stats_approaching_limit_warning(self):
        manager = ACEContextManager(max_contexts=10)

        # Nine contexts are exactly 90% of the limit.
        for i in range(9):
            manager[f"ctx{i}"] = {"bullets": [f"bullet{i}"]}

        stats = manager.get_stats()

        assert stats["approaching_limit"] is False

        manager["ctx9"] = {"bullets": ["bullet9"]}
        stats = manager.get_stats()

        manager = ACEContextManager(max_contexts=100)
        for i in range(91):
            manager[f"ctx{i}"] = {"bullets": [f"bullet{i}"]}

        stats = manager.get_stats()
        assert stats["approaching_limit"] is True  # 91 of 100 contexts

    def test_get_stats_unlimited_no_warning(self):
        manager = ACEContextManager(max_contexts=0)

        for i in range(100):
            manager[f"ctx{i}"] = {"bullets": [f"bullet{i}"]}

        stats = manager.get_stats()

        assert stats["max_contexts_limit"] == "unlimited"
        assert stats["approaching_limit"] is False


class TestSemanticModulatorServerInitialization:
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.BlindSpotDetector")
    @patch("src.server.HaloEffectDetector")
    @patch("src.server.PersistenceManager")
    @patch("src.server.ResourceManager")
    @patch("src.server.FileSyncManager")
    @patch("src.server.VersionManager")
    @patch("src.server.ACEFramework")
    def test_initialization_success(
        self,
        mock_ace,
        mock_version,
        mock_sync,
        mock_resource,
        mock_persistence,
        mock_halo,
        mock_blind_spot,
        mock_compressor,
    ):
        with patch.object(SemanticModulatorServer, "_load_persisted_documents") as mock_load_docs:
            with patch.object(
                SemanticModulatorServer, "_load_file_sync_metadata"
            ) as mock_load_sync:
                with patch.object(SemanticModulatorServer, "_setup_handlers") as mock_setup:
                    server = SemanticModulatorServer()

                    assert server.compressor is not None
                    assert server.blind_spot_detector is not None
                    assert server.halo_detector is not None
                    assert server.persistence is not None
                    assert server.resource_manager is not None
                    assert server.sync_manager is not None
                    assert server.version_manager is not None
                    assert server.ace_framework is not None

                    assert isinstance(server.ace_contexts, ACEContextManager)
                    assert server.ace_contexts.max_contexts == 100

                    # Documents are loaded in __aenter__, not in __init__.
                    mock_load_docs.assert_not_called()
                    mock_load_sync.assert_not_called()
                    mock_setup.assert_called_once()

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.BlindSpotDetector")
    @patch("src.server.HaloEffectDetector")
    @patch("src.server.PersistenceManager")
    @patch("src.server.ResourceManager")
    @patch("src.server.FileSyncManager")
    @patch("src.server.VersionManager")
    @patch("src.server.ACEFramework")
    def test_initialization_sets_afm_config(
        self,
        mock_ace,
        mock_version,
        mock_sync,
        mock_resource,
        mock_persistence,
        mock_halo,
        mock_blind_spot,
        mock_compressor,
    ):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            with patch("src.server.FocusManager") as mock_focus:
                SemanticModulatorServer()

                mock_focus.assert_called_once()
                call_args = mock_focus.call_args
                afm_config = call_args[0][0]

                assert afm_config.tau_high == 0.45
                assert afm_config.tau_mid == 0.25
                assert afm_config.half_life == 12
                assert afm_config.use_llm_importance is False
                assert afm_config.use_llm_compression is False

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.BlindSpotDetector")
    @patch("src.server.HaloEffectDetector")
    @patch("src.server.PersistenceManager")
    @patch("src.server.ResourceManager")
    @patch("src.server.FileSyncManager")
    @patch("src.server.VersionManager")
    @patch("src.server.ACEFramework")
    def test_initialization_sets_resource_limits(
        self,
        mock_ace,
        mock_version,
        mock_sync,
        mock_resource,
        mock_persistence,
        mock_halo,
        mock_blind_spot,
        mock_compressor,
    ):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            SemanticModulatorServer()

            mock_resource.assert_called_once()
            call_args = mock_resource.call_args[0][0]

            assert call_args.max_document_size_mb == 100.0
            assert call_args.max_total_storage_mb == 1024.0
            assert call_args.max_documents == 1000
            assert call_args.max_memory_mb == 2048.0

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.BlindSpotDetector")
    @patch("src.server.HaloEffectDetector")
    @patch("src.server.PersistenceManager")
    @patch("src.server.ResourceManager")
    @patch("src.server.FileSyncManager")
    @patch("src.server.VersionManager")
    @patch("src.server.ACEFramework")
    def test_initialization_reads_mcp_tool_profile_env(
        self,
        mock_ace,
        mock_version,
        mock_sync,
        mock_resource,
        mock_persistence,
        mock_halo,
        mock_blind_spot,
        mock_compressor,
    ):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
            patch(
                "src.server.MCPToolingGateway.resolve_tools_for_profile",
                return_value=("core_stable", [], False),
            ),
            patch.dict(os.environ, {"MCP_TOOL_PROFILE": "core_stable"}, clear=False),
        ):
            server = SemanticModulatorServer()
            assert server.tool_profile == "core_stable"

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.BlindSpotDetector")
    @patch("src.server.HaloEffectDetector")
    @patch("src.server.PersistenceManager")
    @patch("src.server.ResourceManager")
    @patch("src.server.FileSyncManager")
    @patch("src.server.VersionManager")
    @patch("src.server.ACEFramework")
    def test_initialization_falls_back_to_full_on_invalid_mcp_tool_profile(
        self,
        mock_ace,
        mock_version,
        mock_sync,
        mock_resource,
        mock_persistence,
        mock_halo,
        mock_blind_spot,
        mock_compressor,
    ):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
            patch(
                "src.server.MCPToolingGateway.resolve_tools_for_profile",
                return_value=("full", [], True),
            ),
            patch.dict(os.environ, {"MCP_TOOL_PROFILE": "broken_profile"}, clear=False),
        ):
            server = SemanticModulatorServer()
            assert server.tool_profile == "full"

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.BlindSpotDetector")
    @patch("src.server.HaloEffectDetector")
    @patch("src.server.PersistenceManager")
    @patch("src.server.ResourceManager")
    @patch("src.server.FileSyncManager")
    @patch("src.server.VersionManager")
    @patch("src.server.ACEFramework")
    def test_initialization_logs_active_tool_profile_with_count(
        self,
        mock_ace,
        mock_version,
        mock_sync,
        mock_resource,
        mock_persistence,
        mock_halo,
        mock_blind_spot,
        mock_compressor,
    ):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
            patch(
                "src.server.MCPToolingGateway.resolve_tools_for_profile",
                return_value=("core_stable", [Mock() for _ in range(7)], False),
            ),
            patch("src.server.logger.info") as mock_logger_info,
            patch.dict(os.environ, {"MCP_TOOL_PROFILE": "core_stable"}, clear=False),
        ):
            SemanticModulatorServer()

            assert any(
                call.args
                and call.args[0] == "mcp_tool_profile_active"
                and call.kwargs.get("profile") == "core_stable"
                and call.kwargs.get("enabled_tools") == 7
                for call in mock_logger_info.call_args_list
            )

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.BlindSpotDetector")
    @patch("src.server.HaloEffectDetector")
    @patch("src.server.PersistenceManager")
    @patch("src.server.ResourceManager")
    @patch("src.server.FileSyncManager")
    @patch("src.server.VersionManager")
    @patch("src.server.ACEFramework")
    def test_invalid_profile_logs_fallback_active_profile(
        self,
        mock_ace,
        mock_version,
        mock_sync,
        mock_resource,
        mock_persistence,
        mock_halo,
        mock_blind_spot,
        mock_compressor,
    ):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
            patch(
                "src.server.MCPToolingGateway.resolve_tools_for_profile",
                return_value=("full", [Mock() for _ in range(48)], True),
            ),
            patch("src.server.logger.info") as mock_logger_info,
            patch("src.server.logger.warning") as mock_logger_warning,
            patch.dict(os.environ, {"MCP_TOOL_PROFILE": "bad_profile"}, clear=False),
        ):
            SemanticModulatorServer()

            assert any(
                call.args and call.args[0] == "invalid_tool_profile"
                for call in mock_logger_warning.call_args_list
            )
            assert any(
                call.args
                and call.args[0] == "mcp_tool_profile_active"
                and call.kwargs.get("profile") == "full"
                and call.kwargs.get("enabled_tools") == 48
                for call in mock_logger_info.call_args_list
            )


class TestLoadPersistedDocuments:
    @pytest.mark.asyncio
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    async def test_load_documents_empty(self, mock_persistence_cls, mock_compressor_cls):
        mock_persistence = Mock()
        mock_persistence.list_documents.return_value = []
        mock_persistence_cls.return_value = mock_persistence

        with (patch.object(SemanticModulatorServer, "_setup_handlers"),):
            server = SemanticModulatorServer()

            await server.__aenter__()

            assert mock_persistence.list_documents.called
            assert mock_persistence.load_document.call_count == 0

    @pytest.mark.asyncio
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    @patch("src.server.ResourceManager")
    async def test_load_documents_success(
        self, mock_resource_cls, mock_persistence_cls, mock_compressor_cls
    ):
        mock_persistence = Mock()
        mock_persistence.list_documents.return_value = ["doc1", "doc2"]

        doc1_data = {
            "chunks": {
                "doc1_n0": SemanticNode(
                    node_id="doc1_n0",
                    text="chunk 1",
                    embedding=np.array([0.1] * 384),
                    importance=0.8,
                    metadata={"position": 0},
                )
            },
            "graph_data": {"nodes": ["doc1_n0"], "edges": []},
            "metadata": {"file_id": "doc1", "total_tokens": 100},
        }
        doc2_data = {
            "chunks": {
                "doc2_n0": SemanticNode(
                    node_id="doc2_n0",
                    text="chunk 2",
                    embedding=np.array([0.2] * 384),
                    importance=0.9,
                    metadata={"position": 0},
                )
            },
            "graph_data": {"nodes": ["doc2_n0"], "edges": []},
            "metadata": {"file_id": "doc2", "total_tokens": 150},
        }

        mock_persistence.load_document.side_effect = [doc1_data, doc2_data]
        mock_persistence_cls.return_value = mock_persistence

        mock_compressor = Mock()
        mock_compressor.chunks = {}
        mock_compressor.graphs = {}
        mock_compressor.file_metadata = {}
        mock_compressor_cls.return_value = mock_compressor

        mock_resource = Mock()
        mock_resource_cls.return_value = mock_resource

        with (patch.object(SemanticModulatorServer, "_setup_handlers"),):
            server = SemanticModulatorServer()

            await server.__aenter__()

            assert "doc1_n0" in server.compressor.chunks
            assert "doc2_n0" in server.compressor.chunks
            assert "doc1" in server.compressor.graphs
            assert "doc2" in server.compressor.graphs
            assert "doc1" in server.compressor.file_metadata
            assert "doc2" in server.compressor.file_metadata

            assert mock_resource.register_document.call_count == 2

    @pytest.mark.asyncio
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    async def test_load_documents_partial_failure(self, mock_persistence_cls, mock_compressor_cls):
        mock_persistence = Mock()
        mock_persistence.list_documents.return_value = ["doc1", "doc2", "doc3"]

        doc1_data = {
            "chunks": {
                "doc1_n0": SemanticNode(
                    node_id="doc1_n0",
                    text="chunk 1",
                    embedding=np.array([0.1] * 384),
                    importance=0.8,
                    metadata={"position": 0},
                )
            },
            "graph_data": {"nodes": ["doc1_n0"], "edges": []},
            "metadata": {"file_id": "doc1", "total_tokens": 100},
        }
        doc3_data = {
            "chunks": {
                "doc3_n0": SemanticNode(
                    node_id="doc3_n0",
                    text="chunk 3",
                    embedding=np.array([0.3] * 384),
                    importance=0.7,
                    metadata={"position": 0},
                )
            },
            "graph_data": {"nodes": ["doc3_n0"], "edges": []},
            "metadata": {"file_id": "doc3", "total_tokens": 200},
        }

        mock_persistence.load_document.side_effect = [
            doc1_data,
            Exception("Corrupted data"),
            doc3_data,
        ]
        mock_persistence_cls.return_value = mock_persistence

        mock_compressor = Mock()
        mock_compressor.chunks = {}
        mock_compressor.graphs = {}
        mock_compressor.file_metadata = {}
        mock_compressor_cls.return_value = mock_compressor

        with (patch.object(SemanticModulatorServer, "_setup_handlers"),):
            server = SemanticModulatorServer()

            await server.__aenter__()

            assert "doc1_n0" in server.compressor.chunks
            assert "doc3_n0" in server.compressor.chunks
            assert "doc2_n0" not in server.compressor.chunks

    @pytest.mark.asyncio
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    async def test_load_documents_exception_handling(
        self, mock_persistence_cls, mock_compressor_cls
    ):
        mock_persistence = Mock()
        mock_persistence.list_documents.side_effect = Exception("Database error")
        mock_persistence_cls.return_value = mock_persistence

        with (patch.object(SemanticModulatorServer, "_setup_handlers"),):
            server = SemanticModulatorServer()

            await server.__aenter__()

            assert server.persistence is not None


class TestLoadFileSyncMetadata:
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    @patch("src.server.FileSyncManager")
    def test_load_sync_metadata_empty(
        self, mock_sync_cls, mock_persistence_cls, mock_compressor_cls
    ):
        mock_persistence = Mock()
        mock_persistence.load_file_sync_metadata.return_value = {}
        mock_persistence_cls.return_value = mock_persistence

        mock_sync = Mock()
        mock_sync_cls.return_value = mock_sync

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            SemanticModulatorServer()

            assert (
                not mock_sync.import_metadata.called
                or mock_sync.import_metadata.call_args[0][0] == {}
            )

    @pytest.mark.asyncio
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    @patch("src.server.FileSyncManager")
    async def test_load_sync_metadata_success(
        self, mock_sync_cls, mock_persistence_cls, mock_compressor_cls
    ):
        metadata = {
            "doc1": {
                "file_path": "/path/to/doc1.txt",
                "last_modified": 1234567890.0,
                "checksum": "abc123",
            },
            "doc2": {
                "file_path": "/path/to/doc2.txt",
                "last_modified": 1234567900.0,
                "checksum": "def456",
            },
        }

        mock_persistence = Mock()
        mock_persistence.load_file_sync_metadata.return_value = metadata
        mock_persistence_cls.return_value = mock_persistence

        mock_sync = Mock()
        mock_sync_cls.return_value = mock_sync

        with (patch.object(SemanticModulatorServer, "_setup_handlers"),):
            server = SemanticModulatorServer()

            await server.__aenter__()

            mock_sync.import_metadata.assert_called_once_with(metadata)

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    @patch("src.server.FileSyncManager")
    def test_load_sync_metadata_exception_handling(
        self, mock_sync_cls, mock_persistence_cls, mock_compressor_cls
    ):
        mock_persistence = Mock()
        mock_persistence.load_file_sync_metadata.side_effect = Exception("IO error")
        mock_persistence_cls.return_value = mock_persistence

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            assert server.sync_manager is not None


class TestSaveFileSyncMetadata:
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    @patch("src.server.FileSyncManager")
    def test_save_sync_metadata_success(
        self, mock_sync_cls, mock_persistence_cls, mock_compressor_cls
    ):
        metadata = {
            "doc1": {
                "file_path": "/path/to/doc1.txt",
                "last_modified": 1234567890.0,
            }
        }

        mock_sync = Mock()
        mock_sync.export_metadata.return_value = metadata
        mock_sync_cls.return_value = mock_sync

        mock_persistence = Mock()
        mock_persistence.save_file_sync_metadata.return_value = True
        mock_persistence_cls.return_value = mock_persistence

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()
            server._save_file_sync_metadata()

            mock_sync.export_metadata.assert_called_once()
            mock_persistence.save_file_sync_metadata.assert_called_once_with(metadata)

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    @patch("src.server.FileSyncManager")
    def test_save_sync_metadata_failure(
        self, mock_sync_cls, mock_persistence_cls, mock_compressor_cls
    ):
        mock_sync = Mock()
        mock_sync.export_metadata.return_value = {}
        mock_sync_cls.return_value = mock_sync

        mock_persistence = Mock()
        mock_persistence.save_file_sync_metadata.return_value = False
        mock_persistence_cls.return_value = mock_persistence

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()
            server._save_file_sync_metadata()

            mock_persistence.save_file_sync_metadata.assert_called_once()

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    @patch("src.server.FileSyncManager")
    def test_save_sync_metadata_exception_handling(
        self, mock_sync_cls, mock_persistence_cls, mock_compressor_cls
    ):
        mock_sync = Mock()
        mock_sync.export_metadata.side_effect = Exception("Export error")
        mock_sync_cls.return_value = mock_sync

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            server._save_file_sync_metadata()


class TestBuildContext:
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_build_context_includes_all_components(self, mock_persistence_cls, mock_compressor_cls):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()
            context = server._build_context()

            required_keys = [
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
                "ace_framework",
                "ace_contexts",
                "validate_file_id",
                "validate_node_ids",
                "validate_token_count",
                "save_file_sync_metadata",
                "retrieval_history",
            ]

            for key in required_keys:
                assert key in context, f"Missing key: {key}"

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_build_context_validators_are_callable(self, mock_persistence_cls, mock_compressor_cls):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()
            context = server._build_context()

            assert callable(context["validate_file_id"])
            assert callable(context["validate_node_ids"])
            assert callable(context["validate_token_count"])
            assert callable(context["save_file_sync_metadata"])

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_build_context_includes_tool_profile_metadata(
        self, mock_persistence_cls, mock_compressor_cls
    ):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
            patch("src.server.MCPToolingGateway.resolve_tools_for_profile") as mock_resolve_tools,
            patch.dict(os.environ, {"MCP_TOOL_PROFILE": "core_stable"}, clear=False),
        ):
            mock_tools = [
                Mock(name="ingest_context"),
                Mock(name="read_skeleton"),
            ]
            # The name argument of Mock sets the name of the mock and not the attribute.
            mock_tools[0].name = "ingest_context"
            mock_tools[1].name = "read_skeleton"
            mock_resolve_tools.return_value = ("core_stable", mock_tools, False)

            server = SemanticModulatorServer()
            context = server._build_context()

            assert context["tool_profile"] == "core_stable"
            assert context["enabled_tool_names"] == ["ingest_context", "read_skeleton"]


class TestValidateFileId:
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_file_id_empty_string_raises(self, mock_persistence_cls, mock_compressor_cls):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            with pytest.raises(ValueError) as exc_info:
                server._validate_file_id("", must_exist=False)

            assert "cannot be empty" in str(exc_info.value)

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_file_id_exists_no_error(self, mock_persistence_cls, mock_compressor_cls):
        mock_compressor = Mock()
        mock_compressor.chunks = {}
        mock_compressor_cls.return_value = mock_compressor

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            server._validate_file_id("any_doc", must_exist=False)

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_file_id_not_exists_raises(self, mock_persistence_cls, mock_compressor_cls):
        mock_compressor = Mock()
        mock_compressor.chunks = {"other_doc_n0": Mock()}
        mock_compressor_cls.return_value = mock_compressor

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            with pytest.raises(ValueError) as exc_info:
                server._validate_file_id("doc1", must_exist=True)

            error_msg = str(exc_info.value)
            assert "not found" in error_msg
            assert "Available documents" in error_msg
            assert "ingest_context()" in error_msg

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_file_id_must_exist_false_allows_new(
        self, mock_persistence_cls, mock_compressor_cls
    ):
        mock_compressor = Mock()
        mock_compressor.chunks = {}
        mock_compressor_cls.return_value = mock_compressor

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            server._validate_file_id("new_doc", must_exist=False)


class TestValidateNodeIds:
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_node_ids_empty_list_raises(self, mock_persistence_cls, mock_compressor_cls):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            with pytest.raises(ValueError) as exc_info:
                server._validate_node_ids([])

            assert "cannot be empty" in str(exc_info.value)

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_node_ids_all_valid_no_error(self, mock_persistence_cls, mock_compressor_cls):
        mock_compressor = Mock()
        mock_compressor.chunks = {
            "doc1_n0": Mock(),
            "doc1_n1": Mock(),
            "doc1_n2": Mock(),
        }
        mock_compressor_cls.return_value = mock_compressor

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            server._validate_node_ids(["doc1_n0", "doc1_n1"])

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_node_ids_invalid_raises_helpful_error(
        self, mock_persistence_cls, mock_compressor_cls
    ):
        mock_compressor = Mock()
        mock_compressor.chunks = {
            "doc1_n0": Mock(),
            "doc1_n1": Mock(),
            "doc1_n2": Mock(),
        }
        mock_compressor_cls.return_value = mock_compressor

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            with pytest.raises(ValueError) as exc_info:
                server._validate_node_ids(["doc1_n99", "doc1_n98"])

            error_msg = str(exc_info.value)
            assert "Invalid node IDs" in error_msg
            assert "read_skeleton" in error_msg
            assert "Valid nodes for 'doc1'" in error_msg

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_node_ids_mixed_valid_invalid_raises(
        self, mock_persistence_cls, mock_compressor_cls
    ):
        mock_compressor = Mock()
        mock_compressor.chunks = {"doc1_n0": Mock(), "doc1_n1": Mock()}
        mock_compressor_cls.return_value = mock_compressor

        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            with pytest.raises(ValueError) as exc_info:
                server._validate_node_ids(["doc1_n0", "doc1_n99"])

            error_msg = str(exc_info.value)
            assert "Invalid node IDs" in error_msg
            assert "doc1_n99" in error_msg


class TestValidateTokenCount:
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_token_count_negative_raises(self, mock_persistence_cls, mock_compressor_cls):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            with pytest.raises(ValueError) as exc_info:
                server._validate_token_count(-100)

            assert "must be non-negative" in str(exc_info.value)

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_token_count_zero_raises(self, mock_persistence_cls, mock_compressor_cls):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            with pytest.raises(ValueError) as exc_info:
                server._validate_token_count(0)

            error_msg = str(exc_info.value)
            assert "no space for content" in error_msg
            assert "Provide a positive number" in error_msg

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_token_count_positive_no_error(
        self, mock_persistence_cls, mock_compressor_cls
    ):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            server._validate_token_count(1000)
            server._validate_token_count(100000)

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_token_count_exceeds_max_raises(
        self, mock_persistence_cls, mock_compressor_cls
    ):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            with pytest.raises(ValueError) as exc_info:
                server._validate_token_count(10000, max_tokens=5000)

            error_msg = str(exc_info.value)
            assert "exceeds max_tokens" in error_msg
            assert "should be ≤ max_tokens" in error_msg

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_validate_token_count_within_max_no_error(
        self, mock_persistence_cls, mock_compressor_cls
    ):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()

            server._validate_token_count(5000, max_tokens=10000)
            server._validate_token_count(5000, max_tokens=5000)


class TestCreateProgressBar:
    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_progress_bar_empty(self, mock_persistence_cls, mock_compressor_cls):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()
            bar = server._create_progress_bar(0.0)

            assert "░" in bar
            assert "[OK]" in bar

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_progress_bar_half(self, mock_persistence_cls, mock_compressor_cls):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()
            bar = server._create_progress_bar(50.0)

            assert "█" in bar
            assert "░" in bar
            assert "[OK]" in bar
            assert "50%" in bar

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_progress_bar_warning_threshold(self, mock_persistence_cls, mock_compressor_cls):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()
            bar = server._create_progress_bar(85.0)

            assert "█" in bar
            assert "[WARN]" in bar
            assert "85%" in bar

    @patch("src.server.CodeCompressionAdapter")
    @patch("src.server.PersistenceManager")
    def test_progress_bar_full(self, mock_persistence_cls, mock_compressor_cls):
        with (
            patch.object(SemanticModulatorServer, "_load_persisted_documents"),
            patch.object(SemanticModulatorServer, "_load_file_sync_metadata"),
            patch.object(SemanticModulatorServer, "_setup_handlers"),
        ):
            server = SemanticModulatorServer()
            bar = server._create_progress_bar(100.0)

            assert "█" in bar
            assert "[CRIT] FULL" in bar


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
