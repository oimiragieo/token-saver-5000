"""The context service creates the handler context and checks tool arguments."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from src.semantic_modulator.app.context_service import ServerContextService
from src.types import HandlerContext


class _Node:
    def __init__(self, text: str):
        self.text = text


def test_build_context_returns_every_required_key():
    module = importlib.import_module("src.semantic_modulator.app.context_service")
    service = module.ServerContextService()

    context = service.build_context(
        compressor=SimpleNamespace(chunks={}),
        blind_spot_detector=object(),
        halo_detector=object(),
        context_window_adapter=object(),
        multilevel_encoder=object(),
        focus_manager=object(),
        persistence=object(),
        resource_manager=object(),
        sync_manager=object(),
        version_manager=object(),
        path_validator=object(),
        ace_framework=object(),
        ace_contexts=object(),
        validate_file_id=lambda *_: None,
        validate_node_ids=lambda *_: None,
        validate_token_count=lambda *_: None,
        save_file_sync_metadata=lambda: None,
        tool_profile="core_stable",
        enabled_tool_names=["ingest_context"],
        retrieval_history={"doc": ["doc_n0"]},
    )

    assert context["retrieval_history"] == {"doc": ["doc_n0"]}
    assert context["tool_profile"] == "core_stable"
    assert context["enabled_tool_names"] == ["ingest_context"]
    assert callable(context["validate_file_id"])
    assert set(context) == HandlerContext.__required_keys__


def test_context_service_validate_file_id_not_found_has_helpful_message():
    module = importlib.import_module("src.semantic_modulator.app.context_service")
    service = module.ServerContextService()
    compressor = SimpleNamespace(chunks={"doc_a_n0": _Node("x")})

    with pytest.raises(ValueError, match="Document 'missing' not found"):
        service.validate_file_id(compressor=compressor, file_id="missing", must_exist=True)


@pytest.mark.parametrize(
    "node_id,expected",
    [
        ("doc_n1", "doc"),
        ("src/file.py::ClassName", "src/file.py"),
    ],
)
def test_context_service_extract_file_id(node_id: str, expected: str):
    module = importlib.import_module("src.semantic_modulator.app.context_service")
    service = module.ServerContextService()

    assert service.extract_file_id_from_node(node_id) == expected


def test_message_for_unknown_node_ids_names_the_ids_and_their_document():
    compressor = SimpleNamespace(chunks={"known_n0": None, "other_n0": None})

    with pytest.raises(ValueError, match="other_n9") as error:
        ServerContextService().validate_node_ids(
            compressor=compressor, node_ids=["known_n0", "other_n9"]
        )
    assert "Valid nodes for 'other': ['other_n0']" in str(error.value)

    with pytest.raises(ValueError, match="missing_n1") as error:
        ServerContextService().validate_node_ids(compressor=compressor, node_ids=["missing_n1"])
    assert "No nodes found for 'missing'" in str(error.value)


def test_file_id_is_known_when_the_compressor_has_nodes_of_the_document():
    compressor = SimpleNamespace(chunks={"doc_n0": None, "module.py::name": None})
    service = ServerContextService()

    for file_id in ("doc", "module.py"):
        service.validate_file_id(compressor=compressor, file_id=file_id)
    with pytest.raises(ValueError, match="Available documents: \\['doc', 'module.py'\\]"):
        service.validate_file_id(compressor=compressor, file_id="doc_n0")
