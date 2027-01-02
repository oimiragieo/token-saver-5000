from __future__ import annotations

import numpy as np

import src.multimodal_compressor as mm
from src.multimodal_compressor import ModalityType, MultiModalCompressor, MultiModalNode
from unittest.mock import MagicMock
from unittest.mock import patch
import pytest
import sys


class _DummyEncoder:
    def __init__(self, dim: int = 4):
        self._dim = dim

    def get_sentence_embedding_dimension(self):
        return self._dim

    def encode(self, items, show_progress_bar: bool = True):
        out = []
        for item in items:
            if hasattr(item, "size"):  # stands for a PIL image
                seed = 7
            else:
                text = str(item)
                seed = len(text)
            rng = np.random.default_rng(seed)
            out.append(rng.random(self._dim))
        return np.array(out)


class _DummyManager:
    def get_text_embedder(self):
        return _DummyEncoder()

    def get_code_embedder(self):
        return _DummyEncoder()

    def get_image_embedder(self):
        return _DummyEncoder()


def test_multimodal_node_defaults():
    node = MultiModalNode(
        node_id="n1",
        modality=ModalityType.TEXT,
        content="x",
        embedding=np.array([1.0, 0.0]),
    )
    assert node.metadata == {}


def test_ingest_search_get_content_and_summary(monkeypatch):
    monkeypatch.setattr(mm, "EmbeddingManager", _DummyManager)
    compressor = MultiModalCompressor(use_clip_for_images=False, use_codebert_for_code=False)

    # This replacement makes the image branch work without PIL.
    monkeypatch.setattr(compressor, "_encode_image", lambda _img: None)
    stats = compressor.ingest_mixed_content(
        [
            {"type": "text", "content": "alpha documentation", "metadata": {"file": "README.md"}},
            {"type": "code", "content": "def train(): pass", "metadata": {"file": "train.py"}},
            {"type": "image", "content": b"\x89PNG", "metadata": {"file": "diagram.png"}},
            {"type": "unknown", "content": "123", "metadata": {"file": "misc.txt"}},
        ],
        project_id="proj",
        similarity_threshold=0.0,
    )
    assert stats["project_id"] == "proj"
    assert stats["total_nodes"] >= 3
    assert "nodes_by_modality" in stats

    all_results = compressor.search_cross_modal(
        "train", query_type="text", project_id="proj", top_k=5
    )
    assert all_results

    code_only = compressor.search_cross_modal(
        "train", query_type="code", project_id="proj", top_k=5, filter_modality="code"
    )
    assert all(r[2] == "code" for r in code_only)

    unknown_query = compressor.search_cross_modal("fallback", query_type="weird", project_id="proj")
    assert unknown_query

    # The content of an image node is returned as base64.
    compressor.nodes["proj_img_manual"] = MultiModalNode(
        node_id="proj_img_manual",
        modality=ModalityType.IMAGE,
        content=b"\x89PNG",
        embedding=np.array([0.1, 0.2, 0.3, 0.4]),
        metadata={"file": "manual.png"},
    )
    image_payload = compressor.get_node_content("proj_img_manual")
    assert image_payload["content_type"] == "base64"
    assert image_payload["modality"] == "image"

    text_id = next(iter([nid for nid in compressor.nodes if nid.startswith("proj_n")]))
    text_payload = compressor.get_node_content(text_id)
    assert text_payload["content_type"] == "text"

    missing = compressor.get_node_content("missing")
    assert "error" in missing

    summary = compressor.generate_multimodal_summary("proj")
    assert "MULTI-MODAL PROJECT: proj" in summary

    assert compressor.generate_multimodal_summary("unknown") == "Project unknown not found"


def test_search_image_query_returns_empty_when_encoder_absent(monkeypatch):
    monkeypatch.setattr(mm, "EmbeddingManager", _DummyManager)
    compressor = MultiModalCompressor(use_clip_for_images=False, use_codebert_for_code=False)
    compressor.nodes["proj_n0"] = MultiModalNode(
        node_id="proj_n0",
        modality=ModalityType.TEXT,
        content="hello",
        embedding=np.array([0.1, 0.2, 0.3, 0.4]),
    )
    result = compressor.search_cross_modal(b"img", query_type="image", project_id="proj")
    assert result == []


def _compressor(monkeypatch) -> MultiModalCompressor:
    monkeypatch.setattr(mm, "EmbeddingManager", _DummyManager)
    return MultiModalCompressor(use_clip_for_images=False, use_codebert_for_code=False)


def test_image_can_be_passed_as_a_path(monkeypatch, tmp_path):
    compressor = _compressor(monkeypatch)
    monkeypatch.setattr(compressor, "_encode_image", lambda _image: np.ones(4))
    image = tmp_path / "diagram.png"
    image.write_bytes(b"png")

    compressor.ingest_mixed_content([{"type": "image", "path": str(image)}], "docs")

    assert compressor.nodes["docs_n0"].content == b"png"


def test_projects_with_similar_ids_stay_separate(monkeypatch):
    compressor = _compressor(monkeypatch)
    compressor.ingest_mixed_content([{"type": "text", "content": "first"}], "app")
    compressor.ingest_mixed_content([{"type": "text", "content": "second"}], "app2")

    results = compressor.search_cross_modal("first", project_id="app")

    assert [node_id for node_id, _, _ in results] == ["app_n0"]


def test_embeddings_of_different_sizes_are_not_compared(monkeypatch):
    compressor = _compressor(monkeypatch)
    monkeypatch.setattr(compressor, "_encode_image", lambda _image: np.ones(6))
    items = [
        {"type": "text", "content": "same"},
        {"type": "text", "content": "same"},
        {"type": "image", "content": b"png"},
    ]

    compressor.ingest_mixed_content(items, "mixed")

    assert list(compressor.graphs["mixed"].edges) == [("mixed_n0", "mixed_n1")]
    assert len(compressor.search_cross_modal("same", project_id="mixed")) == 2


def test_a_project_without_items_is_empty(monkeypatch):
    compressor = _compressor(monkeypatch)
    compressor.ingest_mixed_content([], "empty")
    assert len(compressor.graphs["empty"]) == 0


class TestMultimodalCompressor:
    @pytest.mark.parametrize(
        "method", ["get_embedding_dimension", "get_sentence_embedding_dimension"]
    )
    def test_text_encoder_dimension(self, method):
        from types import SimpleNamespace

        from src.multimodal_compressor import MultiModalCompressor

        with patch("src.multimodal_compressor.EmbeddingManager") as factory:
            factory.return_value.get_text_embedder.return_value = SimpleNamespace(
                **{method: lambda: 384}
            )
            assert MultiModalCompressor(use_clip_for_images=False).embedding_dim == 384

    def test_encode_image_no_encoder(self):
        from src.multimodal_compressor import MultiModalCompressor

        mc = MultiModalCompressor.__new__(MultiModalCompressor)
        mc.image_encoder = None
        result = mc._encode_image(b"fake_image_data")
        assert result is None

    def test_encode_image_exception(self):
        from src.multimodal_compressor import MultiModalCompressor

        mc = MultiModalCompressor.__new__(MultiModalCompressor)
        mc.image_encoder = MagicMock()

        pillow = MagicMock()
        pillow.Image.open.side_effect = Exception("bad image")
        with patch.dict(sys.modules, {"PIL": pillow}):
            result = mc._encode_image(b"bad data")
        assert result is None
        pillow.Image.open.assert_called_once()
        mc.image_encoder.encode.assert_not_called()


class TestMultimodalCompressor_boost4:
    def test_clip_load_exception(self):
        from src.multimodal_compressor import MultiModalCompressor

        with patch("src.multimodal_compressor.EmbeddingManager") as mock_em:
            mock_mgr = MagicMock()
            mock_mgr.get_text_embedder.return_value = MagicMock(
                get_sentence_embedding_dimension=lambda: 384
            )
            mock_mgr.get_image_embedder.side_effect = Exception("CLIP not available")
            mock_em.return_value = mock_mgr
            comp = MultiModalCompressor(use_clip_for_images=True)
            assert comp.image_encoder is None

    def test_codebert_encoder(self):
        from src.multimodal_compressor import MultiModalCompressor

        with patch("src.multimodal_compressor.EmbeddingManager") as mock_em:
            mock_mgr = MagicMock()
            mock_mgr.get_text_embedder.return_value = MagicMock(
                get_sentence_embedding_dimension=lambda: 384
            )
            mock_mgr.get_code_embedder.return_value = MagicMock()
            mock_em.return_value = mock_mgr
            comp = MultiModalCompressor(use_codebert_for_code=True)
            assert comp.code_encoder == mock_mgr.get_code_embedder.return_value

    def test_generate_summary_with_code_and_image_nodes(self):
        import networkx as nx
        from src.multimodal_compressor import MultiModalCompressor, ModalityType, MultiModalNode

        with patch("src.multimodal_compressor.EmbeddingManager") as mock_em:
            mock_mgr = MagicMock()
            mock_mgr.get_text_embedder.return_value = MagicMock(
                get_sentence_embedding_dimension=lambda: 384
            )
            mock_em.return_value = mock_mgr
            comp = MultiModalCompressor()

            graph = nx.Graph()
            for i in range(4):
                nid = f"proj_text_{i}"
                graph.add_node(nid)
                comp.nodes[nid] = MultiModalNode(
                    node_id=nid,
                    content=f"text content {i}",
                    modality=ModalityType.TEXT,
                    embedding=np.random.rand(384),
                    importance=0.5,
                    metadata={},
                )
            for i in range(4):
                nid = f"proj_code_{i}"
                graph.add_node(nid)
                comp.nodes[nid] = MultiModalNode(
                    node_id=nid,
                    content=f"def func_{i}(): pass",
                    modality=ModalityType.CODE,
                    embedding=np.random.rand(384),
                    importance=0.6,
                    metadata={"file": f"file_{i}.py"},
                )
            for i in range(4):
                nid = f"proj_img_{i}"
                graph.add_node(nid)
                comp.nodes[nid] = MultiModalNode(
                    node_id=nid,
                    content="x" * 2048,
                    modality=ModalityType.IMAGE,
                    embedding=np.random.rand(384),
                    importance=0.4,
                    metadata={"file": f"img_{i}.png"},
                )
            graph.add_edge("proj_text_0", "proj_code_0", connection_type="cross_modal", weight=0.7)
            comp.graphs["proj"] = graph

            result = comp.generate_multimodal_summary("proj")
            assert "CODE" in result
            assert "IMAGE" in result

    def test_unknown_query_type(self):
        from src.multimodal_compressor import MultiModalCompressor

        with patch("src.multimodal_compressor.EmbeddingManager") as mock_em:
            mock_mgr = MagicMock()
            mock_encoder = MagicMock(get_sentence_embedding_dimension=lambda: 384)
            mock_encoder.encode.return_value = [np.random.rand(384)]
            mock_mgr.get_text_embedder.return_value = mock_encoder
            mock_em.return_value = mock_mgr
            comp = MultiModalCompressor()
            comp.nodes = {}
            result = comp.search_cross_modal("hello", query_type="unknown")
            assert result == []
