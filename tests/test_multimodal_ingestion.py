from unittest.mock import MagicMock

import pytest

from src import multimodal_ingestion
from src.multimodal_ingestion import (
    MultimodalIngestionService,
    build_multimodal_request,
    estimate_multimodal_payload_bytes,
)


def test_build_multimodal_request_normalizes_supported_payloads(tmp_path):
    image_path = tmp_path / "diagram.png"
    image_path.write_bytes(b"image-bytes")
    validator = MagicMock()
    validator.validate.return_value = str(image_path)

    content_items, manifest = build_multimodal_request(
        {
            "text_content": "Architecture overview",
            "code_content": "def deploy():\n    return True",
            "code_language": "python",
            "image_paths": [str(image_path)],
            "image_captions": {str(image_path): "Deployment diagram"},
            "image_ocr_text": {str(image_path): "Service A -> Service B"},
            "audio_items": [{"title": "Demo", "transcript": "Walkthrough transcript"}],
            "document_items": [
                {
                    "title": "Spec",
                    "text": "Document summary",
                    "image_paths": [str(image_path)],
                    "image_captions": {str(image_path): "Embedded figure"},
                }
            ],
        },
        path_validator=validator,
    )

    types = [item["type"] for item in content_items]
    assert types.count("text") >= 5
    assert "code" in types
    assert "image" in types
    assert any(entry.get("type") == "audio" for entry in manifest)
    assert any(entry.get("media_kind") == "image" for entry in manifest)


def test_text_documents_keep_their_titles_without_images():
    documents = [
        {"title": "Scope", "text": "Keep the full source."},
        {"title": "Review", "text": "Read each passage.", "image_paths": []},
    ]
    content, manifest = build_multimodal_request({"document_items": documents}, path_validator=None)

    assert [(item["metadata"]["title"], item["content"]) for item in content] == [
        ("Scope", "Keep the full source."),
        ("Review", "Read each passage."),
    ]
    assert manifest == [{"type": "document", "title": doc["title"]} for doc in documents]


def test_build_multimodal_request_rejects_video_payloads():
    with pytest.raises(ValueError, match="Video files are not supported"):
        build_multimodal_request(
            {"video_items": [{"path": "demo.mp4"}]}, path_validator=MagicMock()
        )


def test_build_multimodal_request_requires_audio_transcripts():
    with pytest.raises(ValueError, match="non-empty transcript"):
        build_multimodal_request({"audio_items": [{"title": "Demo"}]}, path_validator=MagicMock())


def test_build_multimodal_request_requires_supported_content():
    with pytest.raises(ValueError, match="At least one supported multimodal payload is required"):
        build_multimodal_request({}, path_validator=MagicMock())


def test_estimate_multimodal_payload_bytes_counts_binary_and_text():
    total = estimate_multimodal_payload_bytes([{"content": "hello"}, {"content": b"world"}])
    assert total == len(b"hello") + len(b"world")


def _texts(*contents):
    return [{"type": "text", "content": content, "metadata": {}} for content in contents]


def test_a_new_version_replaces_every_part_of_the_document():
    service = MultimodalIngestionService()
    service.ingest("guide", _texts("Install.", "Configure.", "Upgrade."), [])
    service.ingest("guide", _texts("Install."), [])

    assert list(service._compressor.nodes) == ["guide_n0"]


def test_the_store_removes_the_document_that_was_ingested_first(monkeypatch):
    monkeypatch.setattr(multimodal_ingestion, "MAX_MULTIMODAL_DOCUMENTS", 2)
    service = MultimodalIngestionService()
    for doc_id in ("first", "second", "first", "third"):
        service.ingest(doc_id, _texts(f"Text of the {doc_id} document."), [])

    with pytest.raises(ValueError, match="'second' not found"):
        service.get_project("second")
    assert set(service._compressor.nodes) == {"first_n0", "third_n0"}
    assert set(service._compressor.graphs) == {"first", "third"}
    assert service.search("first", "document")["total_results"] == 1
