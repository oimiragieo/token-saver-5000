"""Different sources get different file IDs, even if the readable parts of the IDs are equal."""

import pytest
from src.connectors.web_connector import WebConnector
from src.connectors.github_connector import GitHubConnector
from src.connector_registry import ConnectorRegistry


def test_url_queries_and_paths_do_not_collide():
    urls = [
        "https://example.test/a/b?q=1",
        "https://example.test/a/b?q=2",
        "https://example.test/a-b?q=1",
    ]
    config = {"pages": [{"url": url, "content": "Text"} for url in urls]}
    documents = WebConnector().collect_documents(config)
    ids = [document.file_id for document in documents]
    assert len(set(ids)) == len(urls)
    assert ids == [document.file_id for document in WebConnector().collect_documents(config)]
    assert all("-v2-" in file_id for file_id in ids)


def test_github_component_boundaries_and_refs_do_not_collide():
    files = [
        {"path": "a/b", "ref": "main"},
        {"path": "a-b", "ref": "main"},
        {"path": "a/b", "ref": "other"},
        {"path": "a@b", "ref": "c"},
        {"path": "a", "ref": "b@c"},
    ]
    documents = GitHubConnector().collect_documents(
        {"repo": "owner/repo", "files": [{**file, "content": "Text"} for file in files]}
    )
    assert len({document.file_id for document in documents}) == len(files)


def test_sync_rejects_duplicate_source_identity():
    registry = ConnectorRegistry()
    registry.create_feed(
        name="duplicate",
        connector_type="web",
        config={"pages": [{"url": "https://example.test", "content": "Text"}] * 2},
    )
    with pytest.raises(ValueError, match="Duplicate connector source"):
        registry.collect_documents("duplicate")
