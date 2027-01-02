"""Connector for the text of web pages."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from .base import BaseConnector, ConnectorDocument, require_content, source_file_id


class WebConnector(BaseConnector):
    connector_type = "web"
    description = "Convert the text of web pages into documents."

    def validate_config(self, config: dict[str, Any]) -> None:
        pages = config.get("pages")
        if not isinstance(pages, list) or not pages:
            raise ValueError("web connector requires a non-empty 'pages' list")
        for page in pages:
            if not isinstance(page, dict):
                raise ValueError("web connector requires an object for every entry of 'pages'")
            url = page.get("url")
            if not isinstance(url, str) or not url.strip():
                raise ValueError(
                    "web connector requires a non-empty 'url' for every entry of 'pages'"
                )
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(f"web connector requires an http or https URL in 'url', got {url}")
            require_content(page, "web", page["url"])

    def collect_documents(self, config: dict[str, Any]) -> list[ConnectorDocument]:
        self.validate_config(config)
        documents: list[ConnectorDocument] = []
        for page in config["pages"]:
            url = page["url"].strip()
            parsed = urlparse(url)
            content = page["content"]
            documents.append(
                ConnectorDocument(
                    source_id=url,
                    file_id=source_file_id(f"web-{parsed.netloc}{parsed.path}", url),
                    text=content,
                    metadata={
                        "connector_type": self.connector_type,
                        "url": url,
                        "title": page.get("title"),
                        "source": "web",
                    },
                )
            )
        return documents
