"""Base class and shared functions of the connectors."""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


def sanitize_segment(value: str) -> str:
    """Replace the characters that a file ID may not contain with hyphens."""
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip())
    normalized = re.sub(r"-{2,}", "-", normalized).strip("-")
    return normalized or "item"


def source_file_id(prefix: str, *identity: str) -> str:
    """Return a file ID for a source.

    The ID ends with a hash of ``identity``, so sources that differ only in punctuation or in a
    query string get different IDs.
    """
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
    return f"{sanitize_segment(prefix)[:80]}-v2-{digest}"


def require_content(item: dict[str, Any], connector_type: str, name: str) -> None:
    """Raise ValueError for an item without text, because connectors do not download anything."""
    content = item.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            f"{connector_type} connector item '{name}' requires a non-empty 'content'. "
            "The server does not download the item, so supply its text."
        )


@dataclass(frozen=True)
class ConnectorDocument:
    """Document that a connector creates from one source."""

    source_id: str
    file_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseConnector(ABC):
    """Converts data that the caller has exported from a source into documents."""

    connector_type: str
    description: str

    def definition(self) -> dict[str, str]:
        return {
            "connector_type": self.connector_type,
            "description": self.description,
        }

    @abstractmethod
    def validate_config(self, config: dict[str, Any]) -> None:
        """Raise ValueError if the configuration of a feed is invalid."""

    @abstractmethod
    def collect_documents(self, config: dict[str, Any]) -> list[ConnectorDocument]:
        """Return the documents of a feed."""
