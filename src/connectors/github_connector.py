"""Connector for files that were exported from a GitHub repository."""

from __future__ import annotations

import re
from typing import Any

from .base import BaseConnector, ConnectorDocument, require_content, source_file_id

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class GitHubConnector(BaseConnector):
    connector_type = "github"
    description = "Convert exported files of a GitHub repository into documents."

    def validate_config(self, config: dict[str, Any]) -> None:
        repo = config.get("repo")
        files = config.get("files")
        if not isinstance(repo, str) or not _REPO_RE.match(repo.strip()):
            raise ValueError("github connector requires 'repo' in the form 'owner/repo'")
        if not isinstance(files, list) or not files:
            raise ValueError("github connector requires a non-empty 'files' list")
        for file_entry in files:
            if not isinstance(file_entry, dict):
                raise ValueError("github connector requires an object for every entry of 'files'")
            if not isinstance(file_entry.get("path"), str) or not file_entry["path"].strip():
                raise ValueError(
                    "github connector requires a non-empty 'path' for every entry of 'files'"
                )
            require_content(file_entry, "github", file_entry["path"])

    def collect_documents(self, config: dict[str, Any]) -> list[ConnectorDocument]:
        self.validate_config(config)
        repo = config["repo"].strip()
        documents: list[ConnectorDocument] = []
        for file_entry in config["files"]:
            path = file_entry["path"].strip()
            ref = str(file_entry.get("ref") or config.get("ref") or "HEAD")
            content = file_entry["content"]
            documents.append(
                ConnectorDocument(
                    source_id=f"github://{repo}/{path}@{ref}",
                    file_id=source_file_id(f"github-{repo}-{path}", repo, path, ref),
                    text=content,
                    metadata={
                        "connector_type": self.connector_type,
                        "repo": repo,
                        "path": path,
                        "ref": ref,
                        "source": "github",
                    },
                )
            )
        return documents
