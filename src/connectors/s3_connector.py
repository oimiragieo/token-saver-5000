"""Connector for objects that were exported from an S3 bucket."""

from __future__ import annotations

import re
from typing import Any

from .base import BaseConnector, ConnectorDocument, require_content, source_file_id

_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")


class S3Connector(BaseConnector):
    connector_type = "s3"
    description = "Convert exported objects of an S3 bucket into documents."

    def validate_config(self, config: dict[str, Any]) -> None:
        bucket = config.get("bucket")
        objects = config.get("objects")
        if (
            not isinstance(bucket, str)
            or not _BUCKET_RE.match(bucket.strip())
            or ".." in bucket.strip()
        ):
            raise ValueError("s3 connector requires a valid 'bucket' name")
        if not isinstance(objects, list) or not objects:
            raise ValueError("s3 connector requires a non-empty 'objects' list")
        for obj in objects:
            if not isinstance(obj, dict):
                raise ValueError("s3 connector requires an object for every entry of 'objects'")
            key = obj.get("key")
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    "s3 connector requires a non-empty 'key' for every entry of 'objects'"
                )
            require_content(obj, "s3", obj["key"])

    def collect_documents(self, config: dict[str, Any]) -> list[ConnectorDocument]:
        self.validate_config(config)
        bucket = config["bucket"].strip()
        prefix = str(config.get("prefix") or "")
        documents: list[ConnectorDocument] = []
        for obj in config["objects"]:
            key = obj["key"].strip()
            content = obj["content"]
            documents.append(
                ConnectorDocument(
                    source_id=f"s3://{bucket}/{key}",
                    file_id=source_file_id(f"s3-{bucket}-{key}", bucket, key),
                    text=content,
                    metadata={
                        "connector_type": self.connector_type,
                        "bucket": bucket,
                        "prefix": prefix,
                        "key": key,
                        "source": "s3",
                    },
                )
            )
        return documents
