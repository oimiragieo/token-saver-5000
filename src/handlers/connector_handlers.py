"""Handlers for the tools that manage and synchronize connector feeds."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

from ..connector_registry import ConnectorRegistry
from ..identity_scope import compose_scoped_file_id
from ..observability import get_observability
from ..types import HandlerContext
from .ingest_state import (
    record_source,
    replacement_capacity,
    save_document,
    save_sync_metadata,
)
from .ingest_tracking import record_ingest_history

logger = logging.getLogger("semantic-modulator")


def _registry(context: Mapping[str, Any]) -> ConnectorRegistry:
    return context.get("connector_registry") or ConnectorRegistry.get_registry()


def _required_string(args: dict[str, Any], field: str, tool_name: str) -> str:
    value = args.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{tool_name} requires a non-empty '{field}' field")
    return value.strip()


def _scope_args(args: dict[str, Any]) -> dict[str, str | None]:
    return {
        "workspace_id": args.get("workspace_id"),
        "user_id": args.get("user_id"),
        "agent_id": args.get("agent_id"),
        "session_id": args.get("session_id"),
    }


def get_connector_output_fields() -> list[str]:
    return [
        "status",
        "connector_types[].connector_type",
        "feed.name",
        "feed.connector_type",
        "feeds[].name",
        "feeds[].last_synced_at",
        "results[].file_id",
        "results[].doc_id",
        "results[].compression_ratio",
    ]


async def handle_list_connector_types(context: dict[str, Any], args: dict[str, Any]) -> str:
    observe = get_observability()
    with observe.trace("connector_registry.list_types"):
        types = _registry(context).list_connector_types()
    return json.dumps({"status": "success", "connector_types": types}, indent=2)


async def handle_create_connector_feed(context: dict[str, Any], args: dict[str, Any]) -> str:
    observe = get_observability()
    name = _required_string(args, "name", "create_connector_feed")
    connector_type = _required_string(args, "connector_type", "create_connector_feed")
    config = args.get("config")
    if not isinstance(config, dict):
        raise ValueError("create_connector_feed requires an object 'config'")
    metadata = args.get("metadata") or {}
    if metadata and not isinstance(metadata, dict):
        raise ValueError("create_connector_feed requires an object 'metadata' when it is provided")
    with observe.trace(
        "connector_registry.create_feed", feed_name=name, connector_type=connector_type
    ):
        feed = _registry(context).create_feed(
            name=name,
            connector_type=connector_type,
            config=config,
            metadata=metadata,
        )
    return json.dumps(
        {"status": "success", "feed": feed, "message": f"Created connector feed '{name}'"},
        indent=2,
    )


async def handle_list_connector_feeds(context: dict[str, Any], args: dict[str, Any]) -> str:
    observe = get_observability()
    with observe.trace("connector_registry.list_feeds"):
        feeds = _registry(context).list_feeds()
    return json.dumps(
        {"status": "success", "total_feeds": len(feeds), "feeds": feeds},
        indent=2,
    )


async def handle_get_connector_feed(context: dict[str, Any], args: dict[str, Any]) -> str:
    observe = get_observability()
    name = _required_string(args, "name", "get_connector_feed")
    with observe.trace("connector_registry.get_feed", feed_name=name):
        feed = _registry(context).get_feed(name)
    return json.dumps({"status": "success", "feed": feed}, indent=2)


async def handle_sync_connector_feed(context: HandlerContext, args: dict[str, Any]) -> str:
    observe = get_observability()
    feed_name = _required_string(args, "name", "sync_connector_feed")
    with observe.trace("connector_registry.sync_feed", feed_name=feed_name, **_scope_args(args)):
        feed, documents = _registry(context).collect_documents(feed_name)

        total_size_bytes = sum(len(document.text.encode("utf-8")) for document in documents)
        allowed, reason = await context["resource_manager"].check_connector_batch_async(
            feed_name, len(documents), total_size_bytes
        )
        if not allowed:
            raise ValueError(reason)

        results: list[dict[str, Any]] = []
        ingested_ids: list[str] = []
        failure: Exception | None = None
        for document in documents:
            visible_file_id = f"{feed_name}/{document.file_id}"
            scoped_file_id = compose_scoped_file_id(visible_file_id, **_scope_args(args))
            metadata = dict(document.metadata)
            metadata.update({"connector_feed": feed_name, "source_id": document.source_id})
            try:
                async with replacement_capacity(context, scoped_file_id, document.text):
                    skeleton = await context["compressor"].ingest_file_async(
                        document.text, scoped_file_id, metadata
                    )
            except Exception as exc:
                failure = exc
                logger.warning(f"Document {visible_file_id} was not ingested: {exc}")
                error = str(exc).replace(scoped_file_id, visible_file_id)
                results.append({"file_id": visible_file_id, "success": False, "error": error})
                continue

            graph_missing = scoped_file_id not in context["compressor"].graphs
            doc_persisted = not graph_missing and await save_document(context, scoped_file_id)
            await record_source(
                context,
                scoped_file_id,
                document.text,
                skeleton,
                metadata=metadata,
                source_type=feed["connector_type"],
                source_id=document.source_id,
            )
            await record_ingest_history(
                context, scoped_file_id, document.text, skeleton, {"file_id": visible_file_id}
            )
            context["retrieval_history"][scoped_file_id] = []
            ingested_ids.append(visible_file_id)
            item_result: dict[str, Any] = {
                "file_id": visible_file_id,
                "doc_id": visible_file_id,
                "success": True,
                "persisted": doc_persisted,
                "compression_ratio": skeleton.compression_ratio,
                "source_id": document.source_id,
            }
            if not doc_persisted:
                item_result["persistence_warning"] = (
                    "The document is in memory only, because its semantic graph was missing. "
                    "It will be lost on restart."
                    if graph_missing
                    else "The document is in memory only, because saving it failed. "
                    "It will be lost on restart."
                )
            results.append(item_result)

        if failure is not None and not ingested_ids:
            raise failure
        sync_persisted = await save_sync_metadata(context)
        updated_feed = _registry(context).mark_synced(feed_name, ingested_ids)
    return json.dumps(
        {
            "status": "success" if failure is None else "partial",
            "feed": updated_feed,
            "total_documents": len(documents),
            "ingested_documents": len(ingested_ids),
            "failed_documents": len(documents) - len(ingested_ids),
            "sync_persisted": sync_persisted,
            "results": results,
        },
        indent=2,
    )
