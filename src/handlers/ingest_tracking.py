"""Record the savings, metrics, access time and facts of an ingestion.

If recording fails, the ingestion still succeeds and the log contains a warning.
"""

import asyncio
import inspect
from typing import Any
from collections.abc import Mapping

from ..account_registry import account_scope
from ..node_identity import extract_file_id_from_node
from .compression_handlers_common import (
    _call_explicit_optional_method,
    _compressor_temporal_graph,
    compute_cost_savings,
    get_metrics,
    logger,
)


def record_ingest_savings(skeleton: Any, args: Mapping[str, Any]) -> dict[str, Any] | None:
    """Record the savings and metrics of an ingestion and return its cost savings."""
    file_id = args["file_id"]
    cost_savings = None
    try:
        cost_savings = compute_cost_savings(
            original_tokens=skeleton.total_tokens,
            compressed_tokens=skeleton.skeleton_tokens,
        ).to_dict()
    except Exception as exc:
        logger.warning(f"Cost savings calculation failed for '{file_id}': {exc}")

    try:
        from .token_optimization_handlers import _get_tracker

        model = args.get("model") or None
        _get_tracker(args.get("session_id") or "default", model).record(
            tool_name="ingest_context",
            original_tokens=skeleton.total_tokens,
            compressed_tokens=skeleton.skeleton_tokens,
            model=model,
            file_id=file_id,
        )
    except Exception as exc:
        logger.warning(f"SavingsTracker.record failed for '{file_id}': {exc}")

    try:
        metrics = get_metrics()
        fidelity_label = args.get("fidelity_level", "BALANCED")
        metrics.record_compression_ratio(skeleton.compression_ratio, fidelity_label)
        metrics.increment_documents_processed("ingest", fidelity_label, "success")
    except Exception as exc:
        logger.warning(f"Metrics recording failed for '{file_id}': {exc}")
    return cost_savings


async def record_ingest_history(
    context: Mapping[str, Any],
    scoped_file_id: str,
    text: str,
    skeleton: Any,
    args: Mapping[str, Any],
) -> float | None:
    """Record the access, the compression and the facts of a document.

    Returns:
        The fidelity score, or ``None`` if the compressor does not record compressions or the
        recording failed
    """
    compressor = context["compressor"]
    content_type = args.get("content_type", "general")
    fidelity_score = None
    try:
        await _call_explicit_optional_method(
            compressor, "_access_tracker", "record_access", scoped_file_id
        )
        if inspect.getattr_static(compressor, "_compression_replay", None) is not None:
            fidelity = await _fidelity_score(compressor, args["file_id"], text, skeleton)
            with account_scope(context):
                await _call_explicit_optional_method(
                    compressor,
                    "_compression_replay",
                    "record",
                    doc_id=scoped_file_id,
                    content_type=content_type,
                    input_tokens=skeleton.total_tokens,
                    output_tokens=skeleton.skeleton_tokens,
                    ratio=skeleton.compression_ratio,
                    fidelity_score=fidelity,
                )
            fidelity_score = round(fidelity, 4)
        _record_facts(compressor, scoped_file_id, skeleton, content_type)
    except Exception as exc:
        logger.warning(f"Access and replay tracking failed for '{args['file_id']}': {exc}")
    return fidelity_score


async def _fidelity_score(compressor: Any, file_id: str, text: str, skeleton: Any) -> float:
    from ..fidelity_scoring import compute_fidelity_score

    try:
        if text and skeleton.skeleton_text:
            return await asyncio.to_thread(
                compute_fidelity_score, text, skeleton.skeleton_text, compressor.model.encode
            )
    except Exception as exc:
        logger.warning(f"Fidelity scoring failed for '{file_id}': {exc}")
    return 0.0


def _record_facts(compressor: Any, scoped_file_id: str, skeleton: Any, content_type: str) -> None:
    """Store the nodes of the document as facts in the temporal graph."""
    temporal_graph = _compressor_temporal_graph(compressor)
    if temporal_graph is None:
        return

    graph = compressor.graphs.get(scoped_file_id)
    facts = []
    for node_id in graph.nodes() if graph is not None else ():
        node = compressor.chunks.get(node_id)
        if node is None or extract_file_id_from_node(node_id) != scoped_file_id:
            continue
        facts.append(
            {
                "fact_id": node_id,
                "content": node.text,
                "metadata": {
                    "tokens": node.metadata.get("tokens", 0),
                    "importance": round(node.importance, 4),
                    "entities": node.metadata.get("entities", [])[:5],
                },
            }
        )
    temporal_graph.record_document_state(
        scoped_file_id,
        facts,
        metadata={
            "content_type": content_type,
            "compression_ratio": round(skeleton.compression_ratio, 4),
        },
    )
    temporal_graph.record_event(
        "document_ingested",
        doc_id=scoped_file_id,
        summary=f"Ingested {len(facts)} facts",
        metadata={"content_type": content_type},
    )
