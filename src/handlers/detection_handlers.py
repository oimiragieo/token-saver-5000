"""Handlers for the check_blind_spots and detect_hallucination tools.

Both tools compare the embedding of an AI response with the nodes of a document.
"""

import logging
import re
from typing import Any

from ..identity_scope import (
    compose_scoped_file_id,
    display_file_id,
    parse_scoped_file_id,
    scope_matches,
)
from ..types import HandlerContext
from ..rate_limiter import RATE_LIMITERS
from ..error_types import RateLimitExceededError
from .compression_handlers_common import analysis_tool

logger = logging.getLogger("semantic-modulator")


def _scoped_file_id(args: dict[str, Any]) -> str:
    return compose_scoped_file_id(
        args["file_id"],
        workspace_id=args.get("workspace_id"),
        user_id=args.get("user_id"),
        agent_id=args.get("agent_id"),
        session_id=args.get("session_id"),
    )


def _validate_file_id(file_id: str, compressor: Any, args: dict[str, Any] | None = None) -> None:
    """Check that file_id is well formed and names a document in the scope of the caller.

    Raises:
        ValueError: If file_id is empty, contains a path traversal sequence or a null byte, or
            if the document does not exist in the scope
    """
    if not file_id or not file_id.strip():
        raise ValueError(
            "file_id cannot be empty.\n"
            "Add a document with ingest_context() first and use the returned file_id."
        )

    visible_id = display_file_id(file_id)

    path_traversal_pattern = re.compile(r"(\.\.[/\\]|[/\\]\.\.|\.\.)")
    if path_traversal_pattern.search(file_id) or path_traversal_pattern.search(visible_id):
        raise ValueError(
            f"Invalid file_id: '{visible_id}' contains path traversal sequences.\n"
            "Use the file_id returned by ingest_context() without changes."
        )

    if "\x00" in file_id or "\x00" in visible_id:
        raise ValueError(
            "Invalid file_id: contains null bytes.\n"
            "Use the file_id returned by ingest_context() without changes."
        )

    if args is not None:
        scope_kw = {
            "workspace_id": args.get("workspace_id"),
            "user_id": args.get("user_id"),
            "agent_id": args.get("agent_id"),
            "session_id": args.get("session_id"),
        }
    else:
        parsed = parse_scoped_file_id(file_id)
        scope_kw = {
            "workspace_id": parsed["workspace_id"],
            "user_id": parsed["user_id"],
            "agent_id": parsed["agent_id"],
            "session_id": parsed["session_id"],
        }

    if file_id not in compressor.graphs or not scope_matches(file_id, **scope_kw):
        available_docs = [
            display_file_id(d) for d in compressor.graphs.keys() if scope_matches(d, **scope_kw)
        ][:5]
        available_str = ", ".join(f"'{d}'" for d in available_docs) if available_docs else "(none)"
        raise ValueError(
            f"Document '{visible_id}' not found.\n"
            f"Available documents: {available_str}\n"
            "Add the document with ingest_context() first."
        )


async def handle_check_blind_spots(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return a report of the relevant nodes that a response did not use.

    The report contains the command that retrieves the critical nodes.

    Raises:
        ValueError: If file_id is invalid or the document does not exist
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for detection operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    ai_response = args["ai_response"]
    scoped_file_id = _scoped_file_id(args)
    retrieved_nodes = args["retrieved_nodes"]
    blind_spot_detector = analysis_tool(context, "blind_spot_detector")
    compressor = context["compressor"]

    _validate_file_id(scoped_file_id, compressor, args=args)

    logger.info(f"Checking blind spots for response about {scoped_file_id}")

    report = blind_spot_detector.analyze_response(ai_response, scoped_file_id, retrieved_nodes)

    result = blind_spot_detector.format_report(report)

    if report.auto_inject:
        result += "\n\nAUTO-CORRECTION SUGGESTED:\n"
        result += f"Retrieve these nodes: {report.auto_inject}\n"
        result += f"Command: modulate_region({report.auto_inject}, 'RAW')"

    return result


async def handle_detect_hallucination(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return a warning if a response has a low similarity to every node of the document.

    Raises:
        ValueError: If file_id is invalid or the document does not exist
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for detection operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    ai_response = args["ai_response"]
    scoped_file_id = _scoped_file_id(args)
    halo_detector = analysis_tool(context, "halo_detector")
    compressor = context["compressor"]

    _validate_file_id(scoped_file_id, compressor, args=args)

    logger.info(f"Checking for hallucination in response about {scoped_file_id}")

    is_hallucinating, warnings = halo_detector.detect_hallucination(ai_response, scoped_file_id)

    if is_hallucinating:
        result = "[ALERT] HALLUCINATION ALERT\n\n"
        result += "The response may contain fabricated information:\n"
        for warning in warnings:
            result += f"  -{warning}\n"
        result += "\nRecommendation: Check the source document and write the response again."
    else:
        result = "[OK] The response is similar to at least one node of the document.\n"
        result += "No hallucination detected."

    return result
