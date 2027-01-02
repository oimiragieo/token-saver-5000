"""Handlers for the tools that export and explain the graph of a document."""

import asyncio
import logging
import json
from typing import Any

from ..types import HandlerContext
from ..graph_visualizer import GraphVisualizer, VisualizationConfig
from ..error_helpers import SmartError
from ..export_paths import reserved_export_path
from ..identity_scope import compose_scoped_file_id
from .compression_handlers_common import validate_file_id

logger = logging.getLogger(__name__)


def _scoped_file_id(args: dict[str, Any]) -> str:
    return compose_scoped_file_id(
        args.get("file_id", ""),
        workspace_id=args.get("workspace_id"),
        user_id=args.get("user_id"),
        agent_id=args.get("agent_id"),
        session_id=args.get("session_id"),
    )


async def handle_export_graph_json(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return the graph of a document as JSON."""
    file_id = args.get("file_id")
    scoped_file_id = _scoped_file_id(args)
    max_nodes = args.get("max_nodes", 50)
    min_importance = args.get("min_importance", 0.0)

    if not file_id or not isinstance(file_id, str) or not file_id.strip():
        raise SmartError.missing_required_field("file_id", "export_graph_json")

    validate_file_id(scoped_file_id, context, args=args)

    visualizer = GraphVisualizer(context["compressor"])

    config = VisualizationConfig(
        max_nodes=max_nodes,
        min_importance=min_importance,
        show_edge_weights=True,
    )

    try:
        json_output = visualizer.export_json(scoped_file_id, config)
        parsed = json.loads(json_output)
        parsed["file_id"] = file_id
        return json.dumps(parsed)
    except ValueError:
        raise
    except Exception as e:
        logger.error(f"export_graph_json error: {e}")
        raise


async def handle_visualize_graph_html(context: HandlerContext, args: dict[str, Any]) -> str:
    """Write an interactive HTML page with the graph of a document."""
    file_id = args.get("file_id")
    scoped_file_id = _scoped_file_id(args)
    output_path = args.get("output_path")
    max_nodes = args.get("max_nodes", 50)

    if not file_id or not isinstance(file_id, str) or not file_id.strip():
        raise SmartError.missing_required_field("file_id", "visualize_graph_html")

    if not output_path or not isinstance(output_path, str) or not output_path.strip():
        raise SmartError.missing_required_field("output_path", "visualize_graph_html")

    validate_file_id(scoped_file_id, context, args=args)

    visualizer = GraphVisualizer(context["compressor"])

    config = VisualizationConfig(
        max_nodes=max_nodes,
        min_importance=0.0,
        show_edge_weights=True,
    )

    try:
        with reserved_export_path(output_path, ".html") as safe_path:
            return visualizer.visualize_html(scoped_file_id, safe_path, config)
    except ValueError:
        raise
    except ImportError as error:
        raise ValueError(
            "The HTML page needs pyvis, which is not installed. "
            "Install it with: pip install pyvis"
        ) from error
    except Exception as e:
        logger.error(f"visualize_graph_html error: {e}")
        raise


async def handle_export_graph_graphml(context: HandlerContext, args: dict[str, Any]) -> str:
    """Write the graph of a document as GraphML."""
    file_id = args.get("file_id")
    scoped_file_id = _scoped_file_id(args)
    output_path = args.get("output_path")

    if not file_id or not isinstance(file_id, str) or not file_id.strip():
        raise SmartError.missing_required_field("file_id", "export_graph_graphml")

    if not output_path or not isinstance(output_path, str) or not output_path.strip():
        raise SmartError.missing_required_field("output_path", "export_graph_graphml")

    validate_file_id(scoped_file_id, context, args=args)

    visualizer = GraphVisualizer(context["compressor"])

    try:
        with reserved_export_path(output_path, ".graphml") as safe_path:
            return visualizer.export_graphml(scoped_file_id, safe_path)
    except ValueError:
        raise
    except Exception as e:
        logger.error(f"export_graph_graphml error: {e}")
        raise


async def handle_explain_compression_decision(context: HandlerContext, args: dict[str, Any]) -> str:
    """Explain why a node was kept in the skeleton or left out."""
    file_id = args.get("file_id")
    scoped_file_id = _scoped_file_id(args)
    node_id = args.get("node_id")

    if not file_id or not isinstance(file_id, str) or not file_id.strip():
        raise SmartError.missing_required_field("file_id", "explain_compression_decision")

    if not node_id or not isinstance(node_id, str) or not node_id.strip():
        raise SmartError.missing_required_field("node_id", "explain_compression_decision")

    validate_file_id(scoped_file_id, context, args=args)

    visualizer = GraphVisualizer(context["compressor"])

    try:
        return await asyncio.to_thread(
            visualizer.explain_compression_decision, scoped_file_id, node_id
        )
    except ValueError as e:
        if "not found in chunks" in str(e):
            raise ValueError(
                f"Node '{node_id}' not found in document '{file_id}'. "
                f"Use export_graph_json to see the node IDs."
            ) from e
        raise
    except Exception as e:
        logger.error(f"explain_compression_decision error: {e}")
        raise
