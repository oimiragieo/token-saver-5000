"""Convert the nodes of a document to and from data that can be saved as JSON."""

import base64
import io
from typing import Any, Dict

import numpy as np


def serialize_chunks(chunks: Dict[str, Any]) -> Dict[str, Any]:
    """Return the nodes as JSON-compatible data. NumPy vectors keep their data type and shape."""
    safe_chunks = {}

    for node_id, node in chunks.items():
        safe_node = {
            "node_id": node.node_id,
            "text": node.text,
            "importance": float(node.importance),
            "metadata": node.metadata,
        }
        if hasattr(node, "embedding") and node.embedding is not None:
            if isinstance(node.embedding, np.ndarray):
                vector = io.BytesIO()
                np.save(vector, node.embedding, allow_pickle=False)
                safe_node["embedding_npy"] = base64.b64encode(vector.getbuffer()).decode("ascii")
            else:
                safe_node["embedding"] = list(node.embedding)

        safe_chunks[node_id] = safe_node

    return safe_chunks


def deserialize_chunks(safe_chunks: Dict[str, Any]) -> Dict[str, Any]:
    """Return the nodes from JSON-compatible data.

    A vector is a NumPy array in ``embedding_npy`` or a list of numbers in ``embedding``.
    """
    from .semantic_compressor_types import SemanticNode

    chunks = {}

    for node_id, node_data in safe_chunks.items():
        embedding = None
        if "embedding_npy" in node_data:
            vector = io.BytesIO(base64.b64decode(node_data["embedding_npy"], validate=True))
            embedding = np.lib.format.read_array(vector, allow_pickle=False)
        elif node_data.get("embedding") is not None:
            embedding = np.array(node_data["embedding"])

        chunks[node_id] = SemanticNode(
            node_id=node_data["node_id"],
            text=node_data["text"],
            embedding=embedding,
            importance=node_data["importance"],
            metadata=node_data.get("metadata", {}),
        )

    return chunks
