"""Serialization of the message records used by AFM history."""

from typing import Any, Dict

import numpy as np


def serialize_message(msg: Any) -> Dict[str, Any]:
    """Serialize a Message object to JSON-safe format (v0.8.0 - CWE-502 fix)."""
    # Handle ImportanceLevel enum - store as string value
    importance_val = msg.importance
    if hasattr(importance_val, "value"):
        importance_val = importance_val.value  # Enum.value -> "critical", "relevant", etc.

    # Handle FidelityLevel enum - store as string value
    fidelity_val = getattr(msg, "intended_fidelity", None)
    if fidelity_val is not None and hasattr(fidelity_val, "value"):
        fidelity_val = fidelity_val.value

    safe_msg = {
        "role": msg.role,
        "content": msg.content,
        "importance": importance_val,
        "turn_index": msg.turn_index,
        "timestamp": getattr(msg, "timestamp", 0.0),
        "message_id": getattr(msg, "message_id", None),
        "relevance_score": getattr(msg, "relevance_score", 0.0),
        "intended_fidelity": fidelity_val,
        "compressed_summary": getattr(msg, "compressed_summary", None),
        "placeholder_stub": getattr(msg, "placeholder_stub", None),
        "tool_key": getattr(msg, "tool_key", None),
        "workspace_id": getattr(msg, "workspace_id", "default"),
        "session_id": getattr(msg, "session_id", "default"),
    }
    # Handle embedding
    if hasattr(msg, "embedding") and msg.embedding is not None:
        if isinstance(msg.embedding, np.ndarray):
            safe_msg["embedding"] = msg.embedding.tolist()
        else:
            safe_msg["embedding"] = list(msg.embedding)
    return safe_msg


def deserialize_message(msg_data: Dict[str, Any]) -> Any:
    """Deserialize JSON message back to Message object (v0.8.0 - CWE-502 fix)."""
    from .afm import Message, ImportanceLevel, FidelityLevel

    embedding = None
    if "embedding" in msg_data and msg_data["embedding"] is not None:
        embedding = np.array(msg_data["embedding"])

    # Reconstruct ImportanceLevel enum from string value
    importance_val = msg_data.get("importance", "trivial")
    if isinstance(importance_val, str):
        # Map string values to ImportanceLevel enum
        importance_map = {
            "critical": ImportanceLevel.CRITICAL,
            "relevant": ImportanceLevel.RELEVANT,
            "trivial": ImportanceLevel.TRIVIAL,
        }
        importance_val = importance_map.get(importance_val, ImportanceLevel.TRIVIAL)

    # Reconstruct FidelityLevel enum from string value
    fidelity_val = msg_data.get("intended_fidelity", "placeholder")
    if isinstance(fidelity_val, str):
        fidelity_map = {
            "full": FidelityLevel.FULL,
            "compressed": FidelityLevel.COMPRESSED,
            "placeholder": FidelityLevel.PLACEHOLDER,
        }
        fidelity_val = fidelity_map.get(fidelity_val, FidelityLevel.PLACEHOLDER)

    return Message(
        role=msg_data["role"],
        content=msg_data["content"],
        importance=importance_val,
        turn_index=msg_data["turn_index"],
        timestamp=msg_data.get("timestamp", 0.0),
        message_id=msg_data.get("message_id"),
        embedding=embedding,
        relevance_score=msg_data.get("relevance_score", 0.0),
        intended_fidelity=fidelity_val,
        compressed_summary=msg_data.get("compressed_summary"),
        placeholder_stub=msg_data.get("placeholder_stub"),
        tool_key=msg_data.get("tool_key"),
        workspace_id=msg_data.get("workspace_id", "default"),
        session_id=msg_data.get("session_id", "default"),
    )
