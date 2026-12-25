"""
Node identity helpers shared across server and handlers.

Node IDs in this project currently use two patterns:
- Text nodes: "{file_id}_n{index}" (example: "paper_n12")
- Code nodes: "{file_id}::{symbol}" (example: "main.py::parse_args")
"""

import re
from typing import Any, Iterable, MutableMapping, Set

_TEXT_NODE_SUFFIX_RE = re.compile(r"^(?P<file_id>.+)_n\d+$")


def extract_file_id_from_node(node_id: str) -> str:
    """
    Extract file_id from a node ID, handling both text and code patterns.

    Args:
        node_id: Node identifier in either text or code format.

    Returns:
        The extracted file identifier.
    """
    if "::" in node_id:
        return node_id.split("::", 1)[0]
    match = _TEXT_NODE_SUFFIX_RE.match(node_id)
    if match:
        return match.group("file_id")
    return node_id


def collect_file_ids(node_ids: Iterable[str]) -> Set[str]:
    """
    Collect unique file IDs from an iterable of node IDs.

    Args:
        node_ids: Iterable of node identifiers.

    Returns:
        Set of unique file IDs.
    """
    return {extract_file_id_from_node(node_id) for node_id in node_ids}


def drop_document_chunks(chunks: MutableMapping[str, Any], file_id: str) -> int:
    """Remove every chunk of exactly this document; returns how many were removed.

    Matches the extracted file id, never a string prefix: dropping "foo" must not
    touch "foobar" or "foo_bar".
    """
    # list(): code files are ingested on worker threads, which may be adding chunks now.
    owned = [node_id for node_id in list(chunks) if extract_file_id_from_node(node_id) == file_id]
    for node_id in owned:
        del chunks[node_id]
    return len(owned)
