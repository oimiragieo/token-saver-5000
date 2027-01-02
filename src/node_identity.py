"""Relations between node IDs and the documents that contain the nodes.

Node IDs have two forms:

- Text: ``{file_id}_n{index}``, for example ``paper_n12``
- Code: ``{file_id}::{symbol}``, for example ``main.py::parse_args``
"""

import re
from typing import Any
from collections.abc import Iterable, MutableMapping

_TEXT_NODE_SUFFIX_RE = re.compile(r"^(?P<file_id>.+)_n\d+$")


def extract_file_id_from_node(node_id: str) -> str:
    """Return the file ID that a node ID contains, or the node ID if it has neither form."""
    if "::" in node_id:
        return node_id.split("::", 1)[0]
    match = _TEXT_NODE_SUFFIX_RE.match(node_id)
    if match:
        return match.group("file_id")
    return node_id


def collect_file_ids(node_ids: Iterable[str]) -> set[str]:
    """Return the file IDs of several nodes without duplicates."""
    return {extract_file_id_from_node(node_id) for node_id in node_ids}


def drop_document_chunks(chunks: MutableMapping[str, Any], file_id: str) -> int:
    """Remove all nodes of a document and return their number.

    The complete file ID is compared, so removing "foo" keeps the nodes of "foobar" and "foo_bar".
    """
    # Worker threads can add code nodes at the same time, so a copy of the keys is used.
    owned = [node_id for node_id in list(chunks) if extract_file_id_from_node(node_id) == file_id]
    for node_id in owned:
        del chunks[node_id]
    return len(owned)
