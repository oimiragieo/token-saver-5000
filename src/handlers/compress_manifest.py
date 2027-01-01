"""Shortens the tool descriptions in an MCP ``tools/list`` response.

Names and input schemas stay unchanged. The module has no dependencies on models or tokenizers, so
it also works in an installation without them.
"""

from __future__ import annotations

import copy
import re
from typing import Any

_WORD_RE = re.compile(r"\S+")


def _estimate_tokens(text: str) -> int:
    """Estimate the number of tokens as one per four characters."""
    return max(0, len(text) // 4)


# Maximum number of words in a description. An agent reads the description only to choose a tool.
_MAX_WORDS = 40


def _compress_description(description: str) -> str:
    """Shorten a description to its first sentence.

    A description of up to _MAX_WORDS words stays unchanged. If the first sentence is longer, it is
    cut after _MAX_WORDS words.
    """
    if not description or not description.strip():
        return description

    words = _WORD_RE.findall(description)
    if len(words) <= _MAX_WORDS:
        return description

    first_sentence_match = re.search(r"[.!?](?:\s|$)", description)
    if first_sentence_match:
        candidate = description[: first_sentence_match.end()].strip()
        candidate_words = _WORD_RE.findall(candidate)
        if len(candidate_words) <= _MAX_WORDS:
            return candidate

    return " ".join(words[:_MAX_WORDS]) + "…"


def handle_compress_manifest(params: dict[str, Any]) -> dict[str, Any]:
    """Shorten the tool descriptions in a manifest.

    Args:
        params: ``{"manifest": {"tools": [{"name", "description", "inputSchema"}, ...]}}``

    Returns:
        The manifest with the new descriptions under ``manifest``, and ``input_tokens``,
        ``output_tokens`` and ``savings_pct`` of the descriptions under ``stats``
    """
    manifest = params.get("manifest", {})
    tools: list[dict[str, Any]] = manifest.get("tools", [])

    if not tools:
        return {
            "manifest": {"tools": []},
            "stats": {"input_tokens": 0, "output_tokens": 0, "savings_pct": 0.0},
        }

    total_input_tokens = 0
    total_output_tokens = 0
    compressed_tools: list[dict[str, Any]] = []

    for tool in tools:
        # The caller's manifest must not change.
        out_tool = copy.deepcopy(tool)

        description = tool.get("description", "") or ""
        compressed = _compress_description(description)

        in_toks = _estimate_tokens(description)
        out_toks = _estimate_tokens(compressed)
        total_input_tokens += in_toks
        total_output_tokens += out_toks

        out_tool["description"] = compressed
        compressed_tools.append(out_tool)

    if total_input_tokens > 0:
        savings_pct = round(
            max(0.0, (total_input_tokens - total_output_tokens) / total_input_tokens * 100.0),
            2,
        )
    else:
        savings_pct = 0.0

    return {
        "manifest": {"tools": compressed_tools},
        "stats": {
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "savings_pct": savings_pct,
        },
    }
