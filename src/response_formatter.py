"""Limits the size of tool results and adds token estimates to them.

``TOOL_RESULT_SOFT_LIMIT_CHARS`` and ``TOOL_RESULT_HARD_LIMIT_CHARS`` in ``constants.py`` are the
limits. Clients such as Claude Code accept results only up to a maximum size.
"""

from __future__ import annotations

import hashlib
import json

from src.constants import (
    TOOL_RESULT_HARD_LIMIT_CHARS,
    TOOL_RESULT_PREVIEW_CHARS,
    TOOL_RESULT_SOFT_LIMIT_CHARS,
)
from src.token_estimation import TokenEstimator

# Keys that are removed when a response exceeds the soft limit.
METADATA_KEYS_TO_STRIP = ["processing_time_ms", "cache_stats", "debug_info", "timing", "_internal"]

# Keys with the same value in repeated calls. They come first, so that a prompt cache can reuse them.
STABLE_KEYS = {"status", "file_id", "tool_name", "schema_version", "_header", "error"}

# Keys with a different value in every call. They come last, because a prompt cache only reuses the
# text before the first difference.
VOLATILE_KEYS = {
    "processing_time_ms",
    "timestamp",
    "cache_stats",
    "debug_info",
    "_internal",
    "timing",
    "_token_estimates",
    "_truncated",
    "_continuation_token",
}


def cache_stable_format(data: dict, provider: str) -> dict:
    """Order the keys of a response so that a prompt cache can reuse its start.

    The keys in ``STABLE_KEYS`` come first and the keys in ``VOLATILE_KEYS`` last. For "openai", the
    result also ends with ``_stable_summary``, which repeats ``status`` and ``file_id``. Both values
    then remain visible when a client cuts text from the middle of the response.

    Args:
        data: The response.
        provider: "anthropic", "google" or "openai".

    Returns:
        A new dictionary, or *data* itself for any other provider.
    """
    if provider not in ("anthropic", "google", "openai"):
        return data

    stable: dict = {}
    content: dict = {}
    volatile: dict = {}

    for key, value in data.items():
        if key in STABLE_KEYS:
            stable[key] = value
        elif key in VOLATILE_KEYS:
            volatile[key] = value
        else:
            content[key] = value

    ordered: dict = {}
    ordered.update(stable)
    ordered.update(content)
    ordered.update(volatile)

    if provider == "openai":
        summary: dict = {}
        if "status" in stable:
            summary["status"] = stable["status"]
        if "file_id" in stable:
            summary["file_id"] = stable["file_id"]
        if summary:
            ordered["_stable_summary"] = summary

    return ordered


_estimator_instance: TokenEstimator | None = None


def _get_estimator() -> TokenEstimator:
    global _estimator_instance
    if "_estimator" in globals():
        return globals()["_estimator"]
    if _estimator_instance is None:
        _estimator_instance = TokenEstimator()
    return _estimator_instance


def __getattr__(name: str) -> object:
    if name == "_estimator":
        return _get_estimator()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _serialized_size(data: dict) -> int:
    """Return the number of characters of *data* as JSON without spaces."""
    return len(json.dumps(data, separators=(",", ":")))


def _make_continuation_token(data: dict) -> str:
    """Return an identifier of 16 hexadecimal digits that depends only on the content of *data*."""
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ResponseFormatter:
    """Limit the size of tool responses and add metadata to them.

    The size is the number of characters of the response as JSON. Above ``soft_limit``, the keys in
    ``METADATA_KEYS_TO_STRIP`` are removed. If the rest is still above ``hard_limit``, the response
    is replaced with a text in ``_preview``, which depends on ``truncation_strategy``:

    - "paginate" (default): the first ``preview_chars`` characters. ``_continuation_token``
      identifies the complete response.
    - "head": the first ``hard_limit`` characters.
    - "proportional": the first 20% and the last 80% of the characters after a line that starts
      with ``[Truncated by Token Saver``. The two parts contain all characters, so this strategy
      does not make the response smaller.

    Args:
        soft_limit: Size above which metadata is removed.
        hard_limit: Size above which the response is replaced.
        preview_chars: Number of characters in the preview of the strategy "paginate".
        truncation_strategy: "paginate", "proportional" or "head". Any other value has the effect
            of "paginate".
    """

    def __init__(
        self,
        soft_limit: int = TOOL_RESULT_SOFT_LIMIT_CHARS,
        hard_limit: int = TOOL_RESULT_HARD_LIMIT_CHARS,
        preview_chars: int = TOOL_RESULT_PREVIEW_CHARS,
        truncation_strategy: str = "paginate",
    ) -> None:
        self.soft_limit = soft_limit
        self.hard_limit = hard_limit
        self.preview_chars = preview_chars
        self.truncation_strategy = truncation_strategy

    def format_response(
        self,
        data: dict,
        tool_name: str | None = None,
        provider: str | None = None,
    ) -> dict:
        """Return a copy of a tool result with metadata, shortened if it exceeds the limits.

        The keys ``_token_estimates``, ``_truncated`` and ``_continuation_token`` are always added.

        Args:
            data: The tool result. It is not changed.
            tool_name: Name of the tool. With a name, the first key of the result is ``_header``.
            provider: Provider for which ``cache_stable_format`` orders the keys, or None to keep
                the order of *data*.
        """
        # A preview contains the start of the response, so the keys are ordered first.
        if provider is not None:
            data = cache_stable_format(data, provider)

        working = dict(data)

        serialized = json.dumps(working, separators=(",", ":"))
        size = len(serialized)

        if size > self.soft_limit:
            for key in METADATA_KEYS_TO_STRIP:
                working.pop(key, None)
            serialized = json.dumps(working, separators=(",", ":"))
            size = len(serialized)

        if size > self.hard_limit:
            result: dict = self._apply_truncation(data, serialized)
            result["_token_estimates"] = _get_estimator().estimate_all(serialized)
            return self._prepend_header(result, tool_name, serialized)

        result = working
        result["_truncated"] = False
        result["_continuation_token"] = None
        result["_token_estimates"] = _get_estimator().estimate_all(serialized)
        return self._prepend_header(result, tool_name, serialized)

    def _apply_truncation(self, original_data: dict, serialized: str) -> dict:
        """Return the replacement of a response that exceeds the hard limit.

        Args:
            original_data: The complete response, including the metadata that was removed.
            serialized: The response without this metadata, as JSON.
        """
        if self.truncation_strategy == "proportional":
            return self._truncate_proportional(serialized)
        if self.truncation_strategy == "head":
            return self._truncate_head(serialized)
        return self._truncate_paginate(original_data, serialized)

    def _truncate_paginate(self, original_data: dict, serialized: str) -> dict:
        """Return the start of the response and a token that identifies the complete response."""
        token = _make_continuation_token(original_data)
        preview_str = serialized[: self.preview_chars]
        return {
            "_preview": preview_str,
            "_truncated": True,
            "_continuation_token": token,
        }

    def _truncate_proportional(self, serialized: str) -> dict:
        """Return the first 20% and the last 80% of the characters, separated by an ellipsis."""
        original_len = len(serialized)
        head_end = max(1, original_len // 5)
        tail_start = original_len - max(1, int(original_len * 0.80))
        head = serialized[:head_end]
        tail = serialized[tail_start:]
        original_tokens = _get_estimator().estimate_fast(serialized)
        truncated_chars = head_end + len(tail)
        prefix = f"[Truncated by Token Saver: {original_tokens} tokens -> {truncated_chars} chars]"
        content = f"{prefix}\n{head}\n...\n{tail}"
        return {
            "_preview": content,
            "_truncated": True,
            "_continuation_token": None,
        }

    def _truncate_head(self, serialized: str) -> dict:
        """Return the first ``hard_limit`` characters of the response."""
        head = serialized[: self.hard_limit]
        return {
            "_preview": head,
            "_truncated": True,
            "_continuation_token": None,
        }

    def _prepend_header(self, result: dict, tool_name: str | None, serialized: str) -> dict:
        """Add ``_header`` with the tool name, the number of keys and the token estimate.

        The result is returned unchanged when ``tool_name`` is None.
        """
        if tool_name is None:
            return result

        token_count = _get_estimator().estimate_fast(serialized)
        key_stats = f"{len(result)} keys, ~{token_count} tokens"
        raw_header = f"Token Saver | {tool_name} | {key_stats}"
        header = raw_header[:199]

        ordered: dict = {"_header": header}
        ordered.update(result)
        return ordered
