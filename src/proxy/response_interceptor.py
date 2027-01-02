"""Shortens the results of MCP tools."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any
from collections.abc import Iterable

from ..token_estimation import TokenEstimator
from ..token_refiner import TokenRefiner
from ..meta_tokens import MetaTokenCompressor
from ..cli_output_optimizer import CLIOutputOptimizer
from ..identifier_preservation import apply_identifier_guard, extract_critical_identifiers
from .schema_levels import DEFAULT_BYTE_EXACT_READ_TOOLS, normalize_tool_name

# Shorter texts stay unchanged, because compression could make them longer.
_MIN_COMPRESS_CHARS = 100

_JSON_STRING_OR_SPACE = re.compile(r'("(?:[^"\\]|\\.)*")|\s+')
_FENCED_CODE = re.compile(r"(^```.*?^```[^\n]*$)", re.DOTALL | re.MULTILINE)
# Indented lines and lines with such characters are code, data or tables.
_NOT_PROSE = re.compile(r"^\s|[{}<>=;\\|`$#]|\(\)|::|->|:$")

# Shorter tool descriptions stay unchanged.
_MIN_DESC_COMPRESS_CHARS = 200


def _compact_json(text: str) -> str | None:
    """Return *text* without insignificant whitespace, or ``None`` if it is not JSON.

    Numbers and strings keep their exact spelling. JSON Lines are returned unchanged.
    """
    if text.lstrip()[:1] not in ("{", "["):
        return None
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        try:
            for line in text.splitlines():
                if line.strip():
                    json.loads(line)
        except (ValueError, RecursionError):
            return None
        return text
    return _JSON_STRING_OR_SPACE.sub(lambda match: match.group(1) or "", text)


def _refine_prose(refiner: TokenRefiner, text: str, ratio: float) -> tuple[str, int]:
    """Remove filler words from prose lines and keep code, data and the line layout."""
    removed = 0
    parts = _FENCED_CODE.split(text)
    for index in range(0, len(parts), 2):
        lines = parts[index].split("\n")
        for number, line in enumerate(lines):
            if line and not _NOT_PROSE.search(line):
                refined = refiner.refine(line, target_ratio=ratio)
                if refined.removed_count:
                    lines[number] = refined.refined_text
                    removed += refined.removed_count
        parts[index] = "\n".join(lines)
    return "".join(parts), removed


@dataclass
class InterceptionStats:
    """Statistics of one compressed result.

    ``original_tokens`` and ``compressed_tokens`` are None for a result that was not changed.
    """

    original_chars: int
    compressed_chars: int
    tokens_saved_estimate: int
    pipeline_stages: list[str] = field(default_factory=list)
    original_tokens: int | None = None
    compressed_tokens: int | None = None

    @property
    def savings_pct(self) -> float:
        """Percentage of characters saved."""
        if self.original_chars == 0:
            return 0.0
        return round((1 - self.compressed_chars / self.original_chars) * 100, 1)

    @property
    def original_tokens_estimate(self) -> int:
        """Tokens of the original text, or one per four characters if they were not counted."""
        return self.original_chars // 4 if self.original_tokens is None else self.original_tokens

    @property
    def compressed_tokens_estimate(self) -> int:
        """Tokens of the compressed text, or one per four characters if they were not counted."""
        if self.compressed_tokens is None:
            return self.compressed_chars // 4
        return self.compressed_tokens


class ResponseInterceptor:
    """Shortens the results of MCP tools.

    The steps are:
    1. :class:`~src.cli_output_optimizer.CLIOutputOptimizer` filters command-line output (only with
       *enable_cli_filters*).
    2. :class:`~src.token_refiner.TokenRefiner` removes filler words from prose (only with
       *refiner_ratio* below ``1.0``). The removed words cannot be restored.
    3. :class:`~src.meta_tokens.MetaTokenCompressor` replaces repeated phrases with references to a
       dictionary in the text. This step is reversible.

    JSON results only lose insignificant whitespace, so they still parse to the same value.
    A result that would not get shorter and need fewer tokens is returned unchanged.

    Args:
        refiner_ratio: Fraction of words to keep in prose. Values below ``1.0`` can change the
            meaning of a text.
        enable_meta_tokens: Whether to replace repeated phrases.
        enable_cli_filters: Whether to filter command-line output.
        preserve_identifiers: Whether to append file paths, error codes, symbols and similar
            identifiers that the compression removed.
        byte_exact_read_tools: Names of the tools whose results stay unchanged
            (default: DEFAULT_BYTE_EXACT_READ_TOOLS).
    """

    def __init__(
        self,
        refiner_ratio: float = 1.0,
        enable_meta_tokens: bool = True,
        enable_cli_filters: bool = False,
        preserve_identifiers: bool = False,
        byte_exact_read_tools: Iterable[str] | None = None,
    ) -> None:
        self._refiner = TokenRefiner()
        self._meta: MetaTokenCompressor | None = (
            MetaTokenCompressor() if enable_meta_tokens else None
        )
        self._refiner_ratio = refiner_ratio
        self._cli_optimizer: CLIOutputOptimizer | None = (
            CLIOutputOptimizer() if enable_cli_filters else None
        )
        self._preserve_identifiers = preserve_identifiers
        if byte_exact_read_tools is None:
            self._byte_exact_read_tools = DEFAULT_BYTE_EXACT_READ_TOOLS
        else:
            self._byte_exact_read_tools = frozenset(
                str(t).strip().lower() for t in byte_exact_read_tools if str(t).strip()
            )

    def is_byte_exact_read_tool(self, tool_name: str | None) -> bool:
        """Check whether the results of a tool stay unchanged."""
        if not tool_name:
            return False
        lower = tool_name.strip().lower()
        norm = normalize_tool_name(tool_name)
        return lower in self._byte_exact_read_tools or norm in self._byte_exact_read_tools

    def intercept_text(
        self,
        text: str,
        tool_name: str | None = None,
        *,
        is_error: bool = False,
        structured_content: Any = None,
        force_compress: bool = False,
    ) -> tuple[str, InterceptionStats]:
        """Shorten the text of a tool result.

        Errors, results with structured content and texts shorter than ``_MIN_COMPRESS_CHARS`` stay
        unchanged. So do the results of byte-exact read tools unless ``force_compress`` is set.
        """
        if not text:
            return text, InterceptionStats(0, 0, 0, [])

        original_len = len(text)

        if is_error:
            return text, InterceptionStats(
                original_len, original_len, 0, ["passthrough:error_guard"]
            )

        if structured_content is not None:
            return text, InterceptionStats(
                original_len, original_len, 0, ["passthrough:structured_guard"]
            )

        if not force_compress and self.is_byte_exact_read_tool(tool_name):
            return text, InterceptionStats(
                original_len, original_len, 0, ["passthrough:read_guard"]
            )

        if original_len < _MIN_COMPRESS_CHARS:
            return text, InterceptionStats(original_len, original_len, 0, [])

        current = text
        stages: list[str] = []

        if self._cli_optimizer is not None:
            cli_result = self._cli_optimizer.filter(current, command_hint=tool_name)
            if cli_result.strategy_applied != "passthrough":
                current = cli_result.filtered_text
                stages.append(f"cli_filter:{cli_result.strategy_applied}")

        compact = _compact_json(current)
        if compact is not None:
            if len(compact) < len(current):
                current = compact
                stages.append("json_whitespace")
        else:
            if self._refiner_ratio < 1.0:
                refined, removed = _refine_prose(self._refiner, current, self._refiner_ratio)
                if removed:
                    current = refined
                    stages.append("token_refiner")

            if self._meta is not None:
                shortened = self._meta.compress(current).compressed_text
                if len(shortened) < len(current):
                    current = shortened
                    stages.append("meta_tokens")

        # Identifiers come from the original text, so that the agent does not have to run the tool
        # again to find a path or an error code.
        if self._preserve_identifiers:
            critical = extract_critical_identifiers(text)
            current, reinjected = apply_identifier_guard(current, critical)
            if reinjected:
                stages.append(f"identifier_guard:{len(reinjected)}")

        if len(current) >= original_len:
            return text, InterceptionStats(original_len, original_len, 0, [])
        count_tokens = TokenEstimator().count_tokens
        original_tokens, compressed_tokens = count_tokens(text), count_tokens(current)
        if compressed_tokens >= original_tokens:
            return text, InterceptionStats(original_len, original_len, 0, [])

        return current, InterceptionStats(
            original_chars=original_len,
            compressed_chars=len(current),
            tokens_saved_estimate=original_tokens - compressed_tokens,
            pipeline_stages=stages,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
        )

    def intercept_mcp_result(
        self,
        result: dict[str, Any],
        tool_name: str | None = None,
        *,
        force_compress: bool = False,
    ) -> tuple[dict[str, Any], InterceptionStats]:
        """Shorten the text items of an MCP ``CallToolResult`` dictionary.

        Errors, results with ``structuredContent`` and items of other types stay unchanged. So do
        the results of byte-exact read tools unless ``force_compress`` is set.
        """
        items = result.get("content")
        if not isinstance(items, list):
            return dict(result), InterceptionStats(0, 0, 0, [])

        new_items: list[Any] = []
        all_stats: list[InterceptionStats] = []
        stages: list[str] = []
        for item in items:
            if (
                isinstance(item, dict)
                and item.get("type") == "text"
                and isinstance(item.get("text"), str)
            ):
                comp_text, item_stats = self.intercept_text(
                    item["text"],
                    tool_name=tool_name,
                    force_compress=force_compress,
                    is_error=bool(result.get("isError")),
                    structured_content=result.get("structuredContent"),
                )
                all_stats.append(item_stats)
                for st in item_stats.pipeline_stages:
                    if st not in stages:
                        stages.append(st)
                new_item = dict(item)
                new_item["text"] = comp_text
                new_items.append(new_item)
            else:
                if "passthrough:non_text_guard" not in stages:
                    stages.append("passthrough:non_text_guard")
                new_items.append(item)

        new_result = dict(result)
        new_result["content"] = new_items
        return new_result, InterceptionStats(
            original_chars=sum(stats.original_chars for stats in all_stats),
            compressed_chars=sum(stats.compressed_chars for stats in all_stats),
            tokens_saved_estimate=sum(stats.tokens_saved_estimate for stats in all_stats),
            pipeline_stages=stages,
            original_tokens=sum(stats.original_tokens_estimate for stats in all_stats),
            compressed_tokens=sum(stats.compressed_tokens_estimate for stats in all_stats),
        )

    def intercept_tool_descriptions(self, tools: list[dict]) -> list[dict]:
        """Remove filler words from long tool descriptions if ``refiner_ratio`` is below ``1.0``.

        Tool names and input schemas stay unchanged. The given dictionaries are not modified.
        """
        result = []
        for tool in tools:
            new_tool = dict(tool)
            desc = tool.get("description", "")
            if self._refiner_ratio < 1.0 and desc and len(desc) > _MIN_DESC_COMPRESS_CHARS:
                new_tool["description"], _ = _refine_prose(self._refiner, desc, self._refiner_ratio)
            result.append(new_tool)
        return result
