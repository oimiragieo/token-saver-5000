"""Schema compression levels and the tool rules of the MCP proxy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from collections.abc import Iterable

DEFAULT_CORE_PINNED_TOOLS: frozenset[str] = frozenset(
    {
        "shell",
        "bash",
        "read",
        "read_file",
        "edit",
        "edit_file",
        "apply_patch",
        "write",
        "write_file",
        "view",
        "cat",
        "grep",
        "glob",
    }
)

DEFAULT_BYTE_EXACT_READ_TOOLS: frozenset[str] = frozenset(
    {
        "read",
        "read_file",
        "view",
        "open",
        "cat",
        "show",
        "contents",
    }
)


class SchemaCompressionLevel(str, Enum):
    """Ways to shorten the tool list of an upstream server.

    ``schema_compressor`` describes the levels ``L0_LOSSLESS`` to ``L3_ADAPTIVE_PINNED``, and
    ``cache_router`` describes ``DUAL_PATH_ROUTER``.
    """

    L0_LOSSLESS = "L0_LOSSLESS"
    L1_SUMMARY = "L1_SUMMARY"
    L2_LAZY = "L2_LAZY"
    L3_ADAPTIVE_PINNED = "L3_ADAPTIVE_PINNED"
    DUAL_PATH_ROUTER = "DUAL_PATH_ROUTER"


_LEVEL_ALIASES: dict[str, SchemaCompressionLevel] = {
    "l0": SchemaCompressionLevel.L0_LOSSLESS,
    "l0_lossless": SchemaCompressionLevel.L0_LOSSLESS,
    "lossless": SchemaCompressionLevel.L0_LOSSLESS,
    "l1": SchemaCompressionLevel.L1_SUMMARY,
    "l1_summary": SchemaCompressionLevel.L1_SUMMARY,
    "summary": SchemaCompressionLevel.L1_SUMMARY,
    "l2": SchemaCompressionLevel.L2_LAZY,
    "l2_lazy": SchemaCompressionLevel.L2_LAZY,
    "lazy": SchemaCompressionLevel.L2_LAZY,
    "l3": SchemaCompressionLevel.L3_ADAPTIVE_PINNED,
    "l3_adaptive_pinned": SchemaCompressionLevel.L3_ADAPTIVE_PINNED,
    "adaptive": SchemaCompressionLevel.L3_ADAPTIVE_PINNED,
    "dual": SchemaCompressionLevel.DUAL_PATH_ROUTER,
    "dual_path": SchemaCompressionLevel.DUAL_PATH_ROUTER,
    "dual_path_router": SchemaCompressionLevel.DUAL_PATH_ROUTER,
}


def parse_schema_level(value: str | SchemaCompressionLevel) -> SchemaCompressionLevel:
    """Return the level for its name or for an alias such as "l2" or "lazy"."""
    if isinstance(value, SchemaCompressionLevel):
        return value
    key = str(value).strip().lower().replace("-", "_")
    if key in _LEVEL_ALIASES:
        return _LEVEL_ALIASES[key]
    valid = ", ".join(level.value for level in SchemaCompressionLevel)
    raise ValueError(f"Unknown schema compression level {value!r}. Expected one of: {valid}")


def normalize_tool_name(tool_name: str) -> str:
    """Return a tool name in lower case, without a prefix that ends with ``:``, ``.`` or ``/``."""
    stripped = tool_name.strip().lower()
    for sep in (":", ".", "/"):
        if sep in stripped:
            stripped = stripped.rsplit(sep, 1)[-1]
    return stripped


@dataclass
class RouterPolicy:
    """Rules that decide which tools may be called and which schemas stay complete.

    The blocklist and a non-empty allowlist apply to every tool. The core tools, such as ``bash``
    and ``read_file``, and the tools in ``core_pinned_tools`` always keep their complete schema in
    the tool list, unless the blocklist or the allowlist refuses them.

    Names are compared without case, and both with and without a prefix such as ``local:``.
    """

    blocklist: frozenset[str] | Iterable[str] = field(default_factory=frozenset)
    allowlist: frozenset[str] | Iterable[str] = field(default_factory=frozenset)
    core_pinned_tools: frozenset[str] | Iterable[str] = field(
        default_factory=lambda: DEFAULT_CORE_PINNED_TOOLS
    )
    max_schema_tokens: int = 4000
    byte_exact_read_tools: frozenset[str] | Iterable[str] = field(
        default_factory=lambda: DEFAULT_BYTE_EXACT_READ_TOOLS
    )

    def __post_init__(self) -> None:
        if self.max_schema_tokens <= 0:
            raise ValueError(f"max_schema_tokens must be positive, got {self.max_schema_tokens}")

        pinned = frozenset(str(t).strip() for t in self.core_pinned_tools if str(t).strip())
        # The core tools are always pinned.
        self.core_pinned_tools = pinned | DEFAULT_CORE_PINNED_TOOLS
        self._pinned_keys: frozenset[str] = frozenset(
            k for t in self.core_pinned_tools for k in (t.lower(), normalize_tool_name(t)) if k
        )

        self.blocklist = frozenset(str(t).strip() for t in self.blocklist if str(t).strip())
        self._blocklist_keys: frozenset[str] = frozenset(
            k for t in self.blocklist for k in (t.lower(), normalize_tool_name(t)) if k
        )

        self.allowlist = frozenset(str(t).strip() for t in self.allowlist if str(t).strip())
        self._allowlist_keys: frozenset[str] = frozenset(
            k for t in self.allowlist for k in (t.lower(), normalize_tool_name(t)) if k
        )
        self.byte_exact_read_tools = frozenset(
            str(t).strip().lower() for t in self.byte_exact_read_tools if str(t).strip()
        )

    def is_core_tool(self, tool_name: str) -> bool:
        """Tell whether a tool is one of ``DEFAULT_CORE_PINNED_TOOLS``."""
        lower = tool_name.strip().lower()
        norm = normalize_tool_name(tool_name)
        return lower in DEFAULT_CORE_PINNED_TOOLS or norm in DEFAULT_CORE_PINNED_TOOLS

    def is_core_pinned(self, tool_name: str) -> bool:
        """Tell whether the complete schema of a tool stays in the tool list."""
        lower = tool_name.strip().lower()
        norm = normalize_tool_name(tool_name)
        return lower in self._pinned_keys or norm in self._pinned_keys

    def is_blocked(self, tool_name: str) -> bool:
        """Tell whether a tool is on the blocklist."""
        lower = tool_name.strip().lower()
        norm = normalize_tool_name(tool_name)
        return lower in self._blocklist_keys or norm in self._blocklist_keys

    def is_allowed(self, tool_name: str) -> bool:
        """Tell whether the allowlist allows a tool. An empty allowlist allows every tool."""
        if not self.allowlist:
            return True
        lower = tool_name.strip().lower()
        norm = normalize_tool_name(tool_name)
        return lower in self._allowlist_keys or norm in self._allowlist_keys

    def is_byte_exact_read(self, tool_name: str) -> bool:
        """Tell whether the results of a tool must stay unchanged."""
        lower = tool_name.strip().lower()
        norm = normalize_tool_name(tool_name)
        return lower in self.byte_exact_read_tools or norm in self.byte_exact_read_tools
