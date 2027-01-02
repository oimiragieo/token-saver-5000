"""Access to all tools of a server through a tool list that stays the same during a session.

The client receives the core and pinned tools, or all allowed tools if there is an allowlist, and
the tool ``internal_router``. Providers can cache this list, because it does not change. The client
uses ``internal_router`` to find, inspect and call the other tools.

A search selects the tools in these steps:

1. Remove the tools on the blocklist.
2. Keep only the tools on the allowlist, if it is not empty.
3. Remove the tools with a precondition that is not met.
4. Keep the tools with the highest BM25 scores for the query.
5. Remove the excluded tools. By default, these are the tools that the client already has in its
   list. If no tool remains, return the best one.

A tool can declare preconditions and effects with ``x-preconditions`` and ``x-effects``. The effects
of each successful call are added to the state. A tool can be called when the state contains all its
preconditions.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from collections import Counter
from typing import Any
from collections.abc import Iterable

from .schema_compressor import compact_schema_l0, validate_tool_arguments
from .schema_levels import RouterPolicy

INTERNAL_ROUTER_TOOL_NAME = "internal_router"

_MAX_RESULTS = 20

INTERNAL_ROUTER_SCHEMA: dict[str, Any] = {
    "name": INTERNAL_ROUTER_TOOL_NAME,
    "description": (
        "Find, inspect or call tools that are not in the tool list. "
        "Actions: 'discover' (query), 'inspect' (tool_name), "
        "'route' (tool_name and arguments)."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["discover", "inspect", "route"],
                "default": "discover",
                "description": "Action to perform",
            },
            "query": {
                "type": "string",
                "description": "Keywords to search for with 'discover'",
            },
            "top_k": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_RESULTS,
                "default": 5,
                "description": "Maximum number of results",
            },
            "tool_name": {
                "type": "string",
                "description": "Exact name of the tool for 'inspect' and 'route'",
            },
            "arguments": {
                "type": "object",
                "default": {},
                "description": "Arguments of the tool for 'route'",
            },
        },
        "required": ["action"],
    },
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower().replace("_", " ").replace("-", " "))


def _tool_document_tokens(tool: dict[str, Any]) -> list[str]:
    parts = [tool.get("name", ""), tool.get("description", "")]
    schema = tool.get("inputSchema")
    if isinstance(schema, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            parts.extend(props.keys())
    return _tokenize(" ".join(str(p) for p in parts if p))


class CacheRouter:
    """Provides the fixed tool list, and finds, checks and routes the calls of other tools.

    Args:
        upstream_tools: Tool dictionaries of the upstream server
        policy: Blocklist, allowlist and pinned tools
        initial_state: Names that are in the state from the beginning
        search_exclusions: Names of the tools that a search leaves out (default: the fixed tool
            list)
    """

    def __init__(
        self,
        upstream_tools: list[dict[str, Any]],
        policy: RouterPolicy | None = None,
        initial_state: Iterable[str] = (),
        search_exclusions: Iterable[str] | None = None,
    ) -> None:
        self._policy = policy or RouterPolicy()
        self._tools: list[dict[str, Any]] = [compact_schema_l0(t) for t in upstream_tools]
        self._by_name: dict[str, dict[str, Any]] = {
            t["name"]: t for t in self._tools if t.get("name")
        }
        self._state: set[str] = set(initial_state)
        self._preconditions: dict[str, set[str]] = {}
        self._effects: dict[str, set[str]] = {}

        for raw in upstream_tools:
            name = raw.get("name", "")
            if not name:
                continue
            input_schema = raw.get("inputSchema")
            if not isinstance(input_schema, dict):
                input_schema = {}
            pre = raw.get("x-preconditions")
            if pre is None:
                pre = input_schema.get("x-preconditions")
            eff = raw.get("x-effects")
            if eff is None:
                eff = input_schema.get("x-effects")
            if isinstance(pre, (list, set, tuple, frozenset)):
                self._preconditions[name] = {str(x) for x in pre}
            if isinstance(eff, (list, set, tuple, frozenset)):
                self._effects[name] = {str(x) for x in eff}

        # The BM25 weights are calculated once, because the tools do not change.
        self._doc_tokens: dict[str, list[str]] = {
            t["name"]: _tool_document_tokens(t) for t in self._tools if t.get("name")
        }
        self._doc_tf: dict[str, Counter[str]] = {
            name: Counter(toks) for name, toks in self._doc_tokens.items()
        }
        n_docs = max(1, len(self._doc_tokens))
        self._avg_dl = sum(len(toks) for toks in self._doc_tokens.values()) / n_docs
        df: Counter[str] = Counter()
        for toks in self._doc_tokens.values():
            df.update(set(toks))
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }
        self._doc_dl: dict[str, int] = {name: sum(tf.values()) for name, tf in self._doc_tf.items()}
        k1 = 1.5
        b = 0.75
        avg_dl = self._avg_dl or 1.0
        postings: dict[str, list[tuple[int, float]]] = {}
        for tool_idx, tool in enumerate(self._tools):
            name = tool.get("name")
            if not name:
                continue
            tf = self._doc_tf.get(name)
            if not tf:
                continue
            dl = self._doc_dl[name]
            dl_norm = k1 * (1.0 - b + b * (dl / avg_dl))
            for term, freq in tf.items():
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                weight = idf * (freq * (k1 + 1.0)) / (freq + dl_norm)
                postings.setdefault(term, []).append((tool_idx, weight))
        self._postings: dict[str, list[tuple[int, float]]] = postings

        self._policy_cache: tuple[tuple[Any, Any, Any] | None, list[tuple[int, dict[str, Any]]]] = (
            None,
            [],
        )
        self._rebuild_policy_eligible()

        # The fixed list contains all allowed tools, or the pinned tools without an allowlist.
        resident = [
            t
            for t in self._tools
            if not self._policy.is_blocked(t["name"])
            and self._policy.is_allowed(t["name"])
            and (bool(self._policy.allowlist) or self._policy.is_core_pinned(t["name"]))
        ]
        resident.append(INTERNAL_ROUTER_SCHEMA)
        self._resident_tools: list[dict[str, Any]] = resident
        self._resident_names: frozenset[str] = frozenset(
            t["name"] for t in resident if t.get("name")
        )
        canonical = json.dumps(resident, sort_keys=True, separators=(",", ":"))
        self._resident_sha256: str = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        if search_exclusions is None:
            self._default_search_exclusions: frozenset[str] = frozenset(
                t["name"] for t in resident if t["name"] != INTERNAL_ROUTER_TOOL_NAME
            )
        else:
            self._default_search_exclusions = frozenset(search_exclusions)

    def get_resident_tools(self) -> list[dict[str, Any]]:
        """Return the fixed tool list. Its last tool is ``internal_router``."""
        return list(self._resident_tools)

    @property
    def resident_sha256(self) -> str:
        """SHA-256 digest of the fixed tool list."""
        return self._resident_sha256

    @property
    def state(self) -> frozenset[str]:
        """Initial state and the effects of all successful calls."""
        return frozenset(self._state)

    def register_preconditions(
        self,
        tool_name: str,
        requires: Iterable[str] = (),
        effects: Iterable[str] = (),
    ) -> None:
        """Set the preconditions and effects of a tool and replace its previous ones."""
        self._preconditions[tool_name] = set(requires)
        self._effects[tool_name] = set(effects)

    def is_precondition_satisfied(self, tool_name: str) -> bool:
        """Tell whether the state contains all preconditions of a tool."""
        req = self._preconditions.get(tool_name, set())
        return req.issubset(self._state)

    def advance_state(self, tool_name: str) -> frozenset[str]:
        """Add the effects of a tool to the state and return the state."""
        eff = self._effects.get(tool_name)
        if eff:
            self._state |= eff
        return self.state

    def commit_tool_effects(self, tool_name: str, succeeded: bool) -> frozenset[str]:
        """Add the effects of a tool to the state if the call succeeded, and return the state."""
        if succeeded:
            return self.advance_state(tool_name)
        return self.state

    def is_resident_tool(self, tool_name: str) -> bool:
        """Tell whether a tool is in the fixed tool list."""
        return tool_name in self._resident_names

    def _policy_cache_key(self, policy: RouterPolicy | None = None) -> tuple[Any, Any, Any]:
        pol = self._policy if policy is None else policy
        return (
            pol.blocklist,
            pol.allowlist,
            pol.core_pinned_tools,
        )

    def _rebuild_policy_eligible(
        self, policy: RouterPolicy | None = None
    ) -> list[tuple[int, dict[str, Any]]]:
        pol = self._policy if policy is None else policy
        key = self._policy_cache_key(pol)
        has_allowlist = bool(pol.allowlist)
        eligible: list[tuple[int, dict[str, Any]]] = []
        for idx, tool in enumerate(self._tools):
            name = tool["name"]
            if pol.is_blocked(name):
                continue
            if has_allowlist and not pol.is_allowed(name):
                continue
            eligible.append((idx, tool))
        self._policy_cache = (key, eligible)
        return eligible

    def _bm25_score(self, tool_name: str, query_terms: list[str]) -> float:
        if not query_terms:
            return 0.0
        tf = self._doc_tf.get(tool_name)
        if not tf:
            return 0.0
        dl = self._doc_dl.get(tool_name, 0)
        k1 = 1.5
        b = 0.75
        avg_dl = self._avg_dl or 1.0
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self._idf.get(term, 0.0)
            denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
            score += idf * (freq * (k1 + 1.0)) / denom
        return score

    def filter_tools(
        self,
        query: str = "",
        top_k: int = 5,
        search_exclusions: Iterable[str] | None = None,
        respect_preconditions: bool = True,
    ) -> list[dict[str, Any]]:
        """Return the tools that match a query best, in the steps that the module describes.

        If the query is empty or matches no tool, the first allowed tools are returned. The
        The exclusions are applied last, so the result can contain fewer than ``top_k`` tools.
        """
        # The allowed tools are stored until the policy changes.
        policy = self._policy
        cached_key, policy_eligible = self._policy_cache
        if self._policy_cache_key(policy) != cached_key:
            policy_eligible = self._rebuild_policy_eligible(policy)

        if respect_preconditions:
            eligible = [
                (tool_idx, t)
                for tool_idx, t in policy_eligible
                if self.is_precondition_satisfied(t["name"])
            ]
        else:
            eligible = policy_eligible

        if not eligible:
            return []

        k = max(1, top_k)
        q_terms = _tokenize(query)
        if not q_terms:
            stage_k = [t for _, t in eligible[:k]]
        else:
            eligible_idx_set = {tool_idx for tool_idx, _ in eligible}
            scores: dict[int, float] = {}
            postings = self._postings
            for term in q_terms:
                hits = postings.get(term)
                if not hits:
                    continue
                for tool_idx, weight in hits:
                    if tool_idx in eligible_idx_set:
                        scores[tool_idx] = scores.get(tool_idx, 0.0) + weight
            if not scores:
                stage_k = [t for _, t in eligible[:k]]
            else:
                scored = [
                    (-scores.get(tool_idx, 0.0), pos, t)
                    for pos, (tool_idx, t) in enumerate(eligible)
                ]
                top_items = heapq.nsmallest(k, scored) if k < len(scored) else sorted(scored)
                stage_k = [item[2] for item in top_items]

        yl = (
            self._default_search_exclusions
            if search_exclusions is None
            else frozenset(search_exclusions)
        )
        if not yl:
            return stage_k
        stage_y = [t for t in stage_k if t["name"] not in yl]
        if not stage_y and stage_k:
            return [stage_k[0]]
        return stage_y

    def validate_call(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        validate_arguments: bool = True,
    ) -> dict[str, Any]:
        """Check whether a tool may be called with the given arguments.

        Returns:
            Dictionary with ``allowed``, ``reason``, ``errors`` and ``error_message``, and with
            ``missing_preconditions`` if a precondition is not met
        """
        if tool_name not in self._by_name:
            return {
                "allowed": False,
                "reason": "unknown_tool",
                "errors": [f"Unknown tool '{tool_name}'"],
                "error_message": f"Unknown tool '{tool_name}'",
            }
        if self._policy.is_blocked(tool_name):
            return {
                "allowed": False,
                "reason": "blocked",
                "errors": [f"Tool '{tool_name}' is blocked"],
                "error_message": f"Tool '{tool_name}' is blocked",
            }
        if self._policy.allowlist and not self._policy.is_allowed(tool_name):
            return {
                "allowed": False,
                "reason": "not_allowed",
                "errors": [f"Tool '{tool_name}' is not allowed"],
                "error_message": f"Tool '{tool_name}' is not allowed",
            }
        missing = sorted(self._preconditions.get(tool_name, set()) - self._state)
        if missing:
            msg = f"Tool '{tool_name}' cannot be called yet. Missing preconditions: {', '.join(missing)}"
            return {
                "allowed": False,
                "reason": "precondition_unmet",
                "missing_preconditions": missing,
                "errors": [msg],
                "error_message": msg,
            }
        if arguments is not None and validate_arguments:
            schema = self._by_name[tool_name].get("inputSchema", {})
            val = validate_tool_arguments(tool_name, arguments, schema)
            if not val["valid"]:
                return {
                    "allowed": False,
                    "reason": "invalid_arguments",
                    "errors": val["errors"],
                    "error_message": val["error_message"],
                }
        return {"allowed": True, "reason": "ok", "errors": [], "error_message": ""}

    def route_internal_call(
        self,
        arguments: dict[str, Any],
        *,
        validate_arguments: bool = True,
    ) -> dict[str, Any]:
        """Handle a call of ``internal_router``.

        ``route`` does not call the tool. It returns a dictionary with ``_invoke_upstream``, and the
        proxy sends the call to the upstream server.
        """
        if not isinstance(arguments, dict):
            return {
                "status": "error",
                "reason": "invalid_arguments",
                "error_message": (
                    f"internal_router arguments must be an object, got {type(arguments).__name__}"
                ),
            }

        raw_action = arguments.get("action", "discover")
        if not isinstance(raw_action, str):
            return {
                "status": "error",
                "reason": "unknown_action",
                "error_message": f"action must be a string, got {type(raw_action).__name__}",
            }
        action = raw_action.lower()

        if action == "discover":
            raw_query = arguments.get("query", "")
            if raw_query is None:
                query = ""
            elif isinstance(raw_query, str):
                query = raw_query
            else:
                return {
                    "status": "error",
                    "action": "discover",
                    "reason": "invalid_arguments",
                    "error_message": f"query must be a string, got {type(raw_query).__name__}",
                }
            raw_top_k = arguments.get("top_k", 5)
            if isinstance(raw_top_k, bool):
                return {
                    "status": "error",
                    "action": "discover",
                    "reason": "invalid_top_k",
                    "error_message": "top_k must be an integer, not bool",
                }
            if isinstance(raw_top_k, int):
                top_k = raw_top_k
            elif isinstance(raw_top_k, str):
                try:
                    top_k = int(raw_top_k.strip())
                except ValueError:
                    return {
                        "status": "error",
                        "action": "discover",
                        "reason": "invalid_top_k",
                        "error_message": f"top_k must be an integer, got {raw_top_k!r}",
                    }
            else:
                return {
                    "status": "error",
                    "action": "discover",
                    "reason": "invalid_top_k",
                    "error_message": f"top_k must be an integer, got {type(raw_top_k).__name__}",
                }
            top_k = max(1, min(_MAX_RESULTS, top_k))
            candidates = self.filter_tools(query=query, top_k=top_k)
            return {
                "status": "success",
                "action": "discover",
                "results": [
                    {
                        "name": t["name"],
                        "description": t.get("description", "")[:200],
                    }
                    for t in candidates
                ],
                "total_tools": len(self._tools),
            }

        if action == "inspect":
            raw_tool_name = arguments.get("tool_name")
            if not isinstance(raw_tool_name, str) or not raw_tool_name.strip():
                return {
                    "status": "error",
                    "action": "inspect",
                    "reason": "invalid_arguments",
                    "error_message": "tool_name must be a non-empty string",
                }
            tool_name = raw_tool_name
            gate = self.validate_call(tool_name, validate_arguments=validate_arguments)
            if not gate["allowed"]:
                return {"status": "error", "action": "inspect", **gate}
            return {
                "status": "success",
                "action": "inspect",
                "tool": self._by_name[tool_name],
            }

        if action == "route":
            raw_tool_name = arguments.get("tool_name")
            if not isinstance(raw_tool_name, str) or not raw_tool_name.strip():
                return {
                    "status": "error",
                    "action": "route",
                    "reason": "invalid_arguments",
                    "error_message": "tool_name must be a non-empty string",
                }
            tool_name = raw_tool_name
            if self._policy.is_core_tool(tool_name) and tool_name in self._resident_names:
                msg = (
                    f"Tool '{tool_name}' is in the tool list, so it cannot be called "
                    f"through '{INTERNAL_ROUTER_TOOL_NAME}'. Call '{tool_name}' directly."
                )
                return {
                    "status": "error",
                    "action": "route",
                    "allowed": False,
                    "reason": "resident_tool_direct_only",
                    "errors": [msg],
                    "error_message": msg,
                }
            tool_args = arguments.get("arguments", {})
            if tool_args is None:
                tool_args = {}
            if not isinstance(tool_args, dict):
                return {
                    "status": "error",
                    "action": "route",
                    "reason": "invalid_arguments",
                    "error_message": f"arguments must be an object, got {type(tool_args).__name__}",
                }
            gate = self.validate_call(tool_name, tool_args, validate_arguments=validate_arguments)
            if not gate["allowed"]:
                return {"status": "error", "action": "route", **gate}
            return {
                "_invoke_upstream": True,
                "tool_name": tool_name,
                "arguments": tool_args,
            }

        return {
            "status": "error",
            "reason": "unknown_action",
            "error_message": f"Unknown action {action!r}. Use 'discover', 'inspect' or 'route'",
        }
