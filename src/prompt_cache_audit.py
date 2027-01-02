"""Checks whether the sections of a prompt allow providers to cache its beginning."""

from __future__ import annotations

import re
from typing import Any

CANONICAL_SECTION_ORDER = [
    "tool_definitions",
    "system_instructions",
    "rag_context",
    "few_shot_examples",
    "chat_history",
    "metadata",
    "user_query",
]

_SECTION_INDEX = {name: index for index, name in enumerate(CANONICAL_SECTION_ORDER)}
_VOLATILE_SECTIONS = {"metadata", "user_query"}
_VOLATILE_PATTERNS = [
    (
        "uuid_like_token",
        re.compile(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}\b"
        ),
        "UUIDs in stable prompt sections usually prevent providers from reusing the cached prefix.",
    ),
    (
        "iso_timestamp",
        re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})\b"),
        "Put timestamps in the metadata or user_query section, not in the stable prefix.",
    ),
    (
        "volatile_key_name",
        re.compile(
            r"\b(?:request_id|session_id|trace_id|timestamp|current_time|uuid)\b", re.IGNORECASE
        ),
        "Put identifiers of a request or session at the end of the prompt, not in the stable prefix.",
    ),
]


def _normalize_sections(sections: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not isinstance(sections, list) or not sections:
        raise ValueError("'sections' must be a non-empty list")

    normalized: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for item in sections:
        if not isinstance(item, dict):
            raise ValueError("Each section must be an object with 'name' and 'content'")
        name = item.get("name")
        content = item.get("content")
        if name not in _SECTION_INDEX:
            raise ValueError(
                f"Unknown section name '{name}'. Expected one of: {', '.join(CANONICAL_SECTION_ORDER)}"
            )
        if name in seen_names:
            raise ValueError(f"Duplicate section name '{name}' is not allowed")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Section '{name}' requires non-empty string 'content'")
        seen_names.add(name)
        normalized.append({"name": name, "content": content})
    return normalized


def _render_sections(sections: list[dict[str, str]]) -> str:
    return "\n\n".join(f"[{item['name']}]\n{item['content']}" for item in sections)


def audit_prompt_cacheability(sections: list[dict[str, Any]]) -> dict[str, Any]:
    """Rate how well providers can cache the beginning of a prompt.

    The score starts at 100. It decreases by 25 if the sections are not in the recommended order,
    and by 20 for each stable section that contains a UUID, a timestamp or the name of a runtime
    identifier.

    Raises:
        ValueError: If a section is unknown, repeated or empty
    """
    normalized = _normalize_sections(sections)
    issues: list[dict[str, str]] = []
    score = 100

    indices = [_SECTION_INDEX[item["name"]] for item in normalized]
    if indices != sorted(indices):
        issues.append(
            {
                "code": "section_order_violation",
                "message": (
                    "The prompt sections are not in the recommended order. Put tool definitions, system "
                    "instructions, documents and examples before the chat history, metadata and user query."
                ),
            }
        )
        score -= 25

    for item in normalized:
        if item["name"] in _VOLATILE_SECTIONS:
            continue
        for code, pattern, message in _VOLATILE_PATTERNS:
            if pattern.search(item["content"]):
                issues.append(
                    {
                        "code": "volatile_content_in_stable_section",
                        "message": f"{message} Section '{item['name']}' matches the pattern {code}.",
                    }
                )
                score -= 20
                break

    first_volatile_index = next(
        (index for index, item in enumerate(normalized) if item["name"] in _VOLATILE_SECTIONS),
        len(normalized),
    )
    stable_sections = normalized[:first_volatile_index]
    volatile_sections = normalized[first_volatile_index:]
    score = max(score, 0)

    return {
        "score": score,
        "is_cache_friendly": score >= 80 and not issues,
        "issues": issues,
        "recommended_order": list(CANONICAL_SECTION_ORDER),
        "present_order": [item["name"] for item in normalized],
        "cacheable_prefix": _render_sections(stable_sections) if stable_sections else "",
        "volatile_suffix": _render_sections(volatile_sections) if volatile_sections else "",
    }
