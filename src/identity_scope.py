"""Helpers for tenant-aware document identity and filtering."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Optional
from urllib.parse import quote, unquote

from .safe_identifier import validate_safe_storage_id

SCOPE_PREFIX = "scope__"
_SCOPE_PREFIX = SCOPE_PREFIX
_FIELD_TOKENS = (
    ("workspace_id", "w"),
    ("user_id", "u"),
    ("agent_id", "a"),
    ("session_id", "s"),
)
_STRICT_PERCENT_RE = re.compile(r"\A(?:[^%]|%[0-9A-Fa-f]{2})+\Z")


def _encode(value: str) -> str:
    # quote() intentionally leaves "_" unescaped, but our "__" delimiter uses
    # underscores, so encode them explicitly to keep parsing unambiguous.
    return quote(value, safe="").replace("_", "%5F")


def _decode(value: str) -> str:
    return unquote(value)


def _scope_values(
    workspace_id: Optional[str] = None,
    user_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    return {
        "workspace_id": workspace_id,
        "user_id": user_id,
        "agent_id": agent_id,
        "session_id": session_id,
    }


def compose_scoped_file_id(
    file_id: str,
    workspace_id: Optional[str] = None,
    user_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> str:
    """Compose a canonical internal file id for a tenant-scoped document."""
    if not any((workspace_id, user_id, agent_id, session_id)):
        return file_id

    scope = _scope_values(workspace_id, user_id, agent_id, session_id)
    parts = [_SCOPE_PREFIX.rstrip("_")]
    for field, token in _FIELD_TOKENS:
        value = scope[field]
        if value is not None:
            parts.append(f"{token}={_encode(value)}")
    parts.append(f"f={_encode(file_id)}")
    return "__".join(parts)


def parse_scoped_file_id(scoped_or_raw_file_id: str) -> Dict[str, Optional[str]]:
    """Parse a scoped file id into visible file id plus optional scope fields."""
    if not scoped_or_raw_file_id.startswith(_SCOPE_PREFIX):
        return {
            "file_id": scoped_or_raw_file_id,
            "workspace_id": None,
            "user_id": None,
            "agent_id": None,
            "session_id": None,
        }

    parsed: Dict[str, Optional[str]] = {
        "file_id": None,
        "workspace_id": None,
        "user_id": None,
        "agent_id": None,
        "session_id": None,
    }
    token_to_field = {token: field for field, token in _FIELD_TOKENS}
    for part in scoped_or_raw_file_id.split("__")[1:]:
        if "=" not in part:
            continue
        token, raw_value = part.split("=", 1)
        if token == "f":
            parsed["file_id"] = _decode(raw_value)
        elif token in token_to_field:
            parsed[token_to_field[token]] = _decode(raw_value)

    parsed["file_id"] = parsed["file_id"] or scoped_or_raw_file_id
    return parsed


def display_file_id(scoped_or_raw_file_id: str) -> str:
    """Return the external file id for a stored internal identity."""
    return str(parse_scoped_file_id(scoped_or_raw_file_id)["file_id"])


def has_scope(
    workspace_id: Optional[str] = None,
    user_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> bool:
    return any((workspace_id, user_id, agent_id, session_id))


def scope_matches(
    scoped_or_raw_file_id: str,
    workspace_id: Optional[str] = None,
    user_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> bool:
    """
    Return True when a document belongs to the requested scope.

    With no requested scope, only unscoped documents match. This preserves
    backward-compatible single-tenant behavior while preventing scoped data
    from leaking into legacy calls.
    """
    parsed = parse_scoped_file_id(scoped_or_raw_file_id)
    requested = _scope_values(workspace_id, user_id, agent_id, session_id)

    if not has_scope(**requested):
        return not has_scope(
            parsed["workspace_id"],
            parsed["user_id"],
            parsed["agent_id"],
            parsed["session_id"],
        )

    for field, requested_value in requested.items():
        if requested_value is not None and parsed[field] != requested_value:
            return False
    return True


def _decode_strict(raw_value: str) -> str:
    if not raw_value:
        raise ValueError("Empty encoded value in scoped file_id")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_value):
        raise ValueError("Control character in scoped file_id")
    if not _STRICT_PERCENT_RE.fullmatch(raw_value):
        raise ValueError("Malformed percent-encoding in scoped file_id")
    return unquote(raw_value)


def _validate_decoded_component(value: str, field_name: str, *, allow_subdirs: bool) -> None:
    if (
        any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
        or ".." in value
        or "\\" in value
        or ":" in value
    ):
        raise ValueError(f"Unsafe {field_name} in scoped file_id")
    err = validate_safe_storage_id(
        value,
        field_name,
        allow_subdirs=allow_subdirs,
        allow_empty=False,
        allow_reserved_prefix=False,
    )
    if err:
        raise ValueError(err)


def parse_scoped_file_id_strict(scoped_id: str) -> Dict[str, Any]:
    """Strictly parse and validate a canonical scoped document identifier."""
    if not isinstance(scoped_id, str) or not scoped_id.startswith(SCOPE_PREFIX):
        raise ValueError("Scoped file_id must start with 'scope__'")

    parts = scoped_id.split("__")
    if len(parts) < 3 or parts[0] != "scope":
        raise ValueError("Scoped file_id must contain scope tokens and trailing 'f=' token")

    token_to_field = {token: field for field, token in _FIELD_TOKENS}
    token_order = {token: idx for idx, (_, token) in enumerate(_FIELD_TOKENS)}
    parsed: Dict[str, Any] = {
        "file_id": None,
        "workspace_id": None,
        "user_id": None,
        "agent_id": None,
        "session_id": None,
    }

    last_order = -1
    for part in parts[1:-1]:
        if "=" not in part:
            raise ValueError("Malformed scope token in scoped file_id")
        token, raw_value = part.split("=", 1)
        if token not in token_to_field:
            raise ValueError(f"Unknown or misplaced scope token '{token}'")
        order = token_order[token]
        if order <= last_order:
            raise ValueError("Scope tokens out of canonical order or duplicated")
        last_order = order
        decoded = _decode_strict(raw_value)
        field = token_to_field[token]
        _validate_decoded_component(decoded, field, allow_subdirs=False)
        parsed[field] = decoded

    file_part = parts[-1]
    if "=" not in file_part:
        raise ValueError("Malformed file token in scoped file_id")
    file_token, raw_file_value = file_part.split("=", 1)
    if file_token != "f":
        raise ValueError("Scoped file_id must end with 'f=' token")
    decoded_file_id = _decode_strict(raw_file_value)
    _validate_decoded_component(decoded_file_id, "file_id", allow_subdirs=True)
    parsed["file_id"] = decoded_file_id

    canonical = compose_scoped_file_id(
        decoded_file_id,
        workspace_id=parsed["workspace_id"],
        user_id=parsed["user_id"],
        agent_id=parsed["agent_id"],
        session_id=parsed["session_id"],
    )
    if canonical != scoped_id:
        raise ValueError("Scoped file_id is not in canonical form")

    return parsed


def storage_key_for_canonical_id(canonical_id: str) -> str:
    """Return a fixed-length ASCII storage key for scoped IDs, else raw ID."""
    if canonical_id.startswith(SCOPE_PREFIX):
        digest = hashlib.sha256(canonical_id.encode("utf-8")).hexdigest()
        return f"sc_{digest}"
    return canonical_id
