"""Shared allowlist validation for caller-supplied storage identifiers.

Used to reject ``file_id``/``session_id``-style values that could escape an
intended storage directory when joined onto a base ``Path`` (CWE-22). A
denylist alone (rejecting only ``".."``) is exactly how this class of bug
happened: an absolute path or a Windows drive-letter/UNC path bypasses a
``".."``-only check while still escaping the base directory, because
``Path.__truediv__`` silently REPLACES the whole path when the right-hand
operand is itself absolute -- it does not raise, and it does not confine
the result to the left-hand base.

Prefer a strict allowlist charset over trying to enumerate every unsafe
shape; a denylist has to be complete on every call, an allowlist only has
to be complete once.
"""

from __future__ import annotations

import re
from pathlib import Path, PureWindowsPath

# file_id-style identifiers may legitimately contain forward-slash path
# segments (e.g. "docs/audits/foo/bar.md" -- see persistence.py's
# _atomic_write_json docstring, which documents this as an intentional
# customer-facing pattern). session_id/workspace_id/user_id/agent_id style
# identifiers never need directory segments.
_SAFE_ID_WITH_SUBDIRS_RE = re.compile(r"\A[a-zA-Z0-9_\-./]+\Z")
_SAFE_ID_NO_SUBDIRS_RE = re.compile(r"\A[a-zA-Z0-9_\-.]+\Z")


# Identity providers issue values such as "auth0|5f7c" or "alice@example.com".
MAX_SCOPE_VALUE_LENGTH = 512


def validate_scope_value(value: str, field_name: str) -> str | None:
    """Return an error message if *value* cannot identify a workspace, user, agent or session.

    Scope values never become part of a path: they are percent-encoded into the
    canonical document ID, and storage uses a hash of that ID. They therefore
    need no character allowlist.
    """
    if not isinstance(value, str):
        return f"{field_name} must be a string"
    if not value:
        return f"{field_name} must not be empty"
    if len(value) > MAX_SCOPE_VALUE_LENGTH:
        return f"{field_name} must not be longer than {MAX_SCOPE_VALUE_LENGTH} characters"
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return f"{field_name} must not contain control characters"
    return None


def validate_safe_storage_id(
    value: str,
    field_name: str = "id",
    *,
    allow_subdirs: bool = False,
    allow_empty: bool = True,
    allow_reserved_prefix: bool = False,
) -> str | None:
    """Return an error message if *value* is unsafe to join onto a base
    storage ``Path``, else ``None``.

    Checks (in order): string type/emptiness, control characters (incl. NUL
    and newlines), colons, backslashes, ``".."`` parent-directory references,
    leading slashes and POSIX/Windows absolute/UNC paths, reserved ``scope__``
    prefix, and strict ``fullmatch`` against the allowlisted charset.
    """
    if not isinstance(value, str):
        return f"{field_name} must be a string"

    if not value:
        return None if allow_empty else f"{field_name} must not be empty"

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return f"{field_name} must not contain control characters"

    if ":" in value:
        return f"{field_name} must not contain ':'"

    if "\\" in value:
        return f"{field_name} must not contain backslashes"

    if ".." in value:
        return f"{field_name} must not contain '..' (parent-directory reference)"

    if value.startswith("/"):
        return f"{field_name} must not be an absolute path"

    if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
        return f"{field_name} must not be an absolute path"

    if not allow_reserved_prefix and value.startswith("scope__"):
        return f"{field_name} must not start with reserved prefix 'scope__'"

    charset_re = _SAFE_ID_WITH_SUBDIRS_RE if allow_subdirs else _SAFE_ID_NO_SUBDIRS_RE
    if not charset_re.fullmatch(value):
        allowed = (
            "alphanumeric characters, underscores, hyphens, dots, or forward slashes"
            if allow_subdirs
            else "alphanumeric characters, underscores, hyphens, or dots"
        )
        return f"{field_name} must contain only {allowed}"

    return None
