"""Checks of identifiers that callers supply.

An identifier that becomes part of a path must not lead out of the storage directory (CWE-22).
Looking for ".." is not enough, because ``Path("base") / "/etc"`` returns ``/etc``. Storage
identifiers can therefore contain only a small set of characters.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

# A file_id can contain folders, such as "docs/guide/setup.md". Other identifiers cannot.
_SAFE_ID_WITH_SUBDIRS_RE = re.compile(r"\A[a-zA-Z0-9_\-./]+\Z")
_SAFE_ID_NO_SUBDIRS_RE = re.compile(r"\A[a-zA-Z0-9_\-.]+\Z")


# Identity providers issue values such as "auth0|5f7c" or "alice@example.com".
MAX_SCOPE_VALUE_LENGTH = 512


def validate_scope_value(value: str, field_name: str) -> str | None:
    """Return an error message if *value* cannot identify a workspace, user, agent or session.

    Any printable character is allowed, because scope values never become part of a path. They are
    percent-encoded into the document ID, and storage uses a hash of that ID.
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


def reserved_prefix_error(value: str, field_name: str) -> str | None:
    """Return an error message if *value* starts with the prefix of internal identifiers.

    With such a name, a document without a scope could appear in the scope of another caller.
    """
    if value.startswith("scope__"):
        return f"{field_name} must not start with reserved prefix 'scope__'"
    return None


def new_document_id_error(value: str, field_name: str = "file_id") -> str | None:
    """Return an error message if *value* cannot be the ID of a new document, else ``None``.

    IDs such as ``./a.md``, ``x//a.md`` and ``a.md/`` would share a file with another ID. Documents
    that were stored with such an ID can still be read and deleted.
    """
    if error := validate_safe_storage_id(value, field_name, allow_subdirs=True):
        return error
    if value and {"", "."} & set(value.split("/")):
        clean = str(PurePosixPath(value))
        tip = "" if clean == "." else f". Use '{clean}' instead"
        return f"{field_name} must not contain '.' or an empty name between slashes{tip}"
    return None


def validate_safe_storage_id(
    value: str,
    field_name: str = "id",
    *,
    allow_subdirs: bool = False,
    allow_empty: bool = True,
    allow_reserved_prefix: bool = False,
) -> str | None:
    """Return an error message if *value* is not safe as part of a storage path, else ``None``.

    Args:
        value: The identifier.
        field_name: Name of the identifier for the error message.
        allow_subdirs: Whether the identifier can contain forward slashes.
        allow_empty: Whether an empty identifier is valid.
        allow_reserved_prefix: Whether the identifier can start with ``scope__``.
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

    if not allow_reserved_prefix and (error := reserved_prefix_error(value, field_name)):
        return error

    # Stored documents with a scope have names that start with "sc_".
    if allow_subdirs and any(part.lower().startswith("sc_") for part in value.split("/")):
        return f"{field_name} must not use reserved 'sc_' storage prefix"

    charset_re = _SAFE_ID_WITH_SUBDIRS_RE if allow_subdirs else _SAFE_ID_NO_SUBDIRS_RE
    if not charset_re.fullmatch(value):
        allowed = (
            "alphanumeric characters, underscores, hyphens, dots, or forward slashes"
            if allow_subdirs
            else "alphanumeric characters, underscores, hyphens, or dots"
        )
        return f"{field_name} must contain only {allowed}"

    return None


def file_id_for_path(path: str) -> str:
    """Return the document ID for a relative file path.

    The path itself is the ID if it is valid. Otherwise invalid characters are replaced, and a hash
    of the path keeps IDs of different files apart: ``My plan.md`` becomes ``My_plan-1f0c6a52.md``.
    """
    if validate_safe_storage_id(path, allow_subdirs=True, allow_empty=False) is None:
        return path
    folder, _, name = path.rpartition("/")
    stem, dot, extension = name.rpartition(".")
    digest = hashlib.sha256(path.encode("utf-8", "surrogateescape")).hexdigest()[:8]
    safe = f"{folder}/{stem or extension}-{digest}{dot if stem else ''}{extension if stem else ''}"
    safe = re.sub(r"[^a-zA-Z0-9_\-./]", "_", safe).replace("..", "_.").lstrip("/")
    return re.sub(r"(?i)(^|/)(?=sc_)", r"\1file_", safe)
