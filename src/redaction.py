"""Remove credentials from text and from structured fields before they are stored or logged."""

from __future__ import annotations

import re
from typing import Any

_KEY_VALUE = re.compile(
    r"(?i)\b(api[_-]?key|secret|password|passwd|access[_-]?token|auth[_-]?token)"
    r"\s*[:=]\s*['\"]?([^\s'\"]{8,})['\"]?"
)
_URL_PASSWORD = re.compile(r"(\b[a-z][a-z0-9+.-]{1,20}://[^\s/:@?#]{1,256}:)[^\s/@?#]{1,256}(?=@)")
_SECRETS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(
        r"\b(?:sk-ant-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{12,}"
        r"|github_pat_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_-]{16,}|xox[abeprs]-[A-Za-z0-9-]{10,}"
        r"|AKIA[0-9A-Z]{16}|AIza[A-Za-z0-9_-]{35}|npm_[A-Za-z0-9]{30,}|pypi-[A-Za-z0-9_-]{30,}"
        r"|hf_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})\b"
    ),
    re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{12,}=*"),
)

# Field names that always hold something private, wherever they occur in the name.
_PRIVATE_NAMES = (
    "password",
    "passwd",
    "secret",
    "credential",
    "api_key",
    "apikey",
    "private_key",
    "access_key",
    "authorization",
    "bearer",
    "cookie",
    "email",
    "credit_card",
    "ip_address",
)
# Private only as a whole word, so that "author" and "telephony" stay readable.
_PRIVATE_WORDS = frozenset({"auth", "ssn", "phone"})
# "token" is a credential when it holds text and a measurement when it holds a number.
_TOKEN_WORDS = frozenset({"token", "tokens"})


def redact_secrets(text: str) -> str:
    """Replace credentials in *text* with ``[REDACTED_SECRET]``."""
    if not text:
        return text
    for pattern in _SECRETS:
        text = pattern.sub("[REDACTED_SECRET]", text)
    text = _KEY_VALUE.sub(lambda match: f"{match.group(1)}=[REDACTED_SECRET]", text)
    return _URL_PASSWORD.sub(r"\1[REDACTED_SECRET]", text)


def is_private_field(name: str, value: Any) -> bool:
    """Return whether the name or the value of a field shows that it holds private data."""
    normalized = name.lower().replace("-", "_")
    words = set(normalized.split("_"))
    if words & _TOKEN_WORDS and not isinstance(value, (int, float)):
        return True
    return bool(words & _PRIVATE_WORDS) or any(part in normalized for part in _PRIVATE_NAMES)


def redact_fields(value: Any) -> Any:
    """Return a copy of *value* with private fields and credentials replaced. Tuples become lists."""
    if isinstance(value, dict):
        return {
            key: (
                "[REDACTED]"
                if isinstance(key, str) and is_private_field(key, item)
                else redact_fields(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_fields(item) for item in value]
    return redact_secrets(value) if isinstance(value, str) else value
