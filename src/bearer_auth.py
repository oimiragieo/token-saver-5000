"""Checking a shared bearer token on HTTP requests."""

from __future__ import annotations

import hmac


def is_valid_bearer(auth_header: str, expected_token: str) -> bool:
    """Verify Authorization: Bearer <token> in constant time without non-ASCII TypeError."""
    scheme, sep, supplied = auth_header.partition(" ")
    if not sep or scheme.lower() != "bearer" or not supplied:
        return False
    return hmac.compare_digest(
        supplied.encode("utf-8", errors="surrogatepass"),
        expected_token.encode("utf-8", errors="surrogatepass"),
    )
