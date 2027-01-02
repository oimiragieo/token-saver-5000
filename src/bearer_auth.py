"""Check of the shared bearer token in HTTP requests."""

from __future__ import annotations

import hmac


def is_valid_bearer(auth_header: str, expected_token: str) -> bool:
    """Return whether an Authorization header contains the expected bearer token.

    The comparison takes constant time. The tokens are compared as bytes, because
    ``hmac.compare_digest`` raises TypeError for strings with non-ASCII characters.
    """
    scheme, sep, supplied = auth_header.partition(" ")
    if not sep or scheme.lower() != "bearer" or not supplied:
        return False
    return hmac.compare_digest(
        supplied.encode("utf-8", errors="surrogatepass"),
        expected_token.encode("utf-8", errors="surrogatepass"),
    )
