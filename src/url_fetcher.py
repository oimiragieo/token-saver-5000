"""Downloads the document that the file_url argument of ingest_context names.

The URL comes from the client, so the module protects the internal network against server-side
request forgery (SSRF):

1. Only HTTPS URLs are allowed.
2. Hostnames of metadata services and the ``.internal`` domain are blocked.
3. All addresses of the host must be public. An IPv6 address that contains an IPv4 address is
   checked as the IPv4 address.
4. The host is resolved twice, and the addresses must be the same. The connection then uses the
   checked addresses, so that the HTTP client does not resolve the name again.
5. Redirects are not followed.
6. Responses are limited to 10 MB. Both the Content-Length header and the received bytes are
   checked.
7. Connecting, reading and the whole request have time limits.
8. Only text, JSON, XML and YAML content types are accepted.

``src.outbound_address_policy`` decides which addresses are public.
"""

import asyncio
import ipaddress
import re
import socket
import time
from threading import BoundedSemaphore, Thread

from typing import Any

import httpx

from .outbound_address_policy import normalize_address, rejection_reason

_MAX_BYTES = 10 * 1024 * 1024  # 10 MB

_ALLOWED_CONTENT_TYPE_PREFIXES = (
    "text/",
    "application/json",
    "application/xml",
    "application/yaml",
    "application/x-yaml",
)

_TIMEOUT = httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0)
_DNS_RESOLVE_TIMEOUT_S = 5.0
_FETCH_TOTAL_TIMEOUT_S = 30.0
_DNS_SLOTS = BoundedSemaphore(8)

_HTML_CHARSET_RE = re.compile(rb"<meta\s[^>]{0,300}?charset\s*=\s*[\"']?\s*([\w.:-]{1,40})", re.I)
_XML_ENCODING_RE = re.compile(rb"^<\?xml\s[^>]{0,200}?encoding\s*=\s*[\"']([\w.:-]{1,40})", re.I)

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "169.254.169.254",  # Metadata service of AWS, Google Cloud and Azure
        "169.254.169.254.nip.io",  # Public DNS name that resolves to the same address
        "metadata.google.internal",
        "metadata.aws.internal",
        "metadata",
    }
)


class URLFetchError(Exception):
    """Raised when a URL is not allowed or cannot be downloaded.

    Attributes:
        code: Error code for the caller.
    """

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


# --- Address checks ---


def _normalize_ip_address(ip_str: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Return the address object. An IPv4-mapped IPv6 address becomes an IPv4 address.

    Python does not treat ``::ffff:127.0.0.1`` as a loopback address, so it must be converted before
    the check.
    """
    return normalize_address(ipaddress.ip_address(ip_str))


def _is_private_ip(addr: str) -> bool:
    """Check whether an address is not public."""
    try:
        ip = _normalize_ip_address(addr)
    except ValueError:
        # Not an IP address
        return False

    return rejection_reason(ip) is not None


def _is_blocked_hostname(host: str) -> bool:
    """Check whether a hostname belongs to a metadata service or an internal network.

    This covers _BLOCKED_HOSTNAMES and the ``.internal`` domain, which cloud providers use for
    internal names. Case and a trailing dot are ignored.
    """
    lower = host.lower().rstrip(".")
    if lower in _BLOCKED_HOSTNAMES:
        return True
    if lower.endswith(".internal") or lower == "internal":
        return True
    return False


def _resolve_host(host: str) -> set[str]:
    """Return the IP addresses of a host.

    Raises:
        URLFetchError(code="dns_error"): If the host cannot be resolved.
    """
    try:
        results = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise URLFetchError(
            f"DNS resolution failed for host '{host}': {exc}",
            code="dns_error",
        ) from exc
    return {str(sockaddr[0]) for _family, _type, _proto, _canonname, sockaddr in results}


def _check_resolved_ips(host: str, ips: set[str]) -> None:
    """Check that all addresses are public.

    Raises:
        URLFetchError(code="private_ip"): If an address is not public.
    """
    for ip_addr in ips:
        if _is_private_ip(ip_addr):
            raise URLFetchError(
                f"Host '{host}' resolves to a private/reserved IP address ({ip_addr}). "
                "Fetching private network resources is not allowed.",
                code="private_ip",
            )


def _resolve_and_check_host(host: str) -> set[str]:
    """Return the IP addresses of a host after checking that all of them are public.

    Raises:
        URLFetchError(code="private_ip"): If an address is not public.
        URLFetchError(code="dns_error"): If the host cannot be resolved.
    """
    ips = _resolve_host(host)
    _check_resolved_ips(host, ips)
    return ips


def _check_dns_rebinding(host: str, first_ips: set[str]) -> None:
    """Resolve the host again and check that the addresses are the same.

    An attacker can change the DNS record after the first check to make the server connect to an
    internal address.

    Raises:
        URLFetchError(code="dns_rebinding"): If the addresses changed.
        URLFetchError(code="private_ip"): If a new address is not public.
    """
    second_ips = _resolve_host(host)
    _check_resolved_ips(host, second_ips)
    if second_ips != first_ips:
        raise URLFetchError(
            f"DNS rebinding detected for host '{host}': IP set changed between "
            f"pre-connect check ({sorted(first_ips)}) and connection "
            f"({sorted(second_ips)}). Request blocked.",
            code="dns_rebinding",
        )


def _connection_order(ips: set[str]) -> list[str]:
    """Return the addresses in a fixed order. IPv4 comes first, because IPv6 is often missing."""
    return sorted(ips, key=lambda ip: (":" in ip, ip))


def _pin_request(
    url: str, host: str, validated_ips: set[str]
) -> tuple[httpx.URL, dict[str, str], dict[str, str]]:
    """Build a request that connects to a checked IP address.

    The URL contains the address instead of the hostname. Otherwise the HTTP client would resolve
    the name again, and the result could be a different address.

    The hostname is still sent in the ``Host`` header. The ``sni_hostname`` extension of httpx makes
    TLS verify the certificate for the hostname and not for the address. It must be a ``str``,
    because the ``ssl`` module does not accept bytes.

    Returns:
        (pinned_url, headers, extensions) for ``httpx.AsyncClient.stream``
    """
    pinned_ip = _connection_order(validated_ips)[0]
    parsed = httpx.URL(url)
    pinned_url = parsed.copy_with(host=pinned_ip)
    port = parsed.port  # None for the default port
    # An IPv6 address needs brackets in the Host header. Hostnames never contain a colon.
    header_host = f"[{host}]" if ":" in host else host
    host_header = f"{header_host}:{port}" if port else header_host
    headers = {"Host": host_header}
    extensions: dict[str, str] = {}
    if parsed.scheme == "https":
        extensions["sni_hostname"] = host
    return pinned_url, headers, extensions


async def _run_dns(function, *args):
    """Run a DNS lookup in a separate thread and wait for the result.

    A lookup cannot be interrupted. It keeps its slot until it ends, even if the caller stops
    waiting.
    """
    slots = _DNS_SLOTS
    if not slots.acquire(blocking=False):
        raise URLFetchError("Too many DNS lookups are running. Try again later.", code="timeout")
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def publish(result, error):
        if not future.done():
            if error is None:
                future.set_result(result)
            else:
                future.set_exception(error)

    def worker():
        try:
            result: Any = None
            error: BaseException | None = None
            try:
                result = function(*args)
            except BaseException as exc:
                error = exc
            try:
                loop.call_soon_threadsafe(publish, result, error)
            except RuntimeError:
                pass  # The event loop was closed while the lookup was running.
        finally:
            slots.release()

    try:
        Thread(target=worker, name="url-dns", daemon=True).start()
    except BaseException:
        slots.release()
        raise
    return await future


async def _stream_response_body(
    client: httpx.AsyncClient,
    request_url: httpx.URL | str,
    *,
    url: str,
    headers: dict[str, str],
    extensions: dict[str, str] | None,
    deadline: float,
    total_timeout_s: float,
) -> tuple[bytes, str]:
    """Send the request, check the response and read the body before the deadline.

    Returns:
        (body, encoding)
    """
    async with client.stream(
        "GET", request_url, headers=headers, extensions=extensions
    ) as response:
        # Redirects could lead to an internal address.
        if response.is_redirect or response.status_code in (301, 302, 303, 307, 308):
            raise URLFetchError(
                f"Redirects are not followed. Got HTTP {response.status_code} from '{url}'.",
                code="redirect_blocked",
            )

        if response.status_code < 200 or response.status_code >= 300:
            raise URLFetchError(
                f"HTTP {response.status_code} from '{url}'.",
                code="http_error",
            )

        # A compressed response could expand beyond the size limit.
        content_encoding = response.headers.get("content-encoding", "identity").strip().lower()
        if content_encoding != "identity":
            raise URLFetchError(
                f"Content-Encoding '{content_encoding}' is not allowed.",
                code="content_encoding_not_allowed",
            )

        content_type = response.headers.get("content-type", "")
        # Remove parameters such as "charset=utf-8".
        ct_base = content_type.split(";")[0].strip().lower()
        if not any(ct_base.startswith(p) for p in _ALLOWED_CONTENT_TYPE_PREFIXES):
            raise URLFetchError(
                f"Content-Type '{ct_base}' is not in the allowlist "
                f"({', '.join(_ALLOWED_CONTENT_TYPE_PREFIXES)}). "
                "Only text and structured-data content types are accepted.",
                code="content_type_not_allowed",
            )

        content_length_header = response.headers.get("content-length")
        if content_length_header is not None:
            try:
                declared_size = int(content_length_header)
                if declared_size > _MAX_BYTES:
                    raise URLFetchError(
                        f"Response Content-Length {declared_size:,} bytes exceeds "
                        f"the {_MAX_BYTES // (1024 * 1024)} MB limit.",
                        code="too_large",
                    )
            except ValueError:
                pass  # The size of the body is checked below.

        # aiter_raw() does not decompress the data, so the limit applies to the received bytes.
        # A response of httpx.MockTransport can already contain the whole body.
        if response.is_stream_consumed and hasattr(response, "_content"):
            raw_content = response._content
            if len(raw_content) > _MAX_BYTES:
                raise URLFetchError(
                    f"Response body exceeds the {_MAX_BYTES // (1024 * 1024)} MB limit.",
                    code="too_large",
                )
            body_bytes = raw_content
        else:
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_raw():
                if time.monotonic() > deadline:
                    raise URLFetchError(
                        f"Request to '{url}' exceeded the total time limit of {total_timeout_s}s.",
                        code="timeout",
                    )
                total += len(chunk)
                if total > _MAX_BYTES:
                    raise URLFetchError(
                        f"Response body exceeds the {_MAX_BYTES // (1024 * 1024)} MB limit.",
                        code="too_large",
                    )
                chunks.append(chunk)
            body_bytes = b"".join(chunks)
        return body_bytes, response.charset_encoding or _declared_encoding(body_bytes, ct_base)


def _declared_encoding(body: bytes, content_type: str) -> str:
    """Return the encoding that an HTML or XML document names at its beginning, or UTF-8."""
    start = body[:1024]
    match = None
    if content_type.endswith("html"):
        match = _HTML_CHARSET_RE.search(start)
    elif content_type.endswith("xml"):
        match = _XML_ENCODING_RE.match(start)
    encoding = match.group(1).decode("ascii").lower() if match else "utf-8"
    # The name was found as ASCII text, so the document cannot use UTF-16 or UTF-32.
    return "utf-8" if encoding.startswith(("utf-16", "utf-32")) else encoding


async def _download(
    client: httpx.AsyncClient,
    requests: list[tuple[httpx.URL | str, dict[str, str], dict[str, str] | None]],
    **options: Any,
) -> tuple[bytes, str]:
    """Send the first of the requests whose address accepts a connection."""
    for request_url, headers, extensions in requests[:-1]:
        try:
            return await _stream_response_body(
                client, request_url, headers=headers, extensions=extensions, **options
            )
        except (httpx.ConnectError, httpx.ConnectTimeout):
            pass  # The next request uses another address of the host.
    request_url, headers, extensions = requests[-1]
    return await _stream_response_body(
        client, request_url, headers=headers, extensions=extensions, **options
    )


# --- Download ---


async def fetch_url(
    url: str,
    *,
    timeout_s: float | None = None,
    _transport: httpx.AsyncBaseTransport | None = None,
    _skip_dns: bool | None = None,
) -> str:
    """Download a URL and return the body as text.

    Args:
        url: HTTPS URL to download.
        timeout_s: Time limit in seconds for the whole request, including DNS lookups.
        _transport: httpx transport for tests. It also disables the DNS lookups and the use of the
            checked address, unless ``_skip_dns`` is ``False``.
        _skip_dns: Whether tests disable the DNS lookups (default: if ``_transport`` is set).

    Returns:
        Body of the response. Its encoding comes from the Content-Type header, or else from the
        beginning of an HTML or XML document. The default is UTF-8.

    Raises:
        URLFetchError: If the URL is not allowed or the download fails.
    """
    total_timeout_s = _FETCH_TOTAL_TIMEOUT_S if timeout_s is None else float(timeout_s)
    deadline = time.monotonic() + total_timeout_s
    task = asyncio.create_task(_fetch_url(url, total_timeout_s, deadline, _transport, _skip_dns))
    # asyncio.wait_for can lose a cancellation by the caller on Python 3.10.
    try:
        done, _ = await asyncio.wait({task}, timeout=total_timeout_s)
        if not done:
            raise URLFetchError(
                f"Request to '{url}' exceeded the total time limit of {total_timeout_s}s.",
                code="timeout",
            )
        return await task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _fetch_url(
    url: str,
    total_timeout_s: float,
    deadline: float,
    _transport: httpx.AsyncBaseTransport | None,
    _skip_dns: bool | None,
) -> str:
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if (parsed.scheme or "").lower() != "https":
        raise URLFetchError(
            f"Only https:// URLs are allowed. Got scheme '{parsed.scheme}'.",
            code="scheme_not_allowed",
        )

    if parsed.username is not None or parsed.password is not None:
        raise URLFetchError(
            "URLs must not contain userinfo (username or password).",
            code="invalid_url",
        )

    if parsed.fragment:
        raise URLFetchError(
            "URLs must not contain fragments.",
            code="invalid_url",
        )

    host = parsed.hostname or ""
    if not host:
        raise URLFetchError(
            "The URL has no hostname.",
            code="invalid_url",
        )

    if _is_blocked_hostname(host):
        raise URLFetchError(
            f"Host '{host}' is a blocked metadata or internal-network hostname. "
            "Fetching from this host is not allowed.",
            code="blocked_hostname",
        )

    skip_dns = _skip_dns if _skip_dns is not None else (_transport is not None)
    first_ips: set[str] | None = None
    if not skip_dns:
        # Each lookup has its own time limit within the limit of the whole request.
        try:
            first_ips = await asyncio.wait_for(
                _run_dns(_resolve_and_check_host, host),
                timeout=_DNS_RESOLVE_TIMEOUT_S,
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise URLFetchError(
                f"DNS resolution for host '{host}' timed out after {_DNS_RESOLVE_TIMEOUT_S}s.",
                code="timeout",
            ) from exc

    client_kwargs: dict = {
        "follow_redirects": False,
        "timeout": _TIMEOUT,
        "trust_env": False,  # A proxy from the environment would resolve the host itself.
    }
    if _transport is not None:
        client_kwargs["transport"] = _transport

    async with httpx.AsyncClient(**client_kwargs) as client:
        requests: list[tuple[httpx.URL | str, dict[str, str], dict[str, str] | None]] = []
        base_headers = {"Accept-Encoding": "identity"}
        if not skip_dns and first_ips is not None:
            # Check the addresses again shortly before the connection.
            try:
                await asyncio.wait_for(
                    _run_dns(_check_dns_rebinding, host, first_ips),
                    timeout=_DNS_RESOLVE_TIMEOUT_S,
                )
            except (TimeoutError, asyncio.TimeoutError) as exc:
                raise URLFetchError(
                    f"DNS rebinding check for host '{host}' timed out after {_DNS_RESOLVE_TIMEOUT_S}s.",
                    code="timeout",
                ) from exc
            for ip in _connection_order(first_ips):
                request_url, pinned_headers, extensions = _pin_request(url, host, {ip})
                requests.append(
                    (request_url, {**base_headers, **(pinned_headers or {})}, extensions)
                )
        else:
            requests.append((url, base_headers, None))

        try:
            body_bytes, encoding = await _download(
                client, requests, url=url, deadline=deadline, total_timeout_s=total_timeout_s
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise URLFetchError(
                f"Request to '{url}' exceeded the total time limit of {total_timeout_s}s.",
                code="timeout",
            ) from exc
        except httpx.TimeoutException as exc:
            raise URLFetchError(
                f"Request to '{url}' timed out: {exc}",
                code="timeout",
            ) from exc
        except httpx.RequestError as exc:
            raise URLFetchError(
                f"Network error fetching '{url}': {exc}",
                code="network_error",
            ) from exc

    try:
        text = body_bytes.decode(encoding)
    except (UnicodeError, LookupError):
        text = body_bytes.decode("utf-8", errors="replace")
    return text.removeprefix("\ufeff")  # The byte order mark is not part of the text.
