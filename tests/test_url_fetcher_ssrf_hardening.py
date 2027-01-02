"""Protection of the URL fetcher against SSRF: special addresses, DNS changes and internal names.

- IPv4 addresses mapped to IPv6, such as ::ffff:127.0.0.1, are treated as IPv4 addresses.
- A DNS answer that changes between the check and the connection is detected.
- Metadata host names and names below .internal are blocked.

DNS answers are replaced, so no connection is made.
"""

import socket
from unittest.mock import patch

import httpx
import pytest

from src.url_fetcher import (
    URLFetchError,
    _is_blocked_hostname,
    _is_private_ip,
    _normalize_ip_address,
    fetch_url,
)


def _make_transport(
    *,
    status_code: int = 200,
    body: bytes = b"hello world",
    content_type: str = "text/plain; charset=utf-8",
) -> httpx.MockTransport:
    headers = {"content-type": content_type}
    return httpx.MockTransport(
        handler=lambda req: httpx.Response(status_code, headers=headers, content=body)
    )


def _fake_getaddrinfo_for(ip: str):
    """Return a replacement for ``getaddrinfo`` that always returns the given address."""

    def _impl(host, port, *args, **kwargs):
        family = socket.AF_INET if ":" not in ip else socket.AF_INET6
        return [(family, socket.SOCK_STREAM, 0, "", (ip, 0))]

    return _impl


class TestIPv4MappedIPv6Normalisation:
    """Private IPv4 addresses mapped to IPv6 are detected."""

    def test_normalize_ipv4_mapped_loopback(self):
        ip = _normalize_ip_address("::ffff:127.0.0.1")
        assert str(ip) == "127.0.0.1"
        assert ip.is_loopback

    def test_normalize_ipv4_mapped_private_rfc1918(self):
        ip = _normalize_ip_address("::ffff:192.168.1.1")
        assert str(ip) == "192.168.1.1"
        assert ip.is_private

    def test_is_private_ip_rejects_ipv4_mapped_loopback(self):
        assert _is_private_ip("::ffff:127.0.0.1") is True

    def test_is_private_ip_rejects_ipv4_mapped_rfc1918(self):
        assert _is_private_ip("::ffff:10.0.0.1") is True

    def test_normalize_pure_ipv6_unchanged(self):
        """Only mapped addresses are converted to IPv4."""
        ip = _normalize_ip_address("2001:db8::1")
        assert ip.version == 6

    @pytest.mark.asyncio
    async def test_fetch_url_rejects_when_dns_resolves_to_ipv4_mapped_loopback(self):
        with patch("src.url_fetcher.socket.getaddrinfo") as mock_gai:
            mock_gai.return_value = [
                (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::ffff:127.0.0.1", 0))
            ]
            with pytest.raises(URLFetchError) as exc_info:
                await fetch_url("https://example.com/data.txt")
        assert exc_info.value.code == "private_ip"


class TestDNSRebindingDetection:
    """The addresses of a host must be the same before the check and before the connection."""

    @pytest.mark.asyncio
    async def test_fetch_url_raises_on_dns_rebinding(self):
        """The second DNS answer contains a private address."""
        call_count = 0

        def _alternating_gai(host, port, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]
            else:
                return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 0))]

        with patch("src.url_fetcher.socket.getaddrinfo", side_effect=_alternating_gai):
            with pytest.raises(URLFetchError) as exc_info:
                await fetch_url("https://example.com/data.txt")

        assert exc_info.value.code in ("private_ip", "dns_rebinding")

    @pytest.mark.asyncio
    async def test_fetch_url_raises_on_ip_set_change_even_if_both_public(self):
        call_count = 0

        def _changing_gai(host, port, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            ip = "93.184.216.34" if call_count == 1 else "1.1.1.1"
            return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 0))]

        with patch("src.url_fetcher.socket.getaddrinfo", side_effect=_changing_gai):
            with pytest.raises(URLFetchError) as exc_info:
                await fetch_url("https://example.com/data.txt")

        assert exc_info.value.code == "dns_rebinding"

    @pytest.mark.asyncio
    async def test_fetch_url_succeeds_when_ip_set_stable(self):
        stable_ip = "93.184.216.34"

        with patch(
            "src.url_fetcher.socket.getaddrinfo",
            side_effect=_fake_getaddrinfo_for(stable_ip),
        ):
            transport = _make_transport()
            result = await fetch_url("https://example.com/data.txt", _transport=transport)

        assert result == "hello world"


class TestBlockedHostnamePreCheck:
    """Names of metadata services are blocked before the name is resolved."""

    def test_is_blocked_hostname_aws_imds(self):
        assert _is_blocked_hostname("169.254.169.254") is True

    def test_is_blocked_hostname_nip_io_bypass(self):
        assert _is_blocked_hostname("169.254.169.254.nip.io") is True

    def test_is_blocked_hostname_gcp_metadata(self):
        assert _is_blocked_hostname("metadata.google.internal") is True

    def test_is_blocked_hostname_aws_metadata(self):
        assert _is_blocked_hostname("metadata.aws.internal") is True

    def test_is_blocked_hostname_bare_metadata(self):
        assert _is_blocked_hostname("metadata") is True

    def test_is_blocked_hostname_case_insensitive(self):
        assert _is_blocked_hostname("Metadata.Google.Internal") is True

    def test_is_blocked_hostname_public_not_blocked(self):
        assert _is_blocked_hostname("example.com") is False

    @pytest.mark.asyncio
    async def test_fetch_url_raises_before_dns_for_aws_imds(self):
        """The address is blocked as a host name, without a DNS request."""
        with patch("src.url_fetcher.socket.getaddrinfo") as mock_gai:
            with pytest.raises(URLFetchError) as exc_info:
                await fetch_url("https://169.254.169.254/latest/meta-data/")
        mock_gai.assert_not_called()
        assert exc_info.value.code == "blocked_hostname"

    @pytest.mark.asyncio
    async def test_fetch_url_raises_for_gcp_metadata_hostname(self):
        """The name is blocked without a DNS request."""
        with patch("src.url_fetcher.socket.getaddrinfo") as mock_gai:
            with pytest.raises(URLFetchError) as exc_info:
                await fetch_url("https://metadata.google.internal/computeMetadata/v1/")
        mock_gai.assert_not_called()
        assert exc_info.value.code == "blocked_hostname"


class TestInternalTLDBlock:
    """Names below .internal belong to private networks and are blocked."""

    def test_is_blocked_hostname_fly_internal(self):
        assert _is_blocked_hostname("my-app.internal") is True

    def test_is_blocked_hostname_deep_internal(self):
        assert _is_blocked_hostname("db.cluster.production.internal") is True

    def test_is_blocked_hostname_bare_internal(self):
        assert _is_blocked_hostname("internal") is True

    @pytest.mark.asyncio
    async def test_fetch_url_raises_for_fly_internal_hostname(self):
        """The name is blocked without a DNS request."""
        with patch("src.url_fetcher.socket.getaddrinfo") as mock_gai:
            with pytest.raises(URLFetchError) as exc_info:
                await fetch_url("https://my-app.internal/api/v1/data")
        mock_gai.assert_not_called()
        assert exc_info.value.code == "blocked_hostname"
