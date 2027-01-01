"""Size limit and https requirement of ``fetch_url``."""

import pytest
import httpx

from src.url_fetcher import URLFetchError, fetch_url


def _make_transport(
    *,
    status_code: int = 200,
    body: bytes = b"hello world",
    content_type: str = "text/plain; charset=utf-8",
    content_length: str | None = None,
    location: str | None = None,
) -> httpx.MockTransport:
    headers = {"content-type": content_type}
    if content_length is not None:
        headers["content-length"] = content_length
    if location is not None:
        headers["location"] = location

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=status_code,
            headers=headers,
            content=body,
        )

    return httpx.MockTransport(handler)


class TestSizeCap:
    """Responses above 10 MB raise URLFetchError(code='too_large')."""

    @pytest.mark.asyncio
    async def test_content_length_1_byte_over_cap_raises(self):
        """The limit is exactly 10 MB."""
        ten_mb_plus_one = 10 * 1024 * 1024 + 1
        transport = _make_transport(
            content_length=str(ten_mb_plus_one),
            body=b"x",
        )
        with pytest.raises(URLFetchError) as exc_info:
            await fetch_url("https://example.com/big.bin", _transport=transport)
        assert exc_info.value.code == "too_large"

    @pytest.mark.asyncio
    async def test_content_length_100_mb_raises(self):
        hundred_mb = 100 * 1024 * 1024
        transport = _make_transport(
            content_length=str(hundred_mb),
            body=b"x",
        )
        with pytest.raises(URLFetchError) as exc_info:
            await fetch_url("https://example.com/huge.bin", _transport=transport)
        assert exc_info.value.code == "too_large"

    @pytest.mark.asyncio
    async def test_body_streaming_over_10_mb_raises(self):
        big_body = b"y" * (10 * 1024 * 1024 + 1)
        transport = _make_transport(body=big_body)
        with pytest.raises(URLFetchError) as exc_info:
            await fetch_url("https://example.com/stream.txt", _transport=transport)
        assert exc_info.value.code == "too_large"

    @pytest.mark.asyncio
    async def test_exact_10_mb_body_is_allowed(self):
        exact_body = b"z" * (10 * 1024 * 1024)
        transport = _make_transport(body=exact_body)
        result = await fetch_url("https://example.com/exact.txt", _transport=transport)
        assert len(result) == 10 * 1024 * 1024

    @pytest.mark.asyncio
    async def test_large_response_raises(self):
        """A response above 10 MB raises instead of being cut off."""
        ten_mb_plus_one = 10 * 1024 * 1024 + 1
        transport = _make_transport(
            content_length=str(ten_mb_plus_one),
            body=b"x" * min(ten_mb_plus_one, 64),  # the header is checked first
        )
        with pytest.raises(URLFetchError) as exc_info:
            await fetch_url("https://example.com/large_fence.txt", _transport=transport)
        assert exc_info.value.code == "too_large"

    @pytest.mark.asyncio
    async def test_size_cap_code_is_exactly_too_large(self):
        big_body = b"a" * (10 * 1024 * 1024 + 512)
        transport = _make_transport(body=big_body)
        exc = None
        try:
            await fetch_url("https://example.com/body_size.txt", _transport=transport)
        except URLFetchError as e:
            exc = e
        assert exc is not None, "Expected URLFetchError to be raised"
        assert exc.code == "too_large", f"Expected code='too_large', got {exc.code!r}"


class TestScheme:
    """Only https URLs are fetched."""

    @pytest.mark.asyncio
    async def test_http_scheme_is_blocked(self):
        transport = _make_transport()
        with pytest.raises(URLFetchError) as exc_info:
            await fetch_url("http://example.com/insecure.txt", _transport=transport)
        assert exc_info.value.code == "scheme_not_allowed"
