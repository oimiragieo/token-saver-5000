"""Protection against SSRF, allowed content types, size limit and errors of the URL fetcher."""

import socket

import pytest
import httpx

from src.url_fetcher import URLFetchError, _resolve_host, fetch_url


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


@pytest.mark.asyncio
async def test_fetch_url_happy_path_returns_decoded_text():
    transport = _make_transport(body=b"Hello, world!", content_type="text/plain")
    result = await fetch_url("https://example.com/doc.txt", _transport=transport)
    assert result == "Hello, world!"


@pytest.mark.asyncio
async def test_fetch_url_returns_json_content():
    transport = _make_transport(body=b'{"key": "value"}', content_type="application/json")
    result = await fetch_url("https://example.com/data.json", _transport=transport)
    assert result == '{"key": "value"}'


@pytest.mark.asyncio
async def test_http_scheme_rejected():
    """The URL is rejected before a connection is made."""
    transport = _make_transport()
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("http://example.com/doc.txt", _transport=transport)
    assert exc_info.value.code == "scheme_not_allowed"
    assert "https" in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_ftp_scheme_rejected():
    transport = _make_transport()
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("ftp://example.com/file.txt", _transport=transport)
    assert exc_info.value.code == "scheme_not_allowed"


@pytest.mark.asyncio
async def test_no_hostname_rejected():
    transport = _make_transport()
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https:///path/only", _transport=transport)
    assert exc_info.value.code == "invalid_url"


@pytest.mark.asyncio
async def test_301_redirect_rejected():
    transport = _make_transport(status_code=301, location="https://example.com/new", body=b"")
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/old", _transport=transport)
    assert exc_info.value.code == "redirect_blocked"


@pytest.mark.asyncio
async def test_302_redirect_rejected():
    transport = _make_transport(status_code=302, location="https://example.com/new", body=b"")
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/old", _transport=transport)
    assert exc_info.value.code == "redirect_blocked"


@pytest.mark.asyncio
async def test_307_redirect_rejected():
    transport = _make_transport(status_code=307, location="https://example.com/new", body=b"")
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/old", _transport=transport)
    assert exc_info.value.code == "redirect_blocked"


@pytest.mark.asyncio
async def test_content_length_header_too_large():
    """A response with a size above 10 MB in its header is rejected before the download."""
    ten_mb_plus_one = 10 * 1024 * 1024 + 1
    transport = _make_transport(
        content_length=str(ten_mb_plus_one),
        # The header is checked first, so the body can be short.
        body=b"x",
    )
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/large.txt", _transport=transport)
    assert exc_info.value.code == "too_large"


@pytest.mark.asyncio
async def test_body_too_large_no_content_length():
    """The limit also applies without a Content-Length header."""
    big_body = b"x" * (10 * 1024 * 1024 + 1)
    transport = _make_transport(body=big_body)
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/big.txt", _transport=transport)
    assert exc_info.value.code == "too_large"


@pytest.mark.asyncio
async def test_exactly_10_mb_is_allowed():
    exact_body = b"x" * (10 * 1024 * 1024)
    transport = _make_transport(body=exact_body)
    result = await fetch_url("https://example.com/exact.txt", _transport=transport)
    assert len(result) == 10 * 1024 * 1024


@pytest.mark.asyncio
async def test_size_cap_aborts_stream_without_buffering_whole_body():
    """A body without Content-Length is not read beyond the limit."""
    chunk = b"x" * (1024 * 1024)  # 1 MB
    produced = {"bytes": 0}

    async def _body():
        # The complete body has 32 MB.
        for _ in range(32):
            produced["bytes"] += len(chunk)
            yield chunk

    def handler(request: httpx.Request) -> httpx.Response:
        # Without a content-length header, the size is only known while reading.
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/plain"},
            content=_body(),
        )

    transport = httpx.MockTransport(handler)
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/stream.txt", _transport=transport)
    assert exc_info.value.code == "too_large"
    # Reading stops at the limit of 10 MB.
    assert produced["bytes"] <= 12 * 1024 * 1024, (
        f"buffered {produced['bytes'] // (1024 * 1024)} MB before the cap fired — "
        "fetch_url must stream + abort at the cap, not read the whole body into memory"
    )


@pytest.mark.asyncio
async def test_binary_content_type_rejected():
    transport = _make_transport(content_type="application/octet-stream")
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/file.bin", _transport=transport)
    assert exc_info.value.code == "content_type_not_allowed"


@pytest.mark.asyncio
async def test_image_content_type_rejected():
    transport = _make_transport(content_type="image/png")
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/img.png", _transport=transport)
    assert exc_info.value.code == "content_type_not_allowed"


@pytest.mark.asyncio
async def test_text_html_allowed():
    """All text types are allowed."""
    transport = _make_transport(content_type="text/html; charset=utf-8")
    result = await fetch_url("https://example.com/page.html", _transport=transport)
    assert result == "hello world"


@pytest.mark.asyncio
async def test_application_xml_allowed():
    transport = _make_transport(content_type="application/xml", body=b"<root/>")
    result = await fetch_url("https://example.com/data.xml", _transport=transport)
    assert result == "<root/>"


@pytest.mark.asyncio
async def test_application_yaml_allowed():
    transport = _make_transport(content_type="application/yaml", body=b"key: value")
    result = await fetch_url("https://example.com/conf.yaml", _transport=transport)
    assert result == "key: value"


@pytest.mark.asyncio
async def test_application_x_yaml_allowed():
    transport = _make_transport(content_type="application/x-yaml", body=b"key: value")
    result = await fetch_url("https://example.com/conf.yml", _transport=transport)
    assert result == "key: value"


@pytest.mark.asyncio
async def test_non_2xx_status_raises_error():
    """A response with a 4xx status raises an error."""
    transport = _make_transport(status_code=404, body=b"not found")
    with pytest.raises(URLFetchError):
        await fetch_url("https://example.com/missing.txt", _transport=transport)


@pytest.mark.asyncio
async def test_server_error_raises_error():
    """A response with a 5xx status raises an error."""
    transport = _make_transport(status_code=500, body=b"oops")
    with pytest.raises(URLFetchError):
        await fetch_url("https://example.com/broken.txt", _transport=transport)


@pytest.mark.asyncio
async def test_urlfetcherror_has_code_attribute():
    transport = _make_transport(content_type="image/jpeg")
    try:
        await fetch_url("https://example.com/photo.jpg", _transport=transport)
        pytest.fail("Expected URLFetchError")
    except URLFetchError as exc:
        assert hasattr(exc, "code")
        assert exc.code == "content_type_not_allowed"


def test_urlfetcherror_construction():
    err = URLFetchError("test message", code="scheme_not_allowed")
    assert str(err) == "test message"
    assert err.code == "scheme_not_allowed"


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", [None, "identity", " \tIdEnTiTy\t "])
@pytest.mark.parametrize("skip_dns", [False, True])
async def test_identity_encoding_controls_keep_request_pinning(monkeypatch, encoding, skip_dns):
    monkeypatch.setattr("src.url_fetcher._resolve_and_check_host", lambda host: {"8.8.8.8"})
    monkeypatch.setattr("src.url_fetcher._check_dns_rebinding", lambda host, ips: None)
    produced = []

    async def body():
        produced.append(b"plain text")
        yield produced[-1]

    def respond(request):
        assert request.headers["accept-encoding"] == "identity"
        assert request.headers["host"] == "example.com:8443"
        assert request.url.host == ("example.com" if skip_dns else "8.8.8.8")
        if not skip_dns:
            assert request.extensions["sni_hostname"] == "example.com"
        headers = {"content-type": "text/plain"}
        if encoding is not None:
            headers["cOnTeNt-EnCoDiNg"] = encoding
        return httpx.Response(200, headers=headers, content=body())

    result = await fetch_url(
        "https://example.com:8443/doc", _transport=httpx.MockTransport(respond), _skip_dns=skip_dns
    )
    assert result == "plain text"
    assert produced == [b"plain text"], "positive control must consume the response stream"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "encodings",
    [
        ["gzip"],
        [" \tGZiP\t "],
        ["deflate"],
        ["br"],
        [""],
        ["identity, gzip"],
        ["gzip, identity"],
        ["identity, identity"],
        ["identity", "gzip"],
    ],
)
async def test_encoded_response_rejected_before_iteration_or_decoder(monkeypatch, encodings):
    produced = []

    async def body():
        produced.append(True)
        yield b"unread"

    def decoder(response):
        pytest.fail("encoded response reached HTTPX decoder selection")

    monkeypatch.setattr(httpx.Response, "_get_content_decoder", decoder)
    headers = [("content-type", "text/plain")]
    headers.extend(("cOnTeNt-EnCoDiNg", value) for value in encodings)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, headers=headers, content=body())
    )
    with pytest.raises(URLFetchError) as error:
        await fetch_url("https://example.com/doc", _transport=transport)
    assert error.value.code == "content_encoding_not_allowed"
    assert "Content-Encoding" in str(error.value)
    assert produced == [], "no body iteration; consumption is proven by the identity control"


@pytest.mark.asyncio
async def test_gzip_expansion_rejected_before_decompression(monkeypatch):
    import gzip
    from httpx._decoders import GZipDecoder
    from src.url_fetcher import _MAX_BYTES

    expanded = b"x" * (_MAX_BYTES + 1024 * 1024)
    compressed = gzip.compress(expanded)
    assert len(compressed) < _MAX_BYTES < len(expanded)
    measured = {"wire_bytes": 0, "decoded_bytes": 0}
    original_decode = GZipDecoder.decode

    def decode(decoder, data):
        result = original_decode(decoder, data)
        measured["decoded_bytes"] += len(result)
        return result

    monkeypatch.setattr(GZipDecoder, "decode", decode)

    async def body():
        measured["wire_bytes"] += len(compressed)
        yield compressed

    headers = {"content-type": "text/plain", "content-encoding": "gzip"}
    headers["content-length"] = str(len(compressed))
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, headers=headers, content=body())
    )
    with pytest.raises(URLFetchError) as error:
        await fetch_url("https://example.com/expansion", _transport=transport)
    assert error.value.code == "content_encoding_not_allowed"
    assert measured == {"wire_bytes": 0, "decoded_bytes": 0}, measured


@pytest.mark.asyncio
async def test_an_http_error_is_not_reported_as_a_private_address():
    with pytest.raises(URLFetchError, match="HTTP 404") as exc_info:
        await fetch_url("https://example.com/x", _transport=_make_transport(status_code=404))
    assert exc_info.value.code == "http_error"


@pytest.mark.asyncio
async def test_a_failed_connection_is_not_reported_as_a_private_address():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/x", _transport=httpx.MockTransport(handler))
    assert exc_info.value.code == "network_error"


def test_an_unknown_host_is_not_reported_as_a_private_address(monkeypatch):
    def unknown(*args, **kwargs):
        raise socket.gaierror("Name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", unknown)
    with pytest.raises(URLFetchError) as exc_info:
        _resolve_host("nowhere.example")
    assert exc_info.value.code == "dns_error"


def _resolve_to(monkeypatch, *addresses):
    def getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_UNSPEC, socket.SOCK_STREAM, 0, "", (ip, 0)) for ip in addresses]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


@pytest.mark.asyncio
async def test_the_next_address_is_used_if_one_does_not_accept_a_connection(monkeypatch):
    _resolve_to(monkeypatch, "2600:9000:2000::1", "54.230.1.2", "54.230.1.1")
    tried = []

    def handler(request):
        tried.append(request.url.host)
        if len(tried) < 3:
            raise httpx.ConnectError("no route", request=request)
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")

    transport = httpx.MockTransport(handler)
    assert await fetch_url("https://x.com/", _transport=transport, _skip_dns=False) == "ok"
    assert tried == ["54.230.1.1", "54.230.1.2", "2600:9000:2000::1"]


@pytest.mark.asyncio
async def test_an_answer_of_the_first_address_is_final(monkeypatch):
    _resolve_to(monkeypatch, "54.230.1.2", "54.230.1.1")
    tried = []

    def handler(request):
        tried.append(request.url.host)
        return httpx.Response(503)

    transport = httpx.MockTransport(handler)
    with pytest.raises(URLFetchError, match="HTTP 503"):
        await fetch_url("https://x.com/", _transport=transport, _skip_dns=False)
    assert tried == ["54.230.1.1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content_type", "start", "encoding"),
    [
        ("text/html", '<meta charset="iso-8859-1">', "latin-1"),
        ("text/html", "<meta content='text/html; charset=windows-1252' http-equiv=x>", "cp1252"),
        ("application/xml", '<?xml version="1.0" encoding="ISO-8859-1"?>', "latin-1"),
        ("text/html; charset=utf-8", '<meta charset="iso-8859-1">', "utf-8"),
        ("text/html", '<meta charset="utf-16">', "utf-8"),
        ("text/html", '<meta charset="unknown">', "utf-8"),
        ("text/plain", '<meta charset="iso-8859-1">', "utf-8"),
        ("text/plain", "\ufeff", "utf-8"),
    ],
)
async def test_the_encoding_named_in_the_document_is_used(content_type, start, encoding):
    def handler(request):
        body = (start + "Gr\u00fc\u00dfe").encode(encoding)
        return httpx.Response(200, headers={"content-type": content_type}, content=body)

    text = await fetch_url("https://x.com/", _transport=httpx.MockTransport(handler))
    assert text == (start + "Gr\u00fc\u00dfe").removeprefix("\ufeff")
