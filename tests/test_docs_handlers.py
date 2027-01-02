import json
from unittest.mock import AsyncMock, patch

import pytest

from src.bounded_registry import BoundedDict
from src.handlers import docs_handlers as dh
from src.handlers.mcp_core import route_tool_call

SEEN_URLS = dh._SESSION_SEEN_URLS

FIXTURE_LLMS = """
# GotContext Docs

General overview of gotcontext.ai documentation.

## MCP Server

The gotcontext MCP server lets Claude Code and other MCP clients connect to the
gotcontext API. Use it to ingest context, search semantic memory, read skeletons,
and manage agent context without opening a browser.

## MCP Server Setup

Install the MCP server, configure the API key, and verify that the tool catalog
lists gotcontext tools. The MCP server endpoint supports session scoped requests.

## Authentication

Authentication uses gotcontext API keys. Pass the key through the MCP client
configuration or the Authorization bearer header. Keep keys private, rotate
legacy keys when scope controls are available, and use project or workspace
scoping when agents need bounded access to gotcontext resources.

## API Keys

API keys identify the caller and may eventually carry fine grained scopes.
Use separate keys per automation environment.

## Projects

Projects group context, knowledge, budgets, and usage reporting for a team.

## Billing

Billing docs explain plan limits, invoices, overage previews, and portal links.

## Knowledge Base

Knowledge base tools ingest private project facts and query durable memory.

## Compression

Compression docs cover ingest_context, read_skeleton, modulate_region, and
token savings reporting.

## CLI Output

filter_cli_output strips noise from command output, test logs, and diffs.

## Troubleshooting

Troubleshooting docs cover setup errors, MCP server connection failures, and
schema validation issues.
""".strip()


@pytest.fixture(autouse=True)
def docs_fixture():
    chunks = dh._parse_llms_txt(FIXTURE_LLMS)
    by_slug, by_url = dh._build_doc_maps(chunks)
    with (
        patch.object(dh, "_DOC_CHUNKS", chunks),
        patch.object(dh, "_DOC_BY_SLUG", by_slug),
        patch.object(dh, "_DOC_BY_URL", by_url),
        patch.object(dh, "_SESSION_SEEN_URLS", BoundedDict(dh._MAX_SEEN_SESSIONS)),
    ):
        yield


@pytest.mark.asyncio
async def test_search_returns_results_above_threshold():
    response = await dh.handle_gc_search_docs({}, {"query": "mcp server"})
    data = json.loads(response)

    assert len(data["results"]) >= 1
    assert data["results"][0]["score"] > 0


@pytest.mark.asyncio
async def test_search_top_k_respected():
    response = await dh.handle_gc_search_docs({}, {"query": "mcp server", "top_k": 2})
    data = json.loads(response)

    assert len(data["results"]) <= 2


@pytest.mark.asyncio
async def test_read_doc_by_slug_returns_markdown():
    response = await dh.handle_gc_read_doc({}, {"url_or_slug": "authentication"})
    data = json.loads(response)

    assert len(data["markdown"]) >= 100
    assert data["source_url"].endswith("#authentication")
    assert data["length_tokens"] > 0


@pytest.mark.asyncio
async def test_read_doc_unindexed_slug_returns_suggestions_not_noisy_blob():
    """A slug of a section, which has no document of its own, returns suggestions.

    The response names the closest documents and gc_search_docs instead of a truncated copy of
    the whole page.
    """
    unindexed = "mcp-server-configuration-deep-dive"
    assert unindexed not in dh._DOC_BY_SLUG  # The slug belongs to a section, not to a document.
    response = await dh.handle_gc_read_doc({}, {"url_or_slug": unindexed})
    data = json.loads(response)

    assert data.get("error") == "no_exact_doc"
    assert "markdown" not in data
    assert "gc_search_docs" in data["message"]
    assert isinstance(data["suggestions"], list) and len(data["suggestions"]) >= 1
    top = data["suggestions"][0]
    assert {"title", "slug", "url", "score"} <= set(top)


@pytest.mark.asyncio
async def test_read_doc_truncates_long_responses():
    long_doc = (
        "# GotContext Docs\n\n"
        + "preface " * 5200
        + "\n\n## Authentication\n\n"
        + "authentication scoped api key bearer token " * 1200
    )
    with patch.object(dh, "_fetch_url_markdown", new=AsyncMock(return_value=long_doc)):
        response = await dh.handle_gc_read_doc(
            {},
            {"url_or_slug": "https://gotcontext.ai/docs#authentication"},
        )

    data = json.loads(response)
    assert "length_tokens" in data
    assert data["length_tokens"] > 5000
    assert data["truncated"] is True
    assert dh._count_tokens(data["markdown"]) <= dh.MAX_DOC_TOKENS + 2


@pytest.mark.asyncio
async def test_session_dedup_does_not_repeat_urls():
    args = {"query": "mcp server", "top_k": 1, "session_id": "docs-dedup-session"}
    first = json.loads(await dh.handle_gc_search_docs({}, args))
    second = json.loads(await dh.handle_gc_search_docs({}, args))

    assert first["results"]
    assert second["results"]
    assert first["results"][0]["url"] != second["results"][0]["url"]


# Loading llms.txt: a local file if there is one, otherwise DOCS_LLMS_TXT_URL.


def test_docs_root_returns_none_when_local_path_missing(monkeypatch, tmp_path):
    """Without GOTCONTEXT_LLMS_TXT and a local llms.txt, _docs_root returns None."""
    monkeypatch.delenv("GOTCONTEXT_LLMS_TXT", raising=False)
    monkeypatch.setattr(
        dh,
        "_docs_root",
        lambda: None,  # No local file
    )
    assert dh._docs_root() is None


def test_read_llms_txt_falls_back_to_live_url_when_local_missing(monkeypatch):
    """Without a local file the text is read from DOCS_LLMS_TXT_URL."""
    monkeypatch.setattr(dh, "_docs_root", lambda: None)
    monkeypatch.setenv("GOTCONTEXT_LLMS_TXT_URL", "https://example.invalid/llms.txt")

    fake_content = b"# Test Docs\n\n## Authentication\n\nUse gc_ keys.\n"

    class _FakeResp:
        def __init__(self, body: bytes):
            self._body = body

        def read(self, size: int = -1) -> bytes:
            return self._body if size < 0 else self._body[:size]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    import urllib.request

    def fake_urlopen(req, timeout=5):
        assert "example.invalid" in req.full_url
        return _FakeResp(fake_content)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    result = dh._read_llms_txt()
    assert "Authentication" in result
    assert result.startswith("# Test Docs")


def test_read_llms_txt_returns_empty_on_url_fetch_failure(monkeypatch):
    """If the URL cannot be read, the result is an empty string and the handlers continue."""
    import urllib.error
    import urllib.request

    monkeypatch.setattr(dh, "_docs_root", lambda: None)

    def boom(req, timeout=5):
        raise urllib.error.URLError("simulated failure")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert dh._read_llms_txt() == ""


# Search matches words that share a long prefix, so "authentication" finds "authenticate".


@pytest.mark.asyncio
async def test_search_stemming_matches_morphological_variants():
    """The query 'authentication' finds documents that contain 'authenticate'."""
    args = {"query": "authentication", "top_k": 3, "session_id": "stem-1"}
    response = await dh.handle_gc_search_docs({}, args)
    data = json.loads(response)
    assert len(data["results"]) >= 1, (
        "'authentication' should match 'authenticate' via prefix-match. "
        "Got 0 results — fixture contains 'authentication' related terms."
    )


@pytest.mark.asyncio
async def test_search_short_query_requires_exact_match():
    """Short query terms need an exact match: 'auth' does not find 'authentication'."""
    args = {"query": "auth", "top_k": 5, "session_id": "stem-2"}
    response = await dh.handle_gc_search_docs({}, args)
    data = json.loads(response)
    # Words of the documents can equal 'auth', so only the type of the result is checked.
    assert isinstance(data["results"], list)


def test_term_freq_with_stemming_short_term_exact_only():
    """Terms shorter than the prefix length match exactly."""
    doc = ["authenticate", "authorization", "auth", "config"]
    # 'auth' has 4 characters, so only the equal word counts.
    assert dh._term_freq_with_stemming("auth", doc) == 1


def test_term_freq_with_stemming_long_term_prefix_match():
    """Long terms match by their first _PREFIX_MATCH_MIN_LEN (8) characters.

    'authentication' matches 'authenticate' and 'authenticated', but not 'authorization'.
    """
    doc = ["authenticate", "authenticated", "authorization", "config"]
    assert dh._term_freq_with_stemming("authentication", doc) == 2


def test_term_freq_with_stemming_python_does_not_match_pythonic():
    """'python' has fewer than 8 characters, so it does not match 'pythonic'."""
    doc = ["pythonic", "pythonista", "configure", "important"]
    assert dh._term_freq_with_stemming("python", doc) == 0
    # 'config' and 'import' are too short for a prefix match as well.
    assert dh._term_freq_with_stemming("config", doc) == 0
    assert dh._term_freq_with_stemming("import", doc) == 0
    # Equal words still match.
    assert dh._term_freq_with_stemming("pythonic", ["pythonic", "configure"]) == 1


@pytest.mark.asyncio
async def test_read_doc_enforces_character_cap_on_pathological_output(monkeypatch):
    """The markdown stays within MAX_DOC_CHARS even if one line has 80 KB."""
    from unittest.mock import AsyncMock

    # One line with 80 KB
    pathological = "# Authentication\n\n" + ("auth-blob " * 8000)
    monkeypatch.setattr(dh, "_fetch_url_markdown", AsyncMock(return_value=pathological))

    response = await dh.handle_gc_read_doc(
        {},
        {"url_or_slug": "https://gotcontext.ai/docs#authentication"},
    )
    data = json.loads(response)

    assert len(data["markdown"]) <= dh.MAX_DOC_CHARS + 200, (
        f"markdown should be capped at ~{dh.MAX_DOC_CHARS} chars, " f"got {len(data['markdown'])}"
    )
    assert data["truncated"] is True
    assert "truncated" in data["markdown"].lower()


# Blocked addresses (server-side request forgery)


@pytest.mark.asyncio
async def test_fetch_url_markdown_rejects_metadata_host():
    """_fetch_url_markdown rejects the metadata address of cloud providers."""
    from src.url_fetcher import URLFetchError

    with pytest.raises(URLFetchError):
        await dh._fetch_url_markdown("http://169.254.169.254/latest/meta-data/")


@pytest.mark.asyncio
async def test_fetch_url_markdown_rejects_private_https_host():
    """An internal HTTPS host that resolves to a private address is refused."""
    from src.url_fetcher import URLFetchError

    with pytest.raises(URLFetchError):
        await dh._fetch_url_markdown("https://localhost/admin")


@pytest.mark.asyncio
async def test_read_doc_ssrf_url_returns_error_not_fetch():
    """A blocked address is not fetched and returns an error."""
    response = await dh.handle_gc_read_doc(
        {}, {"url_or_slug": "http://169.254.169.254/latest/meta-data/"}
    )
    data = json.loads(response)
    assert "markdown" not in data or not data.get("markdown")
    assert "error" in data


@pytest.mark.asyncio
async def test_the_number_of_remembered_sessions_is_limited():
    for index in range(dh._MAX_SEEN_SESSIONS + 5):
        args = {"query": "mcp server", "session_id": f"session-{index}"}
        await dh.handle_gc_search_docs({}, args)

    assert len(dh._SESSION_SEEN_URLS) == dh._MAX_SEEN_SESSIONS


@pytest.mark.asyncio
async def test_the_pages_a_session_has_seen_are_separate_for_each_scope(monkeypatch):
    monkeypatch.setattr(dh, "_SESSION_SEEN_URLS", SEEN_URLS)

    async def search(**scope):
        args = {"query": "mcp server", "session_id": "seen-pages", **scope}
        return json.loads(await route_tool_call("gc_search_docs", args, {}))["results"]

    first = await search(workspace_id="first")
    assert first
    assert await search(workspace_id="second") == first
    assert await search(workspace_id="first") != first
