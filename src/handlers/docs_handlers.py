"""MCP handlers that search and read the product documentation.

The documentation index is loaded on first use and kept in memory for ``_DOCS_CACHE_TTL_S`` seconds.
After a failure, the next attempt starts after ``_DOCS_RETRY_BACKOFF_S`` seconds. Importing this
module reads no file and sends no request.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import weakref
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urldefrag, urlparse

from ..account_registry import AccountMapping, group_scope
from ..bounded_registry import BoundedDict
from ..html_markdown import html_to_markdown

if TYPE_CHECKING:
    import asyncio

logger = logging.getLogger(__name__)

DOCS_BASE_URL = "https://gotcontext.ai/docs"
DOCS_LLMS_TXT_URL = "https://gotcontext.ai/llms.txt"
MAX_DOC_TOKENS = 5000
# Clients limit the size of a tool result. Very long words can pass the token limit.
MAX_DOC_CHARS = 20_000
_DOCS_CACHE_TTL_S = 3600.0
_DOCS_RETRY_BACKOFF_S = 60.0
_DOCS_FETCH_TIMEOUT_S = 5.0
_DOCS_MAX_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class DocChunk:
    title: str
    markdown: str
    slug: str
    url: str


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower())
    return slug.strip("-") or "docs"


def _tokenize(value: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", value.lower())


def _count_tokens(value: str) -> int:
    return len(re.findall(r"\S+", value))


def _trim_words(value: str, limit: int = 240) -> str:
    squashed = re.sub(r"\s+", " ", value).strip()
    if len(squashed) <= limit:
        return squashed
    return squashed[: limit - 3].rstrip() + "..."


def _docs_root() -> Path | None:
    """Return the index file named by ``GOTCONTEXT_LLMS_TXT``, if any."""
    configured = os.environ.get("GOTCONTEXT_LLMS_TXT")
    return Path(configured) if configured else None


def _read_bounded_bytes(stream: Any, max_bytes: int = _DOCS_MAX_BYTES) -> bytes:
    """Read at most ``max_bytes`` from a binary stream or urllib response."""
    raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        logger.warning("The documentation index is larger than %d bytes and was cut off", max_bytes)
        raw = raw[:max_bytes]
    return raw


def _read_llms_txt(max_bytes: int = _DOCS_MAX_BYTES) -> str:
    """Return the documentation index from the configured file, or else from its URL.

    Returns ``""`` on failure. The function blocks, so ``_ensure_docs_loaded`` calls it in a thread.

    Args:
        max_bytes: Maximum number of bytes to read. The rest is cut off
    """
    local = _docs_root()
    if local is not None:
        try:
            with local.open("rb") as fh:
                raw = _read_bounded_bytes(fh, max_bytes)
            return raw.decode("utf-8", errors="replace")
        except Exception as exc:
            logger.warning(
                "The file in GOTCONTEXT_LLMS_TXT cannot be read (%s). Using the URL instead", exc
            )

    import urllib.error
    import urllib.request

    url = os.environ.get("GOTCONTEXT_LLMS_TXT_URL", DOCS_LLMS_TXT_URL)
    if urlparse(url).scheme not in ("http", "https"):
        logger.warning("The URL of the documentation index is not an HTTP or HTTPS URL: %r", url)
        return ""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gotcontext-mcp-docs-handler/1.0"})
        with urllib.request.urlopen(req, timeout=_DOCS_FETCH_TIMEOUT_S) as resp:
            raw = _read_bounded_bytes(resp, max_bytes)
            content = raw.decode("utf-8", errors="replace")
            logger.info("Loaded the documentation index from %s (%d characters)", url, len(content))
            return content
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        logger.warning("Loading the documentation index from %s failed: %s", url, exc)
        return ""


def _extract_first_url(markdown: str, slug: str) -> str:
    match = re.search(r"https?://[^\s)\]>\"']+", markdown)
    if match:
        return match.group(0).rstrip(".,")
    return f"{DOCS_BASE_URL}#{slug}"


def _parse_llms_txt(content: str) -> list[DocChunk]:
    chunks: list[DocChunk] = []
    title = "GotContext documentation"
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer, title
        markdown = "\n".join(buffer).strip()
        if not markdown:
            return
        slug = _slugify(title)
        chunks.append(
            DocChunk(
                title=title,
                markdown=markdown,
                slug=slug,
                url=_extract_first_url(markdown, slug),
            )
        )
        buffer = []

    for raw_line in content.splitlines():
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", raw_line)
        if heading:
            flush()
            title = heading.group(2).strip()
        buffer.append(raw_line)
    flush()

    if not chunks and content.strip():
        slug = "docs"
        chunks.append(
            DocChunk(
                title="GotContext documentation",
                markdown=content.strip(),
                slug=slug,
                url=f"{DOCS_BASE_URL}#{slug}",
            )
        )
    return chunks


def _build_doc_maps(chunks: list[DocChunk]) -> tuple[dict[str, DocChunk], dict[str, DocChunk]]:
    by_slug: dict[str, DocChunk] = {}
    by_url: dict[str, DocChunk] = {}
    for chunk in chunks:
        by_slug.setdefault(chunk.slug, chunk)
        by_url.setdefault(chunk.url, chunk)
        parsed = urlparse(chunk.url)
        if parsed.fragment:
            by_slug.setdefault(parsed.fragment, chunk)
    return by_slug, by_url


def _idf(term: str, tokenized_docs: list[list[str]]) -> float:
    docs_with_term = sum(1 for doc in tokenized_docs if term in doc)
    return math.log(1 + (len(tokenized_docs) - docs_with_term + 0.5) / (docs_with_term + 0.5))


# Shorter query terms must match exactly. With a lower limit, "python" would match "pythonic".
# bm25_utils._BM25_PREFIX_MATCH_MIN_LEN has the same value.
_PREFIX_MATCH_MIN_LEN = 8


def _term_freq_with_stemming(term: str, doc: list[str]) -> int:
    """Count the words of ``doc`` that match ``term``.

    For a term of at least ``_PREFIX_MATCH_MIN_LEN`` characters, every word with the same first
    ``_PREFIX_MATCH_MIN_LEN`` characters counts, so "authentication" also matches "authenticate".
    Shorter terms match exactly.
    """
    exact = doc.count(term)
    if len(term) < _PREFIX_MATCH_MIN_LEN:
        return exact
    prefix = term[:_PREFIX_MATCH_MIN_LEN]
    return sum(1 for tok in doc if tok == term or tok.startswith(prefix))


def _bm25_scores(query: str, chunks: list[DocChunk]) -> list[tuple[DocChunk, float]]:
    query_terms = _tokenize(query)
    if not query_terms or not chunks:
        return []

    documents = [_tokenize(f"{chunk.title}\n{chunk.markdown}") for chunk in chunks]
    avgdl = sum(len(doc) for doc in documents) / max(1, len(documents))
    k1 = 1.5
    b = 0.75
    scored: list[tuple[DocChunk, float]] = []

    for chunk, doc in zip(chunks, documents, strict=True):
        if not doc:
            continue
        score = 0.0
        doc_len = len(doc)
        for term in query_terms:
            freq = _term_freq_with_stemming(term, doc)
            if freq == 0:
                continue
            numerator = freq * (k1 + 1)
            denominator = freq + k1 * (1 - b + b * doc_len / max(avgdl, 1))
            score += _idf(term, documents) * numerator / denominator
        if score > 0:
            scored.append((chunk, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def _normalize_top_k(value: Any) -> int:
    try:
        top_k = int(value)
    except (TypeError, ValueError):
        top_k = 5
    return max(1, min(top_k, 20))


def _normalize_slug_or_url(value: str) -> tuple[str, str | None]:
    value = value.strip()
    parsed = urlparse(value)
    if parsed.scheme and parsed.netloc:
        return value, parsed.fragment or None
    slug = _slugify(value)
    return f"{DOCS_BASE_URL}#{slug}", slug


def _excerpt_around_anchor(markdown: str, anchor_slug: str | None, max_tokens: int) -> str:
    words = re.findall(r"\S+", markdown)
    if len(words) <= max_tokens:
        return markdown

    if anchor_slug:
        lines = markdown.splitlines()
        token_count = 0
        center_token = 0
        for line in lines:
            heading = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
            if heading and _slugify(heading.group(1)) == anchor_slug:
                center_token = token_count
                break
            token_count += _count_tokens(line)
        else:
            anchor_terms = set(_tokenize(anchor_slug.replace("-", " ")))
            best_score = -1
            best_index = 0
            token_count = 0
            for line in lines:
                line_terms = set(_tokenize(line))
                score = len(anchor_terms & line_terms)
                if score > best_score:
                    best_score = score
                    best_index = token_count
                token_count += _count_tokens(line)
            center_token = best_index
    else:
        center_token = 0

    half_window = max_tokens // 2
    start = max(0, center_token - half_window)
    end = min(len(words), start + max_tokens)
    start = max(0, end - max_tokens)
    prefix = "[...]\n" if start > 0 else ""
    suffix = "\n[...]" if end < len(words) else ""
    return prefix + " ".join(words[start:end]) + suffix


def _is_documentation_url(url: str) -> bool:
    """Return whether *url* is an HTTPS URL of the host gotcontext.ai or www.gotcontext.ai."""
    try:
        parsed = urlparse(url)
        return (parsed.scheme, parsed.netloc.lower()) in {
            ("https", "gotcontext.ai"),
            ("https", "www.gotcontext.ai"),
        }
    except ValueError:
        return False


async def _fetch_url_markdown(url: str) -> str:
    # The shared fetcher refuses private addresses and pins the resolved one.
    from ..url_fetcher import fetch_url

    raw_html = await fetch_url(urldefrag(url).url)

    # The fetcher returns no content type. Markdown and plain text stay as they are.
    head = raw_html.lstrip()[:512].lower()
    if not ("<html" in head or "<!doctype html" in head or "<body" in head):
        return raw_html

    return html_to_markdown(raw_html)


_LLMS_TXT: str = ""
_DOC_CHUNKS: list[DocChunk] = []
_DOC_BY_SLUG: dict[str, DocChunk] = {}
_DOC_BY_URL: dict[str, DocChunk] = {}
_DOCS_MANAGED_CHUNKS: list[DocChunk] = _DOC_CHUNKS
_DOCS_CACHE_EXPIRES_AT: float | None = None
_DOCS_LOAD_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)
_MAX_SEEN_SESSIONS = 1000
_SESSION_SEEN_URLS: MutableMapping[str, set[str]] = AccountMapping(
    lambda: BoundedDict(_MAX_SEEN_SESSIONS), scope=group_scope
)


def _get_docs_load_lock() -> asyncio.Lock:
    import asyncio

    loop = asyncio.get_running_loop()
    lock = _DOCS_LOAD_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _DOCS_LOAD_LOCKS[loop] = lock
    return lock


def _reset_docs_cache() -> None:
    """Clear the documentation index. Tests use this function."""
    global _LLMS_TXT, _DOC_CHUNKS, _DOC_BY_SLUG, _DOC_BY_URL
    global _DOCS_MANAGED_CHUNKS, _DOCS_CACHE_EXPIRES_AT
    _LLMS_TXT = ""
    _DOC_CHUNKS = []
    _DOC_BY_SLUG = {}
    _DOC_BY_URL = {}
    _DOCS_MANAGED_CHUNKS = _DOC_CHUNKS
    _DOCS_CACHE_EXPIRES_AT = None


async def _ensure_docs_loaded() -> tuple[list[DocChunk], dict[str, DocChunk], dict[str, DocChunk]]:
    """Return the chunks of the documentation index with their maps by slug and URL.

    The index is loaded in a thread if it is missing or expired.
    """
    global _LLMS_TXT, _DOC_CHUNKS, _DOC_BY_SLUG, _DOC_BY_URL
    global _DOCS_MANAGED_CHUNKS, _DOCS_CACHE_EXPIRES_AT

    # Keep chunks that a caller or test assigned to _DOC_CHUNKS.
    if _DOC_CHUNKS is not _DOCS_MANAGED_CHUNKS:
        return _DOC_CHUNKS, _DOC_BY_SLUG, _DOC_BY_URL

    if _DOCS_CACHE_EXPIRES_AT is not None and time.monotonic() < _DOCS_CACHE_EXPIRES_AT:
        return _DOC_CHUNKS, _DOC_BY_SLUG, _DOC_BY_URL

    async with _get_docs_load_lock():
        if _DOC_CHUNKS is not _DOCS_MANAGED_CHUNKS:
            return _DOC_CHUNKS, _DOC_BY_SLUG, _DOC_BY_URL
        if _DOCS_CACHE_EXPIRES_AT is not None and time.monotonic() < _DOCS_CACHE_EXPIRES_AT:
            return _DOC_CHUNKS, _DOC_BY_SLUG, _DOC_BY_URL

        import asyncio

        try:
            content = await asyncio.to_thread(_read_llms_txt)
        except Exception as exc:
            logger.warning("Loading the documentation index failed: %s", exc)
            content = ""

        if content and content.strip():
            chunks = _parse_llms_txt(content)
            by_slug, by_url = _build_doc_maps(chunks)
            _LLMS_TXT = content
            _DOC_CHUNKS = chunks
            _DOC_BY_SLUG = by_slug
            _DOC_BY_URL = by_url
            _DOCS_MANAGED_CHUNKS = chunks
            _DOCS_CACHE_EXPIRES_AT = time.monotonic() + _DOCS_CACHE_TTL_S
        else:
            # Keep the chunks of an earlier load and wait before the next attempt.
            _DOCS_CACHE_EXPIRES_AT = time.monotonic() + _DOCS_RETRY_BACKOFF_S

        return _DOC_CHUNKS, _DOC_BY_SLUG, _DOC_BY_URL


async def handle_gc_search_docs(context: dict[str, Any], args: dict[str, Any]) -> str:
    """Handle the gc_search_docs tool call, which searches the product documentation.

    With ``session_id``, a page is returned only once per session.
    """

    query = args.get("query", "")
    if not isinstance(query, str) or not query.strip():
        return json.dumps({"error": "query must be a non-empty string", "results": []})

    top_k = _normalize_top_k(args.get("top_k", 5))
    session_id = args.get("session_id")

    try:
        chunks, _, _ = await _ensure_docs_loaded()
        ranked = _bm25_scores(query, chunks)
        seen_urls = _SESSION_SEEN_URLS.setdefault(session_id, set()) if session_id else set()
        results = []
        for chunk, score in ranked:
            if session_id and chunk.url in seen_urls:
                continue
            results.append(
                {
                    "title": chunk.title,
                    "snippet": _trim_words(chunk.markdown),
                    "url": chunk.url,
                    "score": round(score, 4),
                }
            )
            if len(results) >= top_k:
                break

        if session_id:
            seen_urls.update(str(result["url"]) for result in results)

        return json.dumps({"results": results})
    except Exception as exc:
        logger.warning("gc_search_docs failed: %s", exc)
        return json.dumps(
            {
                "error": "The documentation search failed. The server log contains the cause",
                "results": [],
            }
        )


async def handle_gc_read_doc(context: dict[str, Any], args: dict[str, Any]) -> str:
    """Handle the gc_read_doc tool call, which returns a documentation page by URL or slug."""

    url_or_slug = args.get("url_or_slug", "")
    if not isinstance(url_or_slug, str) or not url_or_slug.strip():
        return json.dumps({"error": "url_or_slug must be a non-empty string"})

    try:
        source_url, anchor_slug = _normalize_slug_or_url(url_or_slug)
        if not _is_documentation_url(source_url):
            return json.dumps(
                {
                    "error": "host_not_allowed",
                    "message": (
                        f"This tool reads only pages of the documentation website, such as {DOCS_BASE_URL}. "
                        "Use ingest_context with file_url for other pages."
                    ),
                    "source_url": url_or_slug,
                }
            )
        is_bare_slug = not urlparse(url_or_slug.strip()).scheme

        if is_bare_slug:
            chunks, by_slug, by_url = await _ensure_docs_loaded()
            chunk = by_slug.get(anchor_slug or "") or by_url.get(source_url)
            if chunk:
                markdown = chunk.markdown
                source_url = chunk.url
            else:
                # The slug may be a section of a longer page. Fetching the whole page
                # would return truncated content, so suggest the closest documents.
                ranked = _bm25_scores(url_or_slug.replace("-", " "), chunks)[:5]
                suggestions = [
                    {"title": c.title, "slug": c.slug, "url": c.url, "score": round(score, 4)}
                    for c, score in ranked
                ]
                return json.dumps(
                    {
                        "error": "no_exact_doc",
                        "message": (
                            f"No documentation page has the slug '{anchor_slug}'. It may be a "
                            "section of a longer page. Use gc_search_docs to find the section, "
                            "or call gc_read_doc with one of the suggested slugs."
                        ),
                        "suggestions": suggestions,
                        "source_url": source_url,
                    }
                )
        else:
            markdown = await _fetch_url_markdown(source_url)

        original_tokens = _count_tokens(markdown)
        truncated = original_tokens > MAX_DOC_TOKENS
        if truncated:
            markdown = _excerpt_around_anchor(markdown, anchor_slug, MAX_DOC_TOKENS)

        # Long unbroken lines pass the token limit, so limit the characters as well.
        if len(markdown) > MAX_DOC_CHARS:
            markdown = (
                markdown[:MAX_DOC_CHARS] + f"\n\n... (truncated after {MAX_DOC_CHARS} characters. "
                "Use gc_search_docs to find a section)"
            )
            truncated = True

        return json.dumps(
            {
                "markdown": markdown,
                "source_url": source_url,
                "length_tokens": original_tokens,
                "truncated": truncated,
            }
        )
    except Exception as exc:
        logger.warning("gc_read_doc failed: %s", exc)
        return json.dumps(
            {
                "error": "The documentation page could not be read. The server log contains the cause",
                "source_url": url_or_slug,
            }
        )
