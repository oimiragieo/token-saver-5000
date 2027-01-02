"""A long original is returned completely, in parts that fit into a tool result."""

import json

import pytest

from src.constants import TOOL_RESULT_HARD_LIMIT_CHARS
from src.handlers.mcp_core import route_tool_call
from src.handlers.result_pages import MAX_PAGE_CHARS, read_page

LOG = "\n".join(f"tests/test_{i}.py::test_case_{i} PASSED [{i % 100}%]" for i in range(3000))


def pages(text, max_chars=MAX_PAGE_CHARS):
    offset = 0
    while offset is not None:
        page, offset = read_page(text, offset, max_chars)
        yield page


@pytest.mark.parametrize("text", ["", "short", LOG, "\x1b[0mé\n" * 20_000, "x" * 100_000])
def test_the_pages_contain_the_complete_text(text):
    found = list(pages(text))
    assert "".join(found) == text
    assert all(len(json.dumps(page)) <= MAX_PAGE_CHARS + 2 for page in found)


def test_a_page_ends_after_a_line():
    found = list(pages(LOG))
    assert len(found) > 1
    assert all(page.endswith("\n") for page in found[:-1])


@pytest.mark.asyncio
async def test_a_long_original_can_be_read_completely(handler_context):
    text = f"{LOG}\n==== 3000 passed in 3.2s ===="

    async def call(name, **arguments):
        result = await route_tool_call(name, arguments, handler_context)
        assert len(result) <= TOOL_RESULT_HARD_LIMIT_CHARS
        return json.loads(result)

    filtered = await call("filter_cli_output", text=text)
    assert list(filtered)[:3] == ["status", "tool_key", "entry_id"]

    found, offset = "", 0
    while offset is not None:
        part = await call("get_original_output", entry_id=filtered["entry_id"], offset=offset)
        found, offset = found + part["original_text"], part["next_offset"]
    assert found == text

    key = filtered["tool_key"]
    await call("manage_context", disable=[key])
    found, offset = "", 0
    while offset is not None:
        part = await call("manage_context", enable=[key], offset=offset)
        found, offset = found + part["restored"][key], part["next_offsets"].get(key)
    assert found == text


@pytest.mark.asyncio
async def test_an_offset_needs_one_key(handler_context):
    result = await route_tool_call(
        "manage_context", {"disable": ["a"], "offset": 5}, handler_context
    )
    assert "offset requires exactly one key" in result
