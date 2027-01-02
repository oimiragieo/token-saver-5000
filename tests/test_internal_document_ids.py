"""The internal identifier of a document gives no access to it from another scope."""

import pytest

from src.handlers.mcp_core.dispatch import route_tool_call
from src.handlers.mcp_core.registry import registered_tools
from src.identity_scope import compose_scoped_file_id

INTERNAL_ID = compose_scoped_file_id("report", workspace_id="acme")


def _tools_with_a_document():
    return [
        (tool.name, field)
        for tool in registered_tools()
        for field in ("file_id", "doc_id")
        if field in tool.schema.inputSchema["properties"]
    ]


def _arguments(name, field):
    """Return valid values for the required arguments of a tool."""
    schema = next(tool for tool in registered_tools() if tool.name == name).schema.inputSchema
    examples = {"string": "text", "integer": 1, "number": 1.0, "boolean": False, "object": {}}
    return {
        argument: (
            (schema["properties"][argument].get("enum") or [None])[0]
            or examples.get(schema["properties"][argument].get("type"), ["text"])
        )
        for argument in schema.get("required") or ()
    } | {"query": "long enough", field: INTERNAL_ID}


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [{}, {"workspace_id": "other"}], ids=["no-scope", "other-scope"])
@pytest.mark.parametrize(("name", "field"), _tools_with_a_document())
async def test_a_tool_rejects_the_internal_id_of_another_scope(name, field, scope):
    # The context is empty, so a tool that used the identifier would raise a KeyError.
    try:
        result = await route_tool_call(name, {**_arguments(name, field), **scope}, {})
    except ValueError as error:
        assert str(error) == "Document 'report' not found"
    else:
        assert "validation_errors" in result


@pytest.mark.asyncio
async def test_the_internal_id_is_accepted_together_with_its_scope():
    with pytest.raises(KeyError):  # The handler runs and looks for the compressor.
        await route_tool_call("get_stats", {"file_id": INTERNAL_ID, "workspace_id": "acme"}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("get_stats", {"file_id": "missing"}),
        ("diff_reingest", {"file_id": "missing", "text": "New text."}),
        ("search_multimodal", {"doc_id": "missing", "query": "restart"}),
    ],
)
async def test_errors_name_a_missing_document_without_its_scope(compressor, name, arguments):
    context = {"compressor": compressor}
    try:
        message = str(await route_tool_call(name, {**arguments, "workspace_id": "acme"}, context))
    except ValueError as error:
        message = str(error)
    assert "'missing' not found" in message
    assert "scope__" not in message
