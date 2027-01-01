"""Every resource the server lists can be read through the protocol."""

import asyncio
import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from src.server import SemanticModulatorServer


@pytest.fixture(scope="module")
def contents(tmp_path_factory):
    async def read_all():
        server = SemanticModulatorServer()
        async with create_connected_server_and_client_session(server.server) as client:
            listed = (await client.list_resources()).resources
            templates = (await client.list_resource_templates()).resourceTemplates
            read = {str(item.uri): (item, await client.read_resource(item.uri)) for item in listed}
            return read, templates, await client.read_resource("token-saver://tool/expand/help")

    return asyncio.run(read_all())


def test_listed_resources_are_readable(contents):
    read, _, _ = contents
    assert len(read) >= 8
    for uri, (listed, result) in read.items():
        (content,) = result.contents
        assert content.mimeType == listed.mimeType, uri
        assert content.text
        if listed.mimeType == "application/json":
            json.loads(content.text)


def test_resource_template_is_readable(contents):
    _, templates, result = contents
    assert [template.uriTemplate for template in templates]
    assert result.contents[0].text
