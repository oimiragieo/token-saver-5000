"""The output of toon_encode can be read back without changes."""

import asyncio
import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.handlers.experimental_handlers import handle_toon_decode, handle_toon_encode
from src.toon_serializer import TOONSerializer

scalars = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text()
    | st.sampled_from(
        ["12", "1e5", "true", "null", "", " a ", "{}", "[1]", '"', "\\n", "a,b", "\x85"]
    )
)
values = st.recursive(
    scalars,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(), inner),
    max_leaves=5,
)


def _call(handler, arguments):
    return json.loads(asyncio.run(handler({}, arguments)))


@settings(max_examples=300, deadline=None)
@given(st.lists(st.dictionaries(st.text(max_size=8), values, max_size=4), max_size=4))
def test_rows_survive_a_round_trip(rows):
    serializer = TOONSerializer()
    assert serializer.parse_rows(serializer.serialize_rows(rows)) == rows


@pytest.mark.parametrize(
    "data",
    [
        [{"id": 1, "name": "Ada, Countess", "ok": True}, {"id": 2, "score": 1234.56789}],
        [{"path": "C:\\new\\table", "text": "two\nlines"}],
        [{"nested": {"a": [1, 2]}, "code": "007"}],
    ],
)
def test_tools_return_the_encoded_data(data):
    encoded = _call(handle_toon_encode, {"data": data})
    assert _call(handle_toon_decode, {"toon_input": encoded["toon_output"]})["data"] == data


def test_single_object_is_returned_as_a_row():
    encoded = _call(handle_toon_encode, {"data": {"key": "value"}})
    assert encoded["toon_output"] == "results[1]{key}:\n value"


@pytest.mark.parametrize("data", [[1, 2], ["text"], [{"a": 1}, None], "text", 5])
def test_data_without_objects_is_rejected(data):
    assert "list of objects" in _call(handle_toon_encode, {"data": data})["error"]


@pytest.mark.parametrize(
    "text, message",
    [
        ("plain text", "results"),
        ("results[2]{a}:\n 1", "2 rows"),
        ("results[1]{a,b}:\n 1", "2 values"),
    ],
)
def test_invalid_input_is_reported(text, message):
    assert message in _call(handle_toon_decode, {"toon_input": text})["error"]


def test_bundle_text_survives_a_round_trip():
    serializer = TOONSerializer()
    text = 'C:\\new, "x"\nline: two\\,\u2028end'
    artifact = {
        "bundle_id": "b",
        "doc_id": "d",
        "query": text,
        "summary": text,
        "replay_text": text,
        "skeleton": {"text": text, "total_nodes": 1},
        "search_results": [
            {"node_id": "n0", "similarity": 0.98765, "importance": 0.5, "summary": text},
            {"node_id": "007", "similarity": 1.0, "importance": 0.0, "summary": ""},
        ],
    }
    decoded = serializer.deserialize_handoff_bundle(serializer.serialize_handoff_bundle(artifact))
    for field in ("query", "summary", "replay_text"):
        assert decoded[field] == text
    assert decoded["skeleton"]["text"] == text
    first, second = decoded["search_results"]
    assert (first["summary"], first["similarity"]) == (text, 0.988)
    assert (second["node_id"], second["summary"]) == ("007", "")


def test_schema_accepts_a_list():
    import jsonschema

    from src.handlers.mcp_core.schemas_experimental import EXPERIMENTAL_TOOLS

    (tool,) = [tool for tool in EXPERIMENTAL_TOOLS if tool.name == "toon_encode"]
    jsonschema.validate({"data": [{"a": 1}]}, tool.inputSchema)
    jsonschema.validate({"data": {"a": 1}}, tool.inputSchema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"data": [1]}, tool.inputSchema)
