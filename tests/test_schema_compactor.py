"""Compaction of tool schemas at the levels L0 to L3, and validation of tool arguments."""

from __future__ import annotations

import timeit

from src.proxy.schema_compressor import (
    SchemaCompressor,
    compact_schema_l0,
    compact_schema_l1,
    validate_tool_arguments,
)
from src.proxy.schema_levels import RouterPolicy, SchemaCompressionLevel


class TestL0AndL1Compaction:
    def test_l0_strips_metadata_and_normalizes_whitespace(self) -> None:
        raw = {
            "name": "query_db",
            "description": "  Run   a   SQL\n  query.  ",
            "inputSchema": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$comment": "internal note",
                "title": "QueryDbInput",
                "type": "object",
                "properties": {
                    "sql_query": {
                        "type": "string",
                        "title": "Sql Query",
                        "description": "   ",
                    },
                    "limit": {
                        "type": "integer",
                        "title": "Custom Meaningful Title",
                        "description": "  Max   rows  ",
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
                "required": ["sql_query"],
            },
        }
        out = compact_schema_l0(raw)
        assert out["description"] == "Run a SQL query."
        schema = out["inputSchema"]
        assert "$schema" not in schema
        assert "$comment" not in schema
        assert "title" not in schema
        assert "title" not in schema["properties"]["sql_query"]
        assert "description" not in schema["properties"]["sql_query"]
        assert schema["properties"]["limit"]["title"] == "Custom Meaningful Title"
        assert schema["properties"]["limit"]["description"] == "Max rows"
        assert schema["required"] == ["sql_query"]

    def test_l1_keeps_verbatim_first_sentence_and_up_to_two_constraints(self) -> None:
        raw = {
            "name": "deploy",
            "description": (
                "Deploy a service to the cluster. "
                "It supports rolling updates across regions. "
                "The tag must be valid semver. "
                "It can also emit telemetry events. "
                "Never deploy on Friday without approval. "
                "Only admins can target prod."
            ),
            "inputSchema": {"type": "object", "properties": {}},
        }
        out = compact_schema_l1(raw)
        assert out["description"] == (
            "Deploy a service to the cluster. "
            "The tag must be valid semver. "
            "Never deploy on Friday without approval."
        )


class TestL3AdaptivePinned:
    def test_l3_prefix_sha256_never_shifts_when_tail_tools_unlocked(self) -> None:
        tools = [
            {
                "name": "read_file",
                "description": "Read a file.",
                "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
            {
                "name": "bash",
                "description": "Run shell command.",
                "inputSchema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            },
        ] + [
            {
                "name": f"extra_tool_{i}",
                "description": f"Extra tool number {i} for testing.",
                "inputSchema": {"type": "object", "properties": {"x": {"type": "integer"}}},
            }
            for i in range(15)
        ]

        comp = SchemaCompressor(
            tools,
            level=SchemaCompressionLevel.L3_ADAPTIVE_PINNED,
            policy=RouterPolicy(max_schema_tokens=5000),
            top_k_pinned=3,
        )
        turn0 = comp.get_tools()
        sha_turn0 = comp.prefix_sha256
        prefix_len = len(turn0)
        names_turn0 = [t["name"] for t in turn0]
        assert "read_file" in names_turn0
        assert "bash" in names_turn0
        assert "search_tools" in names_turn0

        # Unlocked tools are added at the end, so the prefix keeps its hash.
        assert comp.unlock_tool("extra_tool_10") is True
        assert comp.unlock_tool("extra_tool_12") is True
        assert comp.unlock_tool("extra_tool_10") is False  # Unlocking a tool twice has no effect.

        turn2 = comp.get_tools()
        assert comp.prefix_sha256 == sha_turn0
        assert turn2[:prefix_len] == turn0
        assert [t["name"] for t in turn2[prefix_len:]] == ["extra_tool_10", "extra_tool_12"]


class TestPreBindingValidator:
    SCHEMA = {
        "type": "object",
        "properties": {
            "count": {"type": "integer", "minimum": 1, "maximum": 10},
            "flag": {"type": "boolean"},
            "mode": {"type": "string", "enum": ["fast", "safe"], "minLength": 4},
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
        },
        "required": ["count", "mode"],
        "additionalProperties": False,
    }

    def test_valid_arguments_pass(self) -> None:
        res = validate_tool_arguments(
            "run",
            {"count": 3, "flag": True, "mode": "fast", "tags": ["a"]},
            self.SCHEMA,
        )
        assert res["valid"] is True
        assert res["errors"] == []

    def test_bool_is_rejected_for_integer_and_number(self) -> None:
        res = validate_tool_arguments("run", {"count": True, "mode": "fast"}, self.SCHEMA)
        assert res["valid"] is False
        assert any("expected type 'integer'" in e for e in res["errors"])

    def test_missing_required_enum_bounds_and_additional_props(self) -> None:
        res = validate_tool_arguments(
            "run",
            {"count": 99, "mode": "bad", "tags": ["a", "b", "c"], "extra": 1},
            self.SCHEMA,
        )
        assert res["valid"] is False
        msg = res["error_message"]
        assert "maximum" in msg
        assert "enum" in msg
        assert "minLength" in msg
        assert "maxItems" in msg
        assert "additional property" in msg

    def test_enum_distinguishes_bool_from_int(self) -> None:
        schema = {
            "type": "object",
            "properties": {"choice": {"enum": [1, 2]}},
            "required": ["choice"],
        }
        assert validate_tool_arguments("t", {"choice": True}, schema)["valid"] is False
        assert validate_tool_arguments("t", {"choice": 1}, schema)["valid"] is True

    def test_validation_is_sub_half_millisecond_and_ignores_redos_pattern(self) -> None:
        evil_schema = {
            "type": "object",
            "properties": {"text": {"type": "string", "pattern": "^(a+)+$"}},
            "required": ["text"],
        }
        evil_input = {"text": "a" * 5000 + "!"}
        res = validate_tool_arguments("evil", evil_input, evil_schema)
        # The shortest time counts, because other processes can delay a single run.
        seconds = min(
            timeit.repeat(
                lambda: validate_tool_arguments("evil", evil_input, evil_schema),
                number=1,
                repeat=10,
            )
        )
        assert res["valid"] is True
        assert seconds * 1000 < 0.5

    def test_depth_gt_16_fails_closed(self) -> None:
        # Schema and arguments have a depth of 18. The limit is 16.
        schema: dict = {"type": "object", "properties": {"v": {"type": "integer"}}}
        payload: dict = {"v": 1}
        for _ in range(17):
            schema = {"type": "object", "properties": {"next": schema}}
            payload = {"next": payload}

        res = validate_tool_arguments("deep", payload, schema)
        assert res["valid"] is False
        assert any("maximum validation depth" in e for e in res["errors"])

    def test_300k_array_max_items_fails_fast_under_5ms(self) -> None:
        schema = {
            "type": "object",
            "properties": {"items": {"type": "array", "items": {"type": "integer"}, "maxItems": 1}},
            "required": ["items"],
        }
        payload = {"items": list(range(300_000))}
        res = validate_tool_arguments("huge_arr", payload, schema)
        # The shortest time counts, because other processes can delay a single run.
        seconds = min(
            timeit.repeat(
                lambda: validate_tool_arguments("huge_arr", payload, schema), number=1, repeat=10
            )
        )
        assert res["valid"] is False
        assert any("maxItems" in e for e in res["errors"])
        assert seconds * 1000 < 5.0

    def test_large_arguments_are_checked_completely(self) -> None:
        """An embedding or a table is valid, and an error behind many values is still found."""
        schema = {
            "type": "object",
            "properties": {"items": {"type": "array", "items": {"type": "integer"}}},
        }
        payload: dict = {"items": list(range(1500))}
        assert validate_tool_arguments("wide_arr", payload, schema)["valid"] is True
        payload["items"].append("x")
        res = validate_tool_arguments("wide_arr", payload, schema)
        assert res["errors"] == ["wide_arr.items[1500]: expected type 'integer', got str"]

    def test_a_number_without_a_fraction_is_an_integer(self) -> None:
        """JSON Schema accepts 5.0 as an integer, and some clients send it."""
        schema = {"type": "object", "properties": {"n": {"type": "integer", "maximum": 9}}}
        assert validate_tool_arguments("t", {"n": 5.0}, schema)["valid"] is True
        for value in (5.5, 10.0, float("inf"), float("nan")):
            assert validate_tool_arguments("t", {"n": value}, schema)["valid"] is False

    def test_properties_that_a_pattern_can_allow_are_forwarded(self) -> None:
        """The patterns are not evaluated, so the upstream server checks these properties."""
        schema = {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "patternProperties": {"^x-": {"type": "string"}},
            "additionalProperties": False,
        }
        assert validate_tool_arguments("t", {"id": 1, "x-a": "b"}, schema)["valid"] is True
        assert validate_tool_arguments("t", {"id": "1", "x-a": "b"}, schema)["valid"] is False
        for schema["patternProperties"] in ({}, None):
            assert validate_tool_arguments("t", {"id": 1, "x-a": "b"}, schema)["valid"] is False
