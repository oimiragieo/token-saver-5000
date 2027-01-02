"""Tests for ResponseInterceptor, SchemaCompressor, ToolIndex, ProxyServer and ProxyConfig.

They do not connect to MCP servers.
"""

from __future__ import annotations

import json

from src.proxy.response_interceptor import InterceptionStats, ResponseInterceptor
from src.proxy.schema_compressor import SchemaCompressor, ToolIndex
from src.proxy.proxy_server import ProxyConfig, ProxyServer
from src.token_estimation import TokenEstimator

LONG_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "This is a rather lengthy piece of text that will definitely exceed the "
    "minimum compression threshold of one hundred characters and should be "
    "processed through the token refinement and meta-token compression stages. "
    "The system is designed to handle medium to large documents efficiently. "
    "Repeated phrases like 'the quick brown fox' should be deduplicated by "
    "the meta-token stage. The quick brown fox is fast."
) * 2  # repeated, so that the meta-token stage finds phrases to replace

SHORT_TEXT = "Hello world"  # below the minimum length of 100 characters

SAMPLE_TOOLS = [
    {
        "name": "ingest_document",
        "description": "Ingest a document into the semantic graph for compression and retrieval.",
        "inputSchema": {
            "type": "object",
            "properties": {"document_id": {"type": "string"}, "content": {"type": "string"}},
            "required": ["document_id", "content"],
        },
    },
    {
        "name": "search_semantic",
        "description": "Perform a semantic similarity search across ingested documents.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
            "required": ["query"],
        },
    },
    {
        "name": "generate_skeleton",
        "description": "Generate a compressed skeleton summary of an ingested document.",
        "inputSchema": {
            "type": "object",
            "properties": {"document_id": {"type": "string"}, "fidelity": {"type": "number"}},
            "required": ["document_id"],
        },
    },
    {
        "name": "check_health",
        "description": "Check server health and embedding model status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "export_graph_json",
        "description": "Export the semantic graph as a JSON structure for programmatic access.",
        "inputSchema": {
            "type": "object",
            "properties": {"document_id": {"type": "string"}},
            "required": ["document_id"],
        },
    },
]


class TestResponseInterceptor:
    def test_intercept_text_compresses_long_text(self) -> None:
        interceptor = ResponseInterceptor()
        compressed, stats = interceptor.intercept_text(LONG_TEXT)
        # Phrase definitions can add a few characters.
        assert len(compressed) <= len(LONG_TEXT) + 50

    def test_intercept_text_short_passthrough(self) -> None:
        interceptor = ResponseInterceptor()
        compressed, stats = interceptor.intercept_text(SHORT_TEXT)
        assert compressed == SHORT_TEXT
        assert stats.pipeline_stages == []

    def test_intercept_text_empty_string(self) -> None:
        interceptor = ResponseInterceptor()
        compressed, stats = interceptor.intercept_text("")
        assert compressed == ""
        assert stats.original_chars == 0
        assert stats.compressed_chars == 0
        assert stats.tokens_saved_estimate == 0

    def test_intercept_text_returns_interception_stats(self) -> None:
        interceptor = ResponseInterceptor()
        result = interceptor.intercept_text(LONG_TEXT)
        assert isinstance(result, tuple)
        assert len(result) == 2
        text_out, stats = result
        assert isinstance(text_out, str)
        assert isinstance(stats, InterceptionStats)

    def test_intercept_text_stats_fields(self) -> None:
        interceptor = ResponseInterceptor()
        _, stats = interceptor.intercept_text(LONG_TEXT)
        assert isinstance(stats.original_chars, int)
        assert isinstance(stats.compressed_chars, int)
        assert isinstance(stats.tokens_saved_estimate, int)
        assert isinstance(stats.pipeline_stages, list)

    def test_intercept_text_original_chars_correct(self) -> None:
        interceptor = ResponseInterceptor()
        _, stats = interceptor.intercept_text(LONG_TEXT)
        assert stats.original_chars == len(LONG_TEXT)

    def test_intercept_text_pipeline_stages_non_empty_for_large_text(self) -> None:
        interceptor = ResponseInterceptor(refiner_ratio=0.7)
        _, stats = interceptor.intercept_text(LONG_TEXT)
        assert stats.pipeline_stages == ["token_refiner", "meta_tokens"]

    def test_intercept_text_tokens_saved_non_negative(self) -> None:
        interceptor = ResponseInterceptor()
        for text in [LONG_TEXT, SHORT_TEXT, "", "x" * 200]:
            _, stats = interceptor.intercept_text(text)
            assert stats.tokens_saved_estimate >= 0

    def test_intercept_tool_descriptions_compresses_long_descriptions(self) -> None:
        interceptor = ResponseInterceptor(refiner_ratio=0.6)
        long_desc_tools = [
            {
                "name": "my_tool",
                "description": "This is a very long description. " * 20,  # 640 characters
                "inputSchema": {},
            }
        ]
        result = interceptor.intercept_tool_descriptions(long_desc_tools)
        assert len(result) == 1
        assert len(result[0]["description"]) < len(long_desc_tools[0]["description"])

    def test_intercept_tool_descriptions_preserves_names(self) -> None:
        interceptor = ResponseInterceptor()
        result = interceptor.intercept_tool_descriptions(SAMPLE_TOOLS)
        for original, processed in zip(SAMPLE_TOOLS, result, strict=True):
            assert processed["name"] == original["name"]

    def test_intercept_tool_descriptions_preserves_input_schema(self) -> None:
        interceptor = ResponseInterceptor()
        result = interceptor.intercept_tool_descriptions(SAMPLE_TOOLS)
        for original, processed in zip(SAMPLE_TOOLS, result, strict=True):
            assert processed.get("inputSchema") == original.get("inputSchema")

    def test_intercept_tool_descriptions_short_passthrough(self) -> None:
        interceptor = ResponseInterceptor()
        tools = [{"name": "t", "description": "Short desc", "inputSchema": {}}]
        result = interceptor.intercept_tool_descriptions(tools)
        assert result[0]["description"] == "Short desc"

    def test_intercept_tool_descriptions_empty_list(self) -> None:
        interceptor = ResponseInterceptor()
        assert interceptor.intercept_tool_descriptions([]) == []

    def test_text_that_would_need_more_tokens_is_unchanged(self) -> None:
        """The phrase dictionary would shorten this text, but symbols need several tokens."""
        names = ["Menu", "Search", "Footer", "Sidebar", "Header", "Dialog", "Table"]
        text = "\n".join(f"{name} may be empty" for name in names)
        result, stats = ResponseInterceptor().intercept_text(text)
        assert result == text
        assert (stats.pipeline_stages, stats.tokens_saved_estimate) == ([], 0)

    def test_meta_tokens_disabled(self) -> None:
        interceptor = ResponseInterceptor(enable_meta_tokens=False)
        _, stats = interceptor.intercept_text(LONG_TEXT)
        assert "meta_tokens" not in stats.pipeline_stages


class TestToolIndex:
    def test_from_tool_dicts_builds_correct_count(self) -> None:
        index = ToolIndex.from_tool_dicts(SAMPLE_TOOLS)
        assert index.tool_count == len(SAMPLE_TOOLS)

    def test_search_finds_matches(self) -> None:
        index = ToolIndex.from_tool_dicts(SAMPLE_TOOLS)
        results = index.search("semantic search")
        assert len(results) > 0
        names = [r["name"] for r in results]
        assert "search_semantic" in names

    def test_search_returns_relevance_scores(self) -> None:
        index = ToolIndex.from_tool_dicts(SAMPLE_TOOLS)
        results = index.search("document ingest")
        for r in results:
            assert "relevance" in r
            assert isinstance(r["relevance"], int)

    def test_search_empty_query_returns_results(self) -> None:
        """An empty query returns the first `top_k` tools."""
        index = ToolIndex.from_tool_dicts(SAMPLE_TOOLS)
        results = index.search("", top_k=3)
        assert len(results) == 3

    def test_a_tool_without_a_description_can_be_found(self) -> None:
        """Some servers send null as the description."""
        index = ToolIndex.from_tool_dicts([{"name": "run_query", "description": None}])
        expected = {"name": "run_query", "description": ""}
        assert index.search("query") == [{**expected, "relevance": 1}]
        assert index.search("") == [{**expected, "relevance": 0}]
        assert index.list_all() == [expected]

    def test_search_respects_top_k(self) -> None:
        index = ToolIndex.from_tool_dicts(SAMPLE_TOOLS)
        results = index.search("document", top_k=2)
        assert len(results) <= 2

    def test_get_schema_found(self) -> None:
        index = ToolIndex.from_tool_dicts(SAMPLE_TOOLS)
        schema = index.get_schema("ingest_document")
        assert schema is not None
        assert schema["name"] == "ingest_document"
        assert "inputSchema" in schema

    def test_get_schema_not_found(self) -> None:
        index = ToolIndex.from_tool_dicts(SAMPLE_TOOLS)
        result = index.get_schema("nonexistent_tool")
        assert result is None

    def test_list_all_returns_all_tools(self) -> None:
        index = ToolIndex.from_tool_dicts(SAMPLE_TOOLS)
        listing = index.list_all()
        assert len(listing) == len(SAMPLE_TOOLS)
        for item in listing:
            assert "name" in item
            assert "description" in item


class TestSchemaCompressor:
    def test_meta_tool_schemas_returns_exactly_3(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        schemas = sc.meta_tool_schemas()
        assert len(schemas) == 3

    def test_meta_tool_names(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        names = {t["name"] for t in sc.meta_tool_schemas()}
        assert names == {"search_tools", "get_tool_schema", "invoke_tool"}

    def test_meta_tool_schemas_have_input_schema(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        for tool in sc.meta_tool_schemas():
            assert "inputSchema" in tool
            assert tool["inputSchema"]["type"] == "object"

    def test_meta_tool_descriptions_mention_count(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        search_tool = next(t for t in sc.meta_tool_schemas() if t["name"] == "search_tools")
        assert str(len(SAMPLE_TOOLS)) in search_tool["description"]

    def test_original_tool_count_property(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        assert sc.original_tool_count == len(SAMPLE_TOOLS)

    def test_search_tools_finds_matches(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        result_json = sc.handle_meta_tool("search_tools", {"query": "ingest document"})
        result = json.loads(result_json)
        assert result["status"] == "success"
        assert len(result["results"]) > 0
        assert result["total_tools"] == len(SAMPLE_TOOLS)

    def test_search_tools_empty_query(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        result_json = sc.handle_meta_tool("search_tools", {"query": ""})
        result = json.loads(result_json)
        assert result["status"] == "success"
        assert isinstance(result["results"], list)

    def test_get_tool_schema_found(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        result_json = sc.handle_meta_tool("get_tool_schema", {"tool_name": "check_health"})
        result = json.loads(result_json)
        assert result["status"] == "success"
        assert result["tool"]["name"] == "check_health"
        assert "inputSchema" in result["tool"]

    def test_get_tool_schema_not_found(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        result_json = sc.handle_meta_tool("get_tool_schema", {"tool_name": "does_not_exist"})
        result = json.loads(result_json)
        assert result["status"] == "error"
        assert "does_not_exist" in result["message"]
        assert "available_tools" in result

    def test_invoke_tool_returns_invoke_upstream_marker(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        result_json = sc.handle_meta_tool(
            "invoke_tool",
            {"tool_name": "check_health", "arguments": {}},
        )
        result = json.loads(result_json)
        assert result.get("_invoke_upstream") is True
        assert result["tool_name"] == "check_health"

    def test_invoke_tool_passes_arguments(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        args = {"document_id": "doc_001", "fidelity": 0.8}
        result_json = sc.handle_meta_tool(
            "invoke_tool",
            {"tool_name": "generate_skeleton", "arguments": args},
        )
        result = json.loads(result_json)
        assert result["arguments"] == args

    def test_unknown_meta_tool_returns_error(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        result_json = sc.handle_meta_tool("not_a_real_meta_tool", {})
        result = json.loads(result_json)
        assert result["status"] == "error"

    def test_tool_index_accessible(self) -> None:
        sc = SchemaCompressor(SAMPLE_TOOLS)
        assert isinstance(sc.index, ToolIndex)
        assert sc.index.tool_count == len(SAMPLE_TOOLS)

    def test_empty_upstream_tools(self) -> None:
        sc = SchemaCompressor([])
        assert sc.original_tool_count == 0
        schemas = sc.meta_tool_schemas()
        assert len(schemas) == 3


class TestProxyConfig:
    def test_defaults(self) -> None:
        config = ProxyConfig(upstream_command="python")
        assert config.upstream_args == []
        assert config.upstream_env is None
        assert config.upstream_cwd is None
        assert config.provider == "unknown"
        assert config.enable_schema_compression is False
        assert config.refiner_ratio == 1.0
        assert config.enable_meta_tokens is True

    def test_custom_values(self) -> None:
        config = ProxyConfig(
            upstream_command="npx",
            upstream_args=["server", "--port", "8080"],
            provider="anthropic",
            enable_schema_compression=True,
            refiner_ratio=0.5,
            enable_meta_tokens=False,
        )
        assert config.upstream_args == ["server", "--port", "8080"]
        assert config.provider == "anthropic"
        assert config.enable_schema_compression is True
        assert config.refiner_ratio == 0.5
        assert config.enable_meta_tokens is False


class TestProxyServer:
    def _make_proxy(self, schema_compression: bool = False) -> ProxyServer:
        config = ProxyConfig(
            upstream_command="python",
            enable_schema_compression=schema_compression,
        )
        return ProxyServer(config)

    def test_get_tools_without_schema_compression(self) -> None:
        proxy = self._make_proxy(schema_compression=False)
        result = proxy.get_tools(SAMPLE_TOOLS)
        assert len(result) == len(SAMPLE_TOOLS)
        names = {t["name"] for t in result}
        assert names == {t["name"] for t in SAMPLE_TOOLS}

    def test_get_tools_with_schema_compression(self) -> None:
        proxy = self._make_proxy(schema_compression=True)
        proxy.setup_schema_compression(SAMPLE_TOOLS)
        result = proxy.get_tools(SAMPLE_TOOLS)
        assert len(result) == 3
        names = {t["name"] for t in result}
        assert names == {"search_tools", "get_tool_schema", "invoke_tool"}

    def test_get_tools_schema_compression_not_initialised_falls_back(self) -> None:
        config = ProxyConfig(upstream_command="python", enable_schema_compression=True)
        proxy = ProxyServer(config)
        # `setup_schema_compression` was not called, so only the descriptions are compressed.
        result = proxy.get_tools(SAMPLE_TOOLS)
        assert len(result) == len(SAMPLE_TOOLS)

    def test_process_tool_result_compresses_text(self) -> None:
        proxy = self._make_proxy()
        compressed, stats = proxy.process_tool_result("my_tool", LONG_TEXT)
        assert isinstance(compressed, str)
        assert isinstance(stats, dict)
        assert "original_chars" in stats
        assert "compressed_chars" in stats
        assert "tokens_saved_estimate" in stats
        assert "pipeline_stages" in stats

    def test_process_tool_result_short_text_passthrough(self) -> None:
        proxy = self._make_proxy()
        compressed, stats = proxy.process_tool_result("my_tool", SHORT_TEXT)
        assert compressed == SHORT_TEXT
        assert stats["original_chars"] == len(SHORT_TEXT)

    def test_handle_meta_tool_when_schema_compression_disabled(self) -> None:
        proxy = self._make_proxy(schema_compression=False)
        result = proxy.handle_meta_tool_call("search_tools", {"query": "health"})
        assert result is None

    def test_handle_meta_tool_search_returns_json(self) -> None:
        proxy = self._make_proxy(schema_compression=True)
        proxy.setup_schema_compression(SAMPLE_TOOLS)
        result = proxy.handle_meta_tool_call("search_tools", {"query": "health"})
        assert result is not None
        parsed = json.loads(result)
        assert parsed["status"] == "success"

    def test_handle_meta_tool_get_schema_known_tool(self) -> None:
        proxy = self._make_proxy(schema_compression=True)
        proxy.setup_schema_compression(SAMPLE_TOOLS)
        result = proxy.handle_meta_tool_call("get_tool_schema", {"tool_name": "check_health"})
        assert result is not None
        parsed = json.loads(result)
        assert parsed["status"] == "success"

    def test_handle_meta_tool_non_meta_name_returns_none(self) -> None:
        proxy = self._make_proxy(schema_compression=True)
        proxy.setup_schema_compression(SAMPLE_TOOLS)
        result = proxy.handle_meta_tool_call("ingest_document", {"document_id": "x"})
        assert result is None

    def test_setup_schema_compression_noop_when_disabled(self) -> None:
        config = ProxyConfig(upstream_command="python", enable_schema_compression=False)
        proxy = ProxyServer(config)
        proxy.setup_schema_compression(SAMPLE_TOOLS)
        assert proxy._schema_compressor is None

    def test_proxy_config_stored_on_server(self) -> None:
        config = ProxyConfig(upstream_command="myserver", provider="google")
        proxy = ProxyServer(config)
        assert proxy.config is config
        assert proxy.config.provider == "google"


def test_the_tool_count_leaves_out_blocked_tools():
    from src.proxy.schema_levels import RouterPolicy

    tools = [{"name": name, "description": name, "inputSchema": {}} for name in ("read", "drop")]
    compressor = SchemaCompressor(tools, policy=RouterPolicy(blocklist=["drop"]))

    assert "Search 1 available" in compressor.meta_tool_schemas()[0]["description"]
    answer = json.loads(compressor.handle_meta_tool("search_tools", {"query": "read"}))
    assert answer["total_tools"] == 1


def test_a_call_through_invoke_tool_is_counted_once():
    proxy = ProxyServer(ProxyConfig(upstream_command="python", enable_schema_compression=True))
    proxy.setup_schema_compression(SAMPLE_TOOLS)
    name = SAMPLE_TOOLS[0]["name"]
    proxy.config.validate_arguments = False
    proxy.handle_meta_tool_call("invoke_tool", {"tool_name": name, "arguments": {}})
    proxy.process_tool_result(name, SHORT_TEXT)
    assert proxy._schema_compressor._call_counts[name] == 1


def test_savings_are_counted_in_tokens_and_not_estimated_from_characters():
    """Indentation has many characters and few tokens."""
    data = {"items": [{"name": f"item {i}", "tags": ["a", "b"]} for i in range(50)]}
    original = json.dumps(data, indent=8)
    shortened, stats = ResponseInterceptor().intercept_text(original)
    count_tokens = TokenEstimator().count_tokens

    assert json.loads(shortened) == data
    assert stats.original_tokens_estimate == count_tokens(original)
    assert stats.tokens_saved_estimate == count_tokens(original) - count_tokens(shortened)
    assert stats.tokens_saved_estimate < (len(original) - len(shortened)) // 4


def test_a_result_that_would_not_need_fewer_tokens_is_unchanged(monkeypatch):
    original = json.dumps({"values": list(range(200))})
    monkeypatch.setattr(TokenEstimator, "count_tokens", lambda self, text: 100)
    result = {"content": [{"type": "text", "text": original}]}
    shortened, stats = ResponseInterceptor().intercept_mcp_result(result)

    assert shortened == result
    assert (stats.tokens_saved_estimate, stats.pipeline_stages) == (0, [])
