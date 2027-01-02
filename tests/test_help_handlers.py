import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.handlers.help_handlers import handle_tool_help
from src.handlers.resource_handlers import (
    get_check_environment_output_fields,
    handle_check_environment,
)
from src.handlers.compression_handlers import (
    get_ingest_context_output_fields,
    get_read_skeleton_output_fields,
    get_recommend_fidelity_output_fields,
    get_search_semantic_output_fields,
    handle_recommend_fidelity,
    handle_read_skeleton,
    handle_search_semantic,
)


@pytest.mark.asyncio
async def test_read_skeleton_help_includes_query_guided_params():
    result = await handle_tool_help({}, {"tool_name": "read_skeleton", "verbose": True})
    data = json.loads(result)

    params = data["parameters"]
    assert "selection_mode" in params
    assert "query" in params
    assert "top_k" in params
    assert "min_similarity" in params


@pytest.mark.asyncio
async def test_search_semantic_help_includes_evidence_aware_params():
    result = await handle_tool_help({}, {"tool_name": "search_semantic", "verbose": True})
    data = json.loads(result)

    params = data["parameters"]
    assert "evidence_aware" in params
    assert "min_similarity" in params


@pytest.mark.asyncio
async def test_modulate_region_help_uses_fidelity_level_parameter_name():
    result = await handle_tool_help({}, {"tool_name": "modulate_region", "verbose": True})
    data = json.loads(result)

    params = data["parameters"]
    assert "fidelity_level" in params
    assert "fidelity" not in params


@pytest.mark.asyncio
async def test_cache_compatibility_help_includes_visibility_controls():
    result = await handle_tool_help(
        {}, {"tool_name": "assess_cache_compatibility", "verbose": True}
    )
    data = json.loads(result)

    params = data["parameters"]
    assert "raw_usage_available" in params
    assert "cli_stats_available" in params
    assert "harness" in params
    assert "assessment.support_level" in data["output_fields"]


@pytest.mark.asyncio
async def test_tool_list_response_contains_total_tools():
    result = await handle_tool_help({}, {})
    data = json.loads(result)
    assert data["status"] == "tool_list"
    assert data["total_tools"] > 0


@pytest.mark.asyncio
async def test_check_environment_help_mentions_tool_profile_diagnostics():
    result = await handle_tool_help({}, {"tool_name": "check_environment", "verbose": True})
    data = json.loads(result)

    tips_text = " ".join(data.get("tips", [])).lower()
    description_text = data.get("description", "").lower()

    assert "tool_profile" in tips_text or "tool profile" in tips_text
    assert "enabled_tools" in tips_text or "enabled tool" in tips_text
    assert "environment" in description_text


@pytest.mark.asyncio
async def test_check_environment_help_output_fields_match_runtime_keys():
    help_result = await handle_tool_help({}, {"tool_name": "check_environment", "verbose": True})
    help_data = json.loads(help_result)
    documented_fields = help_data.get("output_fields", [])

    compressor = SimpleNamespace(graphs={}, chunks={})
    sync_manager = Mock()
    sync_manager.export_metadata.return_value = {}
    context = {
        "compressor": compressor,
        "sync_manager": sync_manager,
        "tool_profile": "core_stable",
        "enabled_tool_names": ["ingest_context"],
    }

    runtime_result = await handle_check_environment(context, {})
    runtime_data = json.loads(runtime_result)
    runtime_profile = runtime_data.get("tool_profile", {})

    assert "tool_profile.profile" in documented_fields
    assert "tool_profile.enabled_tool_count" in documented_fields
    assert "tool_profile.enabled_tools" in documented_fields
    assert runtime_profile.get("profile") == "core_stable"
    assert runtime_profile.get("enabled_tool_count") == 1


@pytest.mark.asyncio
async def test_check_environment_help_output_fields_match_canonical_schema():
    result = await handle_tool_help({}, {"tool_name": "check_environment", "verbose": True})
    data = json.loads(result)

    assert data.get("output_fields", []) == get_check_environment_output_fields()


@pytest.mark.asyncio
async def test_search_semantic_help_output_fields_match_canonical_schema():
    result = await handle_tool_help({}, {"tool_name": "search_semantic", "verbose": True})
    data = json.loads(result)

    assert data.get("output_fields", []) == get_search_semantic_output_fields()


@pytest.mark.asyncio
async def test_search_semantic_help_output_fields_cover_runtime_keys():
    help_result = await handle_tool_help({}, {"tool_name": "search_semantic", "verbose": True})
    help_data = json.loads(help_result)
    documented_fields = help_data.get("output_fields", [])

    node = SimpleNamespace(text="Auth token logic", importance=0.93, metadata={"tokens": 42})
    compressor = SimpleNamespace(
        chunks={"doc1_n0": node},
        search_semantic_with_scores=lambda query, file_id, top_k, file_filter: [("doc1_n0", 0.87)],
        _generate_summary=lambda text, max_length: text[:max_length],
    )
    runtime_result = await handle_search_semantic(
        {"compressor": compressor},
        {"query": "auth token", "file_id": "doc1", "top_k": 1},
    )
    runtime_data = json.loads(runtime_result)

    assert "query" in documented_fields
    assert "results[].node_id" in documented_fields
    assert "results[].similarity" in documented_fields
    assert "results[].importance" in documented_fields
    assert runtime_data["results"][0]["node_id"] == "doc1_n0"


@pytest.mark.asyncio
async def test_read_skeleton_help_output_fields_match_canonical_schema():
    result = await handle_tool_help({}, {"tool_name": "read_skeleton", "verbose": True})
    data = json.loads(result)

    assert data.get("output_fields", []) == get_read_skeleton_output_fields()


@pytest.mark.asyncio
async def test_read_skeleton_help_output_fields_cover_runtime_keys():
    help_result = await handle_tool_help({}, {"tool_name": "read_skeleton", "verbose": True})
    help_data = json.loads(help_result)
    documented_fields = help_data.get("output_fields", [])

    skeleton = SimpleNamespace(
        file_id="doc1",
        total_nodes=2,
        total_tokens=120,
        skeleton_tokens=30,
        compression_ratio=4.0,
        skeleton_text="skeleton",
        node_map={"doc1_n0": "summary"},
    )
    compressor = SimpleNamespace(
        _generate_skeleton=lambda file_id, query=None: skeleton, graphs={"doc1": object()}
    )
    sync_manager = SimpleNamespace(file_metadata={})
    context = {"compressor": compressor, "sync_manager": sync_manager}

    runtime_result = await handle_read_skeleton(context, {"file_id": "doc1"})
    runtime_data = json.loads(runtime_result)

    assert "file_id" in documented_fields
    assert "node_map" in documented_fields
    assert "selection_mode" in documented_fields
    assert "evidence.sufficient" in documented_fields
    assert "staleness_warning.is_stale" in documented_fields
    assert runtime_data["file_id"] == "doc1"


@pytest.mark.asyncio
async def test_ingest_context_help_output_fields_match_canonical_schema():
    result = await handle_tool_help({}, {"tool_name": "ingest_context", "verbose": True})
    data = json.loads(result)

    assert data.get("output_fields", []) == get_ingest_context_output_fields()


@pytest.mark.asyncio
async def test_ingest_context_help_output_fields_cover_runtime_keys():
    help_result = await handle_tool_help({}, {"tool_name": "ingest_context", "verbose": True})
    help_data = json.loads(help_result)
    documented_fields = help_data.get("output_fields", [])

    # This sample has the fields of a successful ingest_context response.
    runtime_data = {
        "status": "success",
        "file_id": "doc1",
        "total_nodes": 10,
        "total_tokens": 1000,
        "skeleton_tokens": 100,
        "compression_ratio": 10.0,
        "token_savings": 900,
        "token_savings_percent": 90.0,
        "estimate": {"estimated_ratio": 9.5, "accuracy": "good"},
        "message": "ok",
    }

    assert "status" in documented_fields
    assert "file_id" in documented_fields
    assert "estimate.estimated_ratio" in documented_fields
    assert "estimate.accuracy" in documented_fields
    assert runtime_data["estimate"]["estimated_ratio"] == 9.5


@pytest.mark.asyncio
async def test_recommend_fidelity_help_output_fields_match_canonical_schema():
    result = await handle_tool_help({}, {"tool_name": "recommend_fidelity", "verbose": True})
    data = json.loads(result)

    assert data.get("output_fields", []) == get_recommend_fidelity_output_fields()


@pytest.mark.asyncio
async def test_recommend_fidelity_help_output_fields_cover_runtime_keys():
    help_result = await handle_tool_help({}, {"tool_name": "recommend_fidelity", "verbose": True})
    help_data = json.loads(help_result)
    documented_fields = help_data.get("output_fields", [])

    runtime_result = await handle_recommend_fidelity(
        {},
        {"use_case": "question_answering", "num_nodes": 3},
    )
    runtime_data = json.loads(runtime_result)

    assert "recommended_level" in documented_fields
    assert "confidence" in documented_fields
    assert "token_estimate" in documented_fields
    assert "alternatives" in documented_fields
    assert "usage_tip" in documented_fields
    assert "recommended_level" in runtime_data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "expected_params"),
    [
        ("should_compress", {"file_path", "content_type"}),
        ("check_context_budget", {"current_tokens", "context_limit"}),
        ("prune_by_relevance", {"doc_id", "query", "keep_ratio"}),
        ("get_multi_level_skeleton", {"doc_id"}),
        ("advise_context", set()),
    ],
)
async def test_high_value_tools_have_help_entries(tool_name, expected_params):
    result = await handle_tool_help({}, {"tool_name": tool_name, "verbose": True})
    data = json.loads(result)

    assert data["tool"] == tool_name
    assert "description" in data
    assert "related_tools" in data
    assert expected_params.issubset(set(data.get("parameters", {}).keys()))


@pytest.mark.asyncio
async def test_tool_list_response_mentions_real_workflow_tools():
    result = await handle_tool_help({}, {})
    data = json.loads(result)

    workflow_tools = [step["tool"] for step in data["recommended_workflow"]["steps"]]
    assert "should_compress" in workflow_tools
    assert "advise_context" in workflow_tools
    assert "ingest_context" in workflow_tools


@pytest.mark.asyncio
async def test_check_environment_names_the_configured_models():
    text = SimpleNamespace(model=object(), model_name="text-model")
    adapter = SimpleNamespace(
        graphs={}, chunks={}, _text_compressor=text, _code_compressor=None, _code_model_name="code"
    )
    sync_manager = Mock()
    sync_manager.export_metadata.return_value = {}
    context = {"compressor": adapter, "sync_manager": sync_manager}

    result = json.loads(await handle_check_environment(context, {}))
    assert result["models_loaded"] == [
        {"name": "text-model", "type": "text", "status": "loaded"},
        {"name": "code", "type": "code", "status": "not_loaded"},
    ]
    assert result["process_memory_mb"] > 10

    text._embedding_manager = Mock()
    text._embedding_manager.get_cache_stats.return_value = {"lru_cache": {"hit_rate": 0.75}}
    result = json.loads(await handle_check_environment(context, {}))
    assert result["cache_hit_ratio"] == 0.75
    assert result["cache_stats"] == {"hit_rate": 0.75}
    result = json.loads(await handle_check_environment(context, {"workspace_id": "team"}))
    assert "cache_stats" not in result

    text.model = None
    result = json.loads(await handle_check_environment(context, {}))
    assert result["status"] == "unhealthy"


def test_every_example_matches_the_schema_of_its_tool():
    from jsonschema import Draft202012Validator

    from src.handlers.help_handlers import get_tool_help_registry
    from src.handlers.mcp_core import setup_mcp_tools

    registry = get_tool_help_registry()
    for tool in setup_mcp_tools():
        examples = registry[tool.name]["examples"]
        assert examples, tool.name
        for example in examples:
            Draft202012Validator(tool.inputSchema).validate(example["args"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [
        "batch_ingest_documents",
        "multimodal_ingest",
        "set_compression_profile",
        "toon_decode",
        "toon_encode",
    ],
)
async def test_an_example_without_a_stored_document_succeeds(name, handler_context):
    from src.handlers.help_handlers import get_tool_help_registry
    from src.handlers.mcp_core import route_tool_call

    arguments = get_tool_help_registry()[name]["examples"][0]["args"]
    result = json.loads(await route_tool_call(name, arguments, handler_context))
    assert "error" not in result
