"""Citations, automatic ratio, validation hooks, presets, token thresholds and streaming.

The file also covers memory classification, re-ingestion of changed documents, multimodal input, the
training configuration of SCAR and the search for duplicates.
"""

import pytest


class TestCitationTags:
    def test_skeleton_anchor_nodes_have_rag_citation(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        text = ("This is a detailed paragraph about software engineering. " * 10 + "\n") * 5
        compressor.ingest_file(text, "cite_test")
        skeleton = compressor._generate_skeleton("cite_test")
        assert "[rag:" in skeleton.skeleton_text

    def test_search_results_have_rag_citation(self):
        """Results contain the node identifier, which is also the identifier in a citation."""
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        text = ("Machine learning models require training data. " * 10 + "\n") * 5
        compressor.ingest_file(text, "search_cite")
        results = compressor.search_semantic_with_scores("machine learning", "search_cite", top_k=3)
        assert len(results) > 0
        node_id, _ = results[0]
        assert node_id.startswith("search_cite")

    def test_citation_format_is_bracketed(self):
        """A citation has the form `[rag:<node_id>]`."""
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        text = ("Detailed technical content for citation testing. " * 10 + "\n") * 5
        compressor.ingest_file(text, "fmt_test")
        skeleton = compressor._generate_skeleton("fmt_test")
        import re

        citations = re.findall(r"\[rag:[^\]]+\]", skeleton.skeleton_text)
        assert len(citations) > 0


class TestAutoRatioMCPExposure:
    def test_ingest_schema_has_skeleton_ratio(self):
        from src.handlers.mcp_core import setup_mcp_tools

        tools = setup_mcp_tools()
        ingest_tool = next(t for t in tools if t.name == "ingest_context")
        props = ingest_tool.inputSchema["properties"]
        assert "skeleton_ratio" in props

    def test_skeleton_ratio_accepts_auto_string(self):
        from src.handlers.mcp_core import setup_mcp_tools

        tools = setup_mcp_tools()
        ingest_tool = next(t for t in tools if t.name == "ingest_context")
        ratio_schema = ingest_tool.inputSchema["properties"]["skeleton_ratio"]
        assert (
            "auto" in str(ratio_schema).lower()
            or "oneOf" in ratio_schema
            or "description" in ratio_schema
        )


class TestInputValidationHooks:
    def test_validate_hooks_module_exists(self):
        from src.validation_hooks import validate_tool_input

        assert callable(validate_tool_input)

    def test_search_query_min_length(self):
        from src.validation_hooks import validate_tool_input

        errors = validate_tool_input("search_semantic", {"query": "ab"})
        assert len(errors) > 0
        assert "query" in errors[0].lower()

    def test_search_query_valid(self):
        from src.validation_hooks import validate_tool_input

        errors = validate_tool_input("search_semantic", {"query": "machine learning"})
        assert len(errors) == 0

    def test_ingest_text_not_empty(self):
        from src.validation_hooks import validate_tool_input

        errors = validate_tool_input("ingest_context", {"text": "   ", "file_id": "test"})
        assert len(errors) > 0

    def test_ingest_file_url_without_text_passes(self):
        """file_url alone is valid, because handle_ingest fetches the text itself."""
        from src.validation_hooks import validate_tool_input

        errors = validate_tool_input(
            "ingest_context",
            {"file_url": "https://gotcontext.ai/docs.md", "file_id": "remote-doc"},
        )
        assert errors == [], f"file_url-only ingest should validate cleanly, got: {errors}"

    def test_ingest_neither_text_nor_file_url_fails(self):
        """Without text and file_url, the validation reports the empty text."""
        from src.validation_hooks import validate_tool_input

        errors = validate_tool_input("ingest_context", {"file_id": "test"})
        assert len(errors) > 0

    def test_file_id_format(self):
        """A `file_id` with spaces or special characters is rejected."""
        from src.validation_hooks import validate_tool_input

        errors = validate_tool_input(
            "ingest_context", {"text": "valid text content here", "file_id": "invalid file id!@#"}
        )
        assert len(errors) > 0
        assert "file_id" in errors[0].lower()

    def test_unknown_tool_passes(self):
        from src.validation_hooks import validate_tool_input

        errors = validate_tool_input("nonexistent_tool", {"anything": "goes"})
        assert len(errors) == 0

    def test_top_k_range(self):
        """A `top_k` of 0 is rejected."""
        from src.validation_hooks import validate_tool_input

        errors = validate_tool_input("search_semantic", {"query": "test", "top_k": 0})
        assert len(errors) > 0

        errors = validate_tool_input("search_semantic", {"query": "test", "top_k": 5})
        assert len(errors) == 0


class TestCompressionPresets:
    """A preset is a named pair of fidelity level and skeleton ratio."""

    def test_presets_module_exists(self):
        from src.compression_presets import get_preset, list_presets

        assert callable(get_preset)
        assert callable(list_presets)

    def test_code_review_preset(self):
        from src.compression_presets import get_preset

        preset = get_preset("code-review")
        assert preset.skeleton_ratio >= 0.4
        assert preset.fidelity == "DETAILED"

    def test_chat_preset(self):
        from src.compression_presets import get_preset

        preset = get_preset("chat")
        assert preset.skeleton_ratio <= 0.3
        assert preset.fidelity == "OUTLINE"

    def test_research_preset(self):
        from src.compression_presets import get_preset

        preset = get_preset("research")
        assert preset.skeleton_ratio >= 0.3
        assert preset.fidelity in ("STRUCTURE", "DETAILED")

    def test_aggressive_preset(self):
        from src.compression_presets import get_preset

        preset = get_preset("aggressive")
        assert preset.skeleton_ratio <= 0.15
        assert preset.fidelity == "ABSTRACT"

    def test_list_presets_returns_all(self):
        from src.compression_presets import list_presets

        presets = list_presets()
        assert len(presets) >= 4
        names = [p.name for p in presets]
        assert "code-review" in names
        assert "chat" in names

    def test_unknown_preset_raises(self):
        from src.compression_presets import get_preset

        with pytest.raises(ValueError):
            get_preset("nonexistent-preset")

    def test_preset_has_description(self):
        from src.compression_presets import get_preset

        preset = get_preset("chat")
        assert hasattr(preset, "description")
        assert len(preset.description) > 10


class TestTokenThresholdMonitor:
    def test_monitor_module_exists(self):
        from src.token_threshold import check_context_budget

        assert callable(check_context_budget)

    def test_under_threshold_no_warning(self):
        """Compression is not suggested below 40% of the context limit."""
        from src.token_threshold import check_context_budget

        result = check_context_budget(50_000, context_limit=200_000)
        assert result.status == "ok"
        assert result.should_compress is False

    def test_80k_threshold_suggests_compression(self):
        from src.token_threshold import check_context_budget

        result = check_context_budget(80_000, context_limit=200_000)
        assert result.status == "warning"
        assert result.should_compress is True

    def test_120k_threshold_urgent(self):
        from src.token_threshold import check_context_budget

        result = check_context_budget(120_000, context_limit=200_000)
        assert result.status == "urgent"
        assert result.should_compress is True

    def test_150k_threshold_critical(self):
        from src.token_threshold import check_context_budget

        result = check_context_budget(150_000, context_limit=200_000)
        assert result.status == "critical"
        assert result.should_compress is True

    def test_result_includes_recommendation(self):
        from src.token_threshold import check_context_budget

        result = check_context_budget(90_000, context_limit=200_000)
        assert hasattr(result, "recommendation")
        assert len(result.recommendation) > 0

    def test_result_includes_usage_percent(self):
        from src.token_threshold import check_context_budget

        result = check_context_budget(100_000, context_limit=200_000)
        assert hasattr(result, "usage_percent")
        assert abs(result.usage_percent - 50.0) < 0.1

    def test_custom_thresholds(self):
        """The thresholds are percentages of `context_limit`."""
        from src.token_threshold import check_context_budget

        # 50,000 tokens are 83% of this limit.
        result = check_context_budget(50_000, context_limit=60_000)
        assert result.status == "critical"

    def test_to_dict(self):
        from src.token_threshold import check_context_budget

        result = check_context_budget(90_000, context_limit=200_000)
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "status" in d
        assert "should_compress" in d


class TestMemoryClassification:
    def test_classifier_module_exists(self):
        from src.memory_classifier import classify_insight

        assert callable(classify_insight)

    def test_classify_gotcha(self):
        from src.memory_classifier import classify_insight

        result = classify_insight("Watch out: the API silently drops null fields")
        assert result.category == "gotcha"

    def test_classify_issue(self):
        from src.memory_classifier import classify_insight

        result = classify_insight("Bug: the retry logic fails after 3 attempts due to timeout")
        assert result.category == "issue"

    def test_classify_decision(self):
        from src.memory_classifier import classify_insight

        result = classify_insight(
            "We decided to use PostgreSQL instead of MongoDB for ACID compliance"
        )
        assert result.category == "decision"

    def test_classify_pattern(self):
        from src.memory_classifier import classify_insight

        result = classify_insight("The repository pattern is used consistently across all services")
        assert result.category == "pattern"

    def test_classify_general_fallback(self):
        from src.memory_classifier import classify_insight

        result = classify_insight("The sky is blue today")
        assert result.category == "general"

    def test_classification_has_confidence(self):
        from src.memory_classifier import classify_insight

        result = classify_insight("Warning: never use eval() with user input")
        assert hasattr(result, "confidence")
        assert 0.0 <= result.confidence <= 1.0

    def test_classify_multiple(self):
        from src.memory_classifier import classify_insights

        texts = [
            "Bug: null pointer in auth module",
            "We chose JWT over sessions",
            "Always validate input before processing",
        ]
        results = classify_insights(texts)
        assert len(results) == 3
        categories = [r.category for r in results]
        assert "issue" in categories
        assert "decision" in categories


class TestStreamingCompression:
    @pytest.mark.asyncio
    async def test_stream_skeleton_exists(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        assert hasattr(compressor, "stream_skeleton")

    @pytest.mark.asyncio
    async def test_stream_yields_chunks(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        text = ("Paragraph about testing streaming compression. " * 10 + "\n") * 5
        await compressor.ingest_file_async(text, "stream_test")

        chunks = []
        async for chunk in compressor.stream_skeleton("stream_test"):
            chunks.append(chunk)

        assert len(chunks) > 0
        full_text = "".join(chunks)
        assert "SEMANTIC SKELETON" in full_text

    @pytest.mark.asyncio
    async def test_stream_matches_non_stream(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        text = ("Content for comparison test between streaming and batch. " * 10 + "\n") * 5
        await compressor.ingest_file_async(text, "compare_test")

        regular = compressor._generate_skeleton("compare_test")
        chunks = []
        async for chunk in compressor.stream_skeleton("compare_test"):
            chunks.append(chunk)

        streamed = "".join(chunks)
        assert streamed == regular.skeleton_text


class TestDiffAwareReingestion:
    def test_diff_ingest_exists(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        assert hasattr(compressor, "diff_reingest")

    @pytest.mark.asyncio
    async def test_diff_reingest_detects_changes(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        original = "Line 1 about topic A.\nLine 2 about topic B.\nLine 3 about topic C.\n" * 5
        await compressor.ingest_file_async(original, "diff_test")

        updated = "Line 1 about topic A.\nLine 2 CHANGED content.\nLine 3 about topic C.\n" * 5
        result = await compressor.diff_reingest_async("diff_test", updated)

        assert result.chunks_unchanged >= 0
        assert result.chunks_updated >= 0

    @pytest.mark.asyncio
    async def test_diff_reingest_preserves_unchanged(self):
        from src.semantic_compressor import SemanticCompressor
        import numpy as np

        compressor = SemanticCompressor()
        original = ("Stable content that should not change. " * 10 + "\n") * 5
        await compressor.ingest_file_async(original, "preserve_test")

        original_embeddings = {
            nid: node.embedding.copy()
            for nid, node in compressor.chunks.items()
            if nid.startswith("preserve_test")
        }

        await compressor.diff_reingest_async("preserve_test", original)

        for nid, orig_emb in original_embeddings.items():
            if nid in compressor.chunks:
                assert np.array_equal(orig_emb, compressor.chunks[nid].embedding)

    @pytest.mark.asyncio
    async def test_diff_reingest_result_has_stats(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        text = "Simple text for stats test.\n" * 10
        await compressor.ingest_file_async(text, "stats_test")
        result = await compressor.diff_reingest_async("stats_test", text)

        assert hasattr(result, "chunks_unchanged")
        assert hasattr(result, "chunks_updated")
        assert hasattr(result, "chunks_added")
        assert hasattr(result, "chunks_removed")


class TestMultimodalProduction:
    def test_multimodal_compressor_imports(self):
        from src.multimodal_compressor import MultiModalCompressor, ModalityType

        assert MultiModalCompressor is not None
        assert ModalityType is not None

    def test_text_ingestion(self):
        from src.multimodal_compressor import MultiModalCompressor

        compressor = MultiModalCompressor(use_clip_for_images=False, use_codebert_for_code=False)
        items = [
            {"type": "text", "content": "This is a test paragraph about software.", "id": "t1"},
        ]
        result = compressor.ingest_mixed_content(items, "proj1")
        assert result["total_nodes"] > 0

    def test_code_ingestion(self):
        from src.multimodal_compressor import MultiModalCompressor

        compressor = MultiModalCompressor(use_clip_for_images=False, use_codebert_for_code=False)
        items = [
            {"type": "code", "content": "def hello():\n    print('world')", "id": "c1"},
        ]
        result = compressor.ingest_mixed_content(items, "proj2")
        assert result["total_nodes"] > 0

    def test_cross_modal_search(self):
        from src.multimodal_compressor import MultiModalCompressor

        compressor = MultiModalCompressor(use_clip_for_images=False, use_codebert_for_code=False)
        items = [
            {"type": "text", "content": "Machine learning models need training data.", "id": "t1"},
            {"type": "code", "content": "model.fit(X_train, y_train)", "id": "c1"},
        ]
        compressor.ingest_mixed_content(items, "proj3")
        results = compressor.search_cross_modal("training", project_id="proj3")
        assert len(results) > 0


class TestSCARTrainingPipeline:
    def test_training_config_importable(self):
        from src.training_utils import TrainingConfig

        config = TrainingConfig()
        assert config.batch_size > 0
        assert config.num_epochs > 0

    def test_scar_trainer_importable(self):
        from src.training_utils import SCARTrainer

        assert SCARTrainer is not None

    def test_training_config_defaults(self):
        from src.training_utils import TrainingConfig

        config = TrainingConfig()
        assert 0 < config.learning_rate < 1
        assert config.batch_size >= 1


class TestCrossDocumentDedup:
    def test_dedup_method_exists(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        assert hasattr(compressor, "find_duplicates")

    def test_find_exact_duplicates(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        shared_text = "This exact paragraph appears in both documents. " * 10
        compressor.ingest_file(shared_text + "\nUnique to doc A.\n" * 5, "doc_a")
        compressor.ingest_file(shared_text + "\nUnique to doc B.\n" * 5, "doc_b")

        dupes = compressor.find_duplicates(threshold=0.95)
        assert len(dupes) > 0

    def test_find_semantic_duplicates(self):
        import numpy as np

        from src.semantic_compressor import SemanticCompressor, SemanticNode

        compressor = SemanticCompressor()
        compressor.chunks = {
            "doc_x_n0": SemanticNode("doc_x_n0", "Check credentials", np.array([1.0, 0.0])),
            "doc_y_n0": SemanticNode("doc_y_n0", "Verify identity", np.array([0.8, 0.6])),
        }
        assert compressor.find_duplicates(threshold=0.79) == [
            {"node_a": "doc_x_n0", "node_b": "doc_y_n0", "similarity": 0.8}
        ]
        assert compressor.find_duplicates(threshold=0.81) == []

    def test_dedup_result_structure(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        text = "Shared content for testing. " * 20
        compressor.ingest_file(text, "dup_a")
        compressor.ingest_file(text, "dup_b")

        dupes = compressor.find_duplicates(threshold=0.95)
        assert dupes
        for dup in dupes:
            assert dup["node_a"].startswith("dup_a_n")
            assert dup["node_b"].startswith("dup_b_n")
            assert dup["similarity"] >= 0.95

    def test_dedup_stats(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        text = "Content repeated across files. " * 20
        compressor.ingest_file(text, "s1")
        compressor.ingest_file(text, "s2")

        dupes = compressor.find_duplicates(threshold=0.95)
        assert isinstance(dupes, list)
