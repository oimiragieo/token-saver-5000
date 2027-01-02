"""Optional compression features that work on embeddings, access times and past results.

- Pruning of nodes by relevance to a query.
- Semantic chunking and fidelity scores.
- Removal of repeated content within a document.
- Decay and eviction of documents that are not used.
- Skeletons with several levels of detail.
- Ratios that depend on the query.
- Advice on the context window, the replay log and prompts for a rewrite.
"""

import time
import numpy as np
import pytest


class TestAttentionPruning:
    def test_score_nodes_by_relevance(self):
        from src.attention_pruning import score_nodes_by_relevance

        node_embeddings = {
            "n0": np.array([1.0, 0.0, 0.0]),
            "n1": np.array([0.0, 1.0, 0.0]),
            "n2": np.array([0.5, 0.5, 0.0]),
        }
        query_embedding = np.array([1.0, 0.0, 0.0])

        scores = score_nodes_by_relevance(node_embeddings, query_embedding)

        assert scores["n0"] == pytest.approx(1.0, abs=0.01)
        assert scores["n1"] == pytest.approx(0.0, abs=0.01)
        assert scores["n0"] > scores["n2"] > scores["n1"]

    def test_prune_by_relevance(self):
        from src.attention_pruning import prune_by_relevance

        node_embeddings = {
            "n0": np.array([1.0, 0.0, 0.0]),
            "n1": np.array([0.0, 1.0, 0.0]),
            "n2": np.array([0.7, 0.3, 0.0]),
            "n3": np.array([0.9, 0.1, 0.0]),
        }
        query_embedding = np.array([1.0, 0.0, 0.0])

        kept = prune_by_relevance(node_embeddings, query_embedding, keep_ratio=0.5)

        assert len(kept) == 2
        assert "n0" in kept
        assert "n3" in kept or "n2" in kept

    def test_prune_empty_nodes(self):
        from src.attention_pruning import prune_by_relevance

        result = prune_by_relevance({}, np.array([1.0, 0.0]), keep_ratio=0.5)
        assert result == []

    def test_prune_keep_ratio_one(self):
        from src.attention_pruning import prune_by_relevance

        nodes = {"n0": np.array([1.0]), "n1": np.array([0.0])}
        result = prune_by_relevance(nodes, np.array([1.0]), keep_ratio=1.0)
        assert len(result) == 2

    def test_prune_keep_ratio_zero(self):
        """At least one node remains."""
        from src.attention_pruning import prune_by_relevance

        nodes = {"n0": np.array([1.0]), "n1": np.array([0.0])}
        result = prune_by_relevance(nodes, np.array([1.0]), keep_ratio=0.0)
        assert len(result) >= 1


class TestSemanticChunking:
    def test_detect_boundaries(self):
        from src.semantic_chunking import detect_semantic_boundaries

        sentences = [
            "Python is a programming language.",
            "Python supports multiple paradigms.",
            "The weather today is sunny and warm.",
            "Tomorrow will be rainy.",
        ]

        def mock_encode(texts):
            embeddings = []
            for t in texts:
                if "Python" in t or "programming" in t:
                    embeddings.append(np.array([1.0, 0.0, 0.0]))
                else:
                    embeddings.append(np.array([0.0, 1.0, 0.0]))
            return np.array(embeddings)

        boundaries = detect_semantic_boundaries(sentences, mock_encode, threshold=0.5)

        assert 2 in boundaries  # index of the first sentence of the second topic

    def test_chunk_by_semantics(self):
        from src.semantic_chunking import chunk_by_semantics

        sentences = ["A about cats.", "B about cats.", "C about dogs.", "D about dogs."]

        def mock_encode(texts):
            embeddings = []
            for t in texts:
                if "cats" in t:
                    embeddings.append(np.array([1.0, 0.0]))
                else:
                    embeddings.append(np.array([0.0, 1.0]))
            return np.array(embeddings)

        chunks = chunk_by_semantics(sentences, mock_encode, threshold=0.5)

        assert len(chunks) == 2
        assert all("cats" in s for s in chunks[0])
        assert all("dogs" in s for s in chunks[1])

    def test_single_sentence(self):
        from src.semantic_chunking import chunk_by_semantics

        def mock_encode(texts):
            return np.array([[1.0, 0.0]] * len(texts))

        chunks = chunk_by_semantics(["Hello world."], mock_encode)
        assert len(chunks) == 1

    def test_empty_input(self):
        from src.semantic_chunking import chunk_by_semantics

        def mock_encode(texts):
            return np.array([]).reshape(0, 2)

        chunks = chunk_by_semantics([], mock_encode)
        assert chunks == []

    def test_max_chunk_size_respected(self):
        from src.semantic_chunking import chunk_by_semantics

        sentences = [f"Same topic sentence {i}." for i in range(20)]

        def mock_encode(texts):
            return np.array([[1.0, 0.0]] * len(texts))

        chunks = chunk_by_semantics(sentences, mock_encode, max_chunk_size=5)
        assert all(len(c) <= 5 for c in chunks)


class TestIntraDocDedup:
    def test_find_intra_duplicates(self):
        from src.intra_doc_dedup import find_intra_duplicates

        nodes = {
            "doc1_n0": {"text": "Python is great", "embedding": np.array([1.0, 0.0, 0.0])},
            "doc1_n1": {"text": "Python is great for ML", "embedding": np.array([0.98, 0.1, 0.0])},
            "doc1_n2": {"text": "Weather is nice", "embedding": np.array([0.0, 1.0, 0.0])},
        }

        dupes = find_intra_duplicates(nodes, threshold=0.9)

        assert len(dupes) >= 1
        pair = dupes[0]
        assert pair["similarity"] >= 0.9

    def test_collapse_redundant_nodes(self):
        from src.intra_doc_dedup import collapse_redundant_nodes

        nodes = {
            "doc1_n0": {"text": "Repeat this", "embedding": np.array([1.0, 0.0])},
            "doc1_n1": {"text": "Repeat this too", "embedding": np.array([0.99, 0.05])},
            "doc1_n2": {"text": "Different content", "embedding": np.array([0.0, 1.0])},
        }

        collapsed = collapse_redundant_nodes(nodes, threshold=0.9)

        assert len(collapsed) < len(nodes)
        for node in collapsed.values():
            if node.get("occurrence_count", 1) > 1:
                assert node["occurrence_count"] == 2

    def test_no_duplicates(self):
        from src.intra_doc_dedup import collapse_redundant_nodes

        nodes = {
            "n0": {"text": "A", "embedding": np.array([1.0, 0.0])},
            "n1": {"text": "B", "embedding": np.array([0.0, 1.0])},
        }

        collapsed = collapse_redundant_nodes(nodes, threshold=0.95)
        assert len(collapsed) == 2


class TestContextDecay:
    def test_access_tracker_records_time(self):
        from src.context_decay import AccessTracker

        tracker = AccessTracker()
        tracker.record_access("doc1")

        info = tracker.get_access_info("doc1")
        assert info is not None
        assert info["access_count"] >= 1
        assert "last_accessed" in info

    def test_access_tracker_multiple_accesses(self):
        from src.context_decay import AccessTracker

        tracker = AccessTracker()
        tracker.record_access("doc1")
        tracker.record_access("doc1")
        tracker.record_access("doc1")

        info = tracker.get_access_info("doc1")
        assert info["access_count"] == 3

    def test_find_stale_documents(self):
        from src.context_decay import AccessTracker

        tracker = AccessTracker()
        tracker.record_access("old_doc")
        tracker._access_log["old_doc"]["last_accessed"] = time.time() - 7200
        tracker.record_access("new_doc")

        stale = tracker.find_stale(max_age_seconds=3600)
        assert "old_doc" in stale
        assert "new_doc" not in stale

    def test_compute_decay_score(self):
        """A document that was used recently and often has a higher score."""
        from src.context_decay import compute_decay_score

        recent_score = compute_decay_score(
            last_accessed=time.time() - 60,
            access_count=5,
            base_importance=0.8,
        )

        old_score = compute_decay_score(
            last_accessed=time.time() - 86400,
            access_count=1,
            base_importance=0.8,
        )

        assert recent_score > old_score
        assert 0.0 <= recent_score <= 1.0
        assert 0.0 <= old_score <= 1.0

    def test_unknown_doc_returns_none(self):
        from src.context_decay import AccessTracker

        tracker = AccessTracker()
        assert tracker.get_access_info("nonexistent") is None


class TestFidelityScoring:
    def test_fidelity_identical(self):
        from src.fidelity_scoring import compute_fidelity_score

        text = "Python is a programming language used for many tasks."

        def mock_encode(texts):
            return np.array([[1.0, 0.0, 0.0]] * len(texts))

        score = compute_fidelity_score(text, text, mock_encode)
        assert score == pytest.approx(1.0, abs=0.01)

    def test_fidelity_different(self):
        from src.fidelity_scoring import compute_fidelity_score

        def mock_encode(texts):
            embeddings = []
            for t in texts:
                if "Python" in t:
                    embeddings.append(np.array([1.0, 0.0, 0.0]))
                else:
                    embeddings.append(np.array([0.0, 1.0, 0.0]))
            return np.array(embeddings)

        score = compute_fidelity_score("Python is great", "Weather is nice", mock_encode)
        assert score < 0.5

    def test_fidelity_returns_float(self):
        from src.fidelity_scoring import compute_fidelity_score

        def mock_encode(texts):
            return np.array([[0.5, 0.5]] * len(texts))

        score = compute_fidelity_score("a", "b", mock_encode)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_fidelity_empty_input(self):
        from src.fidelity_scoring import compute_fidelity_score

        def mock_encode(texts):
            return np.array([[0.0, 0.0]] * len(texts))

        score = compute_fidelity_score("", "", mock_encode)
        assert score == pytest.approx(0.0, abs=0.01) or score == pytest.approx(1.0, abs=0.01)


class TestMultiLevelSkeleton:
    def test_generate_multi_level(self):
        from src.multi_level_skeleton import generate_multi_level_skeleton

        nodes = []
        for i in range(10):
            nodes.append(
                {
                    "node_id": f"n{i}",
                    "text": f"Node {i} content about topic {i % 3}.",
                    "importance": 1.0 - (i * 0.08),
                }
            )

        result = generate_multi_level_skeleton(nodes)

        assert "headline" in result
        assert "summary" in result
        assert "full" in result

    def test_headline_is_smallest(self):
        from src.multi_level_skeleton import generate_multi_level_skeleton

        nodes = [
            {"node_id": f"n{i}", "text": f"Content {i}", "importance": 1.0 - i * 0.05}
            for i in range(20)
        ]

        result = generate_multi_level_skeleton(nodes)

        assert len(result["headline"]["nodes"]) < len(result["summary"]["nodes"])
        assert len(result["summary"]["nodes"]) <= len(result["full"]["nodes"])

    def test_headline_ratio(self):
        from src.multi_level_skeleton import generate_multi_level_skeleton

        nodes = [
            {"node_id": f"n{i}", "text": f"Content {i}", "importance": 1.0 - i * 0.01}
            for i in range(100)
        ]

        result = generate_multi_level_skeleton(nodes)

        assert len(result["headline"]["nodes"]) <= 15  # 10% of the nodes, with a margin
        assert len(result["summary"]["nodes"]) <= 35  # 30% of the nodes, with a margin

    def test_levels_contain_text(self):
        from src.multi_level_skeleton import generate_multi_level_skeleton

        nodes = [
            {"node_id": "n0", "text": "Important finding.", "importance": 1.0},
            {"node_id": "n1", "text": "Less important.", "importance": 0.3},
        ]

        result = generate_multi_level_skeleton(nodes)

        assert "Important finding" in result["headline"]["text"]
        assert "text" in result["full"]

    def test_empty_nodes(self):
        from src.multi_level_skeleton import generate_multi_level_skeleton

        result = generate_multi_level_skeleton([])
        assert result["headline"]["nodes"] == []
        assert result["summary"]["nodes"] == []
        assert result["full"]["nodes"] == []


class TestQueryAdaptiveCompression:
    def test_compute_section_ratios(self):
        """Relevant sections keep more text than others. The average stays near `base_ratio`."""
        from src.query_adaptive import compute_section_ratios

        sections = [
            {"text": "About Python ML", "embedding": np.array([1.0, 0.0])},
            {"text": "About weather", "embedding": np.array([0.0, 1.0])},
        ]
        query_embedding = np.array([1.0, 0.0])
        base_ratio = 0.3

        ratios = compute_section_ratios(sections, query_embedding, base_ratio)

        assert ratios[0] > ratios[1]
        avg = sum(ratios) / len(ratios)
        assert avg == pytest.approx(base_ratio, abs=0.15)

    def test_no_query_uniform_ratios(self):
        from src.query_adaptive import compute_section_ratios

        sections = [
            {"text": "A", "embedding": np.array([1.0, 0.0])},
            {"text": "B", "embedding": np.array([0.0, 1.0])},
        ]

        ratios = compute_section_ratios(sections, query_embedding=None, base_ratio=0.5)

        assert ratios[0] == pytest.approx(ratios[1], abs=0.01)

    def test_single_section(self):
        from src.query_adaptive import compute_section_ratios

        sections = [{"text": "Only one", "embedding": np.array([1.0])}]
        ratios = compute_section_ratios(sections, np.array([1.0]), base_ratio=0.4)
        assert len(ratios) == 1
        assert ratios[0] == pytest.approx(0.4, abs=0.2)

    def test_ratios_clamped(self):
        from src.query_adaptive import compute_section_ratios

        sections = [
            {"text": "A", "embedding": np.array([1.0, 0.0])},
            {"text": "B", "embedding": np.array([0.0, 1.0])},
        ]

        ratios = compute_section_ratios(sections, np.array([1.0, 0.0]), base_ratio=0.1)
        assert all(0.05 <= r <= 1.0 for r in ratios)


class TestContextAdvisor:
    def test_advise_basic(self):
        from src.context_advisor import advise_context

        doc_stats = [
            {"doc_id": "doc1", "tokens": 5000, "importance": 0.9},
            {"doc_id": "doc2", "tokens": 50000, "importance": 0.3},
            {"doc_id": "doc3", "tokens": 10000, "importance": 0.7},
        ]

        advice = advise_context(doc_stats)

        assert "total_tokens" in advice
        assert advice["total_tokens"] == 65000
        assert "recommended_models" in advice
        assert "prune_first" in advice
        assert len(advice["prune_first"]) > 0

    def test_prune_first_ordered_by_importance(self):
        from src.context_advisor import advise_context

        doc_stats = [
            {"doc_id": "high", "tokens": 10000, "importance": 0.9},
            {"doc_id": "low", "tokens": 10000, "importance": 0.1},
            {"doc_id": "mid", "tokens": 10000, "importance": 0.5},
        ]

        advice = advise_context(doc_stats)

        assert advice["prune_first"][0]["doc_id"] == "low"

    def test_model_recommendations(self):
        from src.context_advisor import advise_context

        small = advise_context([{"doc_id": "d1", "tokens": 1000, "importance": 0.5}])
        assert len(small["recommended_models"]) > 0

    @pytest.mark.parametrize(("tokens", "expected"), [(1_000, 5), (500_000, 5), (5_000_000, 0)])
    def test_recommended_models_are_the_cheapest_that_hold_the_documents(self, tokens, expected):
        from src.context_advisor import advise_context
        from src.provider_profiles import get_provider_profile

        advice = advise_context([{"doc_id": "d1", "tokens": tokens, "importance": 0.5}])

        profiles = [get_provider_profile(item["model"]) for item in advice["recommended_models"]]
        prices = [profile.input_cost_per_million for profile in profiles]
        assert len(profiles) == expected
        assert prices == sorted(prices)
        assert all(tokens <= profile.context_window * 0.75 for profile in profiles)

    def test_empty_docs(self):
        from src.context_advisor import advise_context

        advice = advise_context([])
        assert advice["total_tokens"] == 0

    def test_compression_strategy(self):
        from src.context_advisor import advise_context

        advice = advise_context(
            [
                {"doc_id": "d1", "tokens": 100000, "importance": 0.5},
            ]
        )
        assert "strategy" in advice
        assert isinstance(advice["strategy"], str)


class TestCompressionReplay:
    def test_record_compression(self):
        from src.compression_replay import CompressionReplayLog

        log = CompressionReplayLog()
        log.record(
            doc_id="doc1",
            content_type="code",
            input_tokens=10000,
            output_tokens=3000,
            ratio=0.3,
            fidelity_score=0.92,
        )

        history = log.get_history("doc1")
        assert len(history) == 1
        assert history[0]["ratio"] == 0.3

    def test_get_insights(self):
        """The best ratio of a content type is the one with the highest fidelity score."""
        from src.compression_replay import CompressionReplayLog

        log = CompressionReplayLog()
        log.record("d1", "code", 10000, 3000, 0.3, 0.95)
        log.record("d2", "code", 10000, 5000, 0.5, 0.85)
        log.record("d3", "prose", 10000, 2000, 0.2, 0.90)

        insights = log.get_insights()

        assert "code" in insights
        assert "prose" in insights
        assert insights["code"]["best_ratio"] == 0.3

    def test_recommend_ratio(self):
        from src.compression_replay import CompressionReplayLog

        log = CompressionReplayLog()
        log.record("d1", "code", 10000, 3000, 0.3, 0.95)
        log.record("d2", "code", 10000, 5000, 0.5, 0.80)
        log.record("d3", "code", 10000, 2000, 0.2, 0.70)

        recommended = log.recommend_ratio("code", min_fidelity=0.85)
        assert recommended == 0.3  # Only ratio with fidelity >= 0.85

    def test_empty_log(self):
        from src.compression_replay import CompressionReplayLog

        log = CompressionReplayLog()
        assert log.get_insights() == {}
        assert log.get_history("nonexistent") == []

    def test_recommend_unknown_type(self):
        """A content type without records has no recommendation."""
        from src.compression_replay import CompressionReplayLog

        log = CompressionReplayLog()
        recommended = log.recommend_ratio("unknown", min_fidelity=0.8)
        assert recommended is None


class TestGenerativeRewrite:
    def test_generate_rewrite_prompt(self):
        from src.generative_rewrite import generate_rewrite_prompt

        original_text = "Python is a high-level programming language. It supports OOP and functional programming. Python is widely used in data science."
        target_ratio = 0.5

        prompt = generate_rewrite_prompt(original_text, target_ratio)

        assert isinstance(prompt, dict)
        assert "system_instruction" in prompt
        assert "user_prompt" in prompt
        assert "target_token_count" in prompt
        assert "original_token_count" in prompt

    def test_rewrite_prompt_includes_original(self):
        from src.generative_rewrite import generate_rewrite_prompt

        text = "Machine learning is a subset of AI."
        prompt = generate_rewrite_prompt(text, 0.5)

        assert text in prompt["user_prompt"]

    def test_rewrite_prompt_with_keywords(self):
        from src.generative_rewrite import generate_rewrite_prompt

        prompt = generate_rewrite_prompt(
            "The API uses OAuth2 for authentication.",
            target_ratio=0.5,
            preserve_keywords=["OAuth2", "API"],
        )

        assert "OAuth2" in prompt["system_instruction"] or "OAuth2" in prompt["user_prompt"]

    def test_target_token_count(self):
        from src.generative_rewrite import generate_rewrite_prompt

        text = "word " * 100  # 100 words
        prompt = generate_rewrite_prompt(text, target_ratio=0.3)

        assert prompt["target_token_count"] < prompt["original_token_count"]
        ratio = prompt["target_token_count"] / prompt["original_token_count"]
        assert ratio == pytest.approx(0.3, abs=0.05)

    def test_empty_text(self):
        from src.generative_rewrite import generate_rewrite_prompt

        prompt = generate_rewrite_prompt("", 0.5)
        assert prompt["original_token_count"] == 0
        assert prompt["target_token_count"] == 0


class TestMcpToolsUseTheFeatures:
    """The handlers of these features can be imported."""

    def test_prune_by_relevance_tool_exists(self):
        from src.handlers.compression_handlers import handle_prune_by_relevance

        assert callable(handle_prune_by_relevance)

    def test_multi_level_skeleton_tool_exists(self):
        from src.handlers.compression_handlers import handle_multi_level_skeleton

        assert callable(handle_multi_level_skeleton)

    def test_evict_stale_tool_exists(self):
        from src.handlers.compression_handlers import handle_evict_stale

        assert callable(handle_evict_stale)

    def test_advise_context_tool_exists(self):
        from src.handlers.compression_handlers import handle_advise_context

        assert callable(handle_advise_context)

    def test_get_compression_insights_tool_exists(self):
        from src.handlers.compression_handlers import handle_get_compression_insights

        assert callable(handle_get_compression_insights)

    def test_generate_rewrite_prompt_tool_exists(self):
        from src.handlers.compression_handlers import handle_generate_rewrite_prompt

        assert callable(handle_generate_rewrite_prompt)
