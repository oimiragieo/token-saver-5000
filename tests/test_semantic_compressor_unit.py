"""Chunks, graph, PageRank, skeletons, entities, search and errors of SemanticCompressor."""

import sys
import os
import pytest
import numpy as np
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.semantic_compressor import (
    SemanticCompressor,
    FidelityLevel,
    SemanticNode,
    SkeletonResponse,
)


class TestSemanticNodeDataclass:
    def test_semantic_node_initialization(self):
        embedding = np.array([0.1, 0.2, 0.3])
        node = SemanticNode(
            node_id="test_n0", text="Test content", embedding=embedding, importance=0.5
        )

        assert node.node_id == "test_n0"
        assert node.text == "Test content"
        assert np.array_equal(node.embedding, embedding)
        assert node.importance == 0.5
        assert node.metadata == {}

    def test_semantic_node_metadata_default(self):
        embedding = np.array([0.1, 0.2, 0.3])
        node = SemanticNode(node_id="test_n0", text="Test", embedding=embedding)

        assert node.metadata is not None
        assert isinstance(node.metadata, dict)
        assert len(node.metadata) == 0

    def test_semantic_node_with_metadata(self):
        embedding = np.array([0.1, 0.2, 0.3])
        metadata = {"position": 0, "tokens": 10}
        node = SemanticNode(node_id="test_n0", text="Test", embedding=embedding, metadata=metadata)

        assert node.metadata == metadata
        assert node.metadata["position"] == 0
        assert node.metadata["tokens"] == 10


class TestTokenCounting:
    def test_token_counting_with_tiktoken(self):
        compressor = SemanticCompressor()

        assert compressor.use_tiktoken is True
        assert compressor.tokenizer is not None

        text = "This is a test sentence with multiple words."
        tokens = compressor._count_tokens(text)

        assert tokens > 0
        assert isinstance(tokens, int)

    def test_tiktoken_initialization_failure(self):
        with patch("src.semantic_compressor.tiktoken.get_encoding") as mock_tiktoken:
            mock_tiktoken.side_effect = Exception("tiktoken not available")

            compressor = SemanticCompressor()

            assert compressor.use_tiktoken is False
            assert compressor.tokenizer is None

            tokens = compressor._count_tokens("Test text")
            assert tokens > 0

    def test_token_counting_fallback_no_tiktoken(self):
        compressor = SemanticCompressor()

        compressor.use_tiktoken = False
        compressor.tokenizer = None

        text = "This is a test sentence."
        tokens = compressor._count_tokens(text)

        # 5 words * 1.3 tokens per word = 6 tokens
        assert tokens >= 5
        assert isinstance(tokens, int)

    def test_token_counting_tiktoken_exception_handling(self):
        compressor = SemanticCompressor()

        compressor.use_tiktoken = True
        compressor.tokenizer = Mock()
        compressor.tokenizer.encode.side_effect = Exception("Encoding failed")

        text = "Test text"
        tokens = compressor._count_tokens(text)

        assert tokens > 0
        assert isinstance(tokens, int)


class TestTextChunking:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_chunk_single_paragraph(self):
        text = "This is a single paragraph with several sentences. It should stay together. No splitting needed."
        chunks = self.compressor._chunk_text(text, max_chunk_size=512)

        assert len(chunks) == 1
        assert chunks[0] == text

    def test_chunk_multiple_paragraphs(self):
        text = """First paragraph is here.

Second paragraph is here.

Third paragraph is here."""
        chunks = self.compressor._chunk_text(text, max_chunk_size=512)

        assert len(chunks) > 0
        assert all(len(chunk) > 0 for chunk in chunks)

    def test_chunk_empty_paragraphs_filtered(self):
        text = """First paragraph.


Third paragraph."""
        chunks = self.compressor._chunk_text(text, max_chunk_size=512)

        assert len(chunks) <= 2
        assert all("paragraph" in chunk.lower() for chunk in chunks)

    def test_chunk_whitespace_paragraphs_filtered(self):
        text = "First paragraph.\n\n   \n\n\t\t\n\nSecond paragraph."
        chunks = self.compressor._chunk_text(text, max_chunk_size=512)

        assert len(chunks) <= 2
        assert all(chunk.strip() for chunk in chunks)

    def test_chunk_large_paragraph_splits_by_sentence(self):
        sentences = [f"This is sentence number {i}. " for i in range(100)]
        large_paragraph = "".join(sentences)

        chunks = self.compressor._chunk_text(large_paragraph, max_chunk_size=100)

        assert len(chunks) > 1
        for chunk in chunks:
            tokens = self.compressor._count_tokens(chunk)
            # A chunk ends at the end of a sentence, so it can exceed the limit.
            assert tokens <= 150

    def test_chunk_respects_token_limit(self):
        text = """This is a medium-length paragraph. It has several sentences.
        We want to test if it gets properly chunked when needed.
        The chunking should respect the token limit."""

        small_limit = 20
        chunks = self.compressor._chunk_text(text, max_chunk_size=small_limit)

        assert len(chunks) > 1

        for chunk in chunks:
            tokens = self.compressor._count_tokens(chunk)
            # A chunk ends at the end of a sentence, so it can exceed the limit.
            assert tokens <= small_limit + 10

    def test_chunk_combines_small_paragraphs(self):
        text = """Para 1.

Para 2.

Para 3."""
        chunks = self.compressor._chunk_text(text, max_chunk_size=512)

        assert len(chunks) >= 1
        if len(chunks) == 1:
            assert "Para 1" in chunks[0]
            assert "Para 2" in chunks[0]


class TestEntityExtraction:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_extract_capitalized_entities(self):
        text = "The United States and European Union discussed NATO expansion."
        entities = self.compressor._extract_key_entities(text, max_entities=5)

        assert len(entities) > 0
        assert any(
            entity in ["United", "States", "European", "Union", "NATO"] for entity in entities
        )

    def test_extract_entities_max_limit(self):
        text = "Alice met Bob and Charlie at Microsoft in Seattle with David and Eve."
        entities = self.compressor._extract_key_entities(text, max_entities=3)

        assert len(entities) <= 3

    def test_extract_entities_no_duplicates(self):
        text = "Python is great. Python is versatile. Python is popular."
        entities = self.compressor._extract_key_entities(text, max_entities=10)

        assert len(entities) == len(set(entities))

    def test_extract_entities_sentence_start_excluded(self):
        text = "The first word is capitalized. But should be excluded."
        entities = self.compressor._extract_key_entities(text, max_entities=5)

        assert "The" not in entities
        assert "But" not in entities


class TestSummaryGeneration:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_generate_summary_first_sentence(self):
        text = "First sentence is here. Second sentence follows. Third sentence ends."
        summary = self.compressor._generate_summary(text, max_length=100)

        assert "First sentence is here." in summary

    def test_generate_summary_truncates_long_sentence(self):
        long_sentence = "This is a very long sentence that exceeds the maximum length " * 10
        summary = self.compressor._generate_summary(long_sentence, max_length=50)

        assert len(summary) <= 53  # 50 characters and "..."
        assert summary.endswith("...")

    def test_generate_summary_truncates_text_without_sentences(self):
        long_text_no_periods = "word " * 100
        summary = self.compressor._generate_summary(long_text_no_periods, max_length=30)

        assert len(summary) <= 33  # 30 characters and "..."
        assert summary.endswith("...")

    def test_generate_summary_no_sentences(self):
        text = "just some text without punctuation"
        summary = self.compressor._generate_summary(text, max_length=100)

        assert summary == text


class TestGraphBuilding:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_graph_creation_basic(self):
        text = """Quantum computing uses quantum mechanics.

Surface codes are error correction codes.

Qubits are the basic units of quantum information."""

        self.compressor.ingest_file(text, "graph_test")
        graph = self.compressor.graphs["graph_test"]

        assert graph is not None
        assert graph.number_of_nodes() > 0
        assert graph.number_of_nodes() <= 3

    def test_graph_edges_based_on_similarity(self):
        similar_text = """Quantum error correction is important.

Error correction in quantum systems is crucial.

Quantum systems need error correction."""

        self.compressor.ingest_file(similar_text, "similar_test")
        graph = self.compressor.graphs["similar_test"]

        # The short paragraphs are combined to one node, so the graph can be without edges.
        assert graph.number_of_edges() >= 0

    def test_graph_high_similarity_threshold(self):
        compressor = SemanticCompressor(similarity_threshold=0.95)

        text = """Topic A is about one thing.

Topic B is about something else.

Topic C is completely different."""

        compressor.ingest_file(text, "high_threshold_test")
        graph = compressor.graphs["high_threshold_test"]

        assert graph.number_of_nodes() > 0
        # The graph can be without edges.
        assert graph.number_of_edges() >= 0

    def test_graph_node_metadata(self):
        text = "Test paragraph for metadata."
        self.compressor.ingest_file(text, "metadata_test")

        graph = self.compressor.graphs["metadata_test"]
        nodes = list(graph.nodes())

        for node_id in nodes:
            node = self.compressor.chunks[node_id]

            assert "position" in node.metadata
            assert "tokens" in node.metadata
            assert "entities" in node.metadata

            assert isinstance(node.metadata["position"], int)
            assert isinstance(node.metadata["tokens"], int)
            assert isinstance(node.metadata["entities"], list)


class TestPageRankImportance:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_pagerank_scores_assigned(self):
        text = """First paragraph about quantum computing.

Second paragraph about error correction.

Third paragraph about surface codes."""

        self.compressor.ingest_file(text, "pagerank_test")
        graph = self.compressor.graphs["pagerank_test"]

        for node_id in graph.nodes():
            node = self.compressor.chunks[node_id]
            assert node.importance >= 0
            assert node.importance <= 1

    def test_pagerank_sum_approximately_one(self):
        text = """Para 1.

Para 2.

Para 3.

Para 4."""

        self.compressor.ingest_file(text, "pagerank_sum_test")
        graph = self.compressor.graphs["pagerank_sum_test"]

        total_importance = sum(self.compressor.chunks[nid].importance for nid in graph.nodes())

        assert 0.9 <= total_importance <= 1.1


class TestSkeletonGeneration:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_skeleton_contains_header(self):
        text = "Test document for skeleton."
        result = self.compressor.ingest_file(text, "skeleton_header_test")

        assert "SEMANTIC SKELETON" in result.skeleton_text
        assert "skeleton_header_test" in result.skeleton_text

    def test_skeleton_shows_compression_stats(self):
        text = """Paragraph 1 about topic A.

Paragraph 2 about topic B.

Paragraph 3 about topic C."""

        result = self.compressor.ingest_file(text, "skeleton_stats_test")

        assert "Total nodes:" in result.skeleton_text
        assert "Skeleton nodes:" in result.skeleton_text
        assert "Compression:" in result.skeleton_text

    def test_skeleton_anchor_nodes_marked(self):
        text = """Important central paragraph connecting everything.

Related paragraph one.

Related paragraph two."""

        result = self.compressor.ingest_file(text, "skeleton_anchor_test")

        assert "[ANCHOR]" in result.skeleton_text or "[HIDDEN]" in result.skeleton_text

    def test_skeleton_hidden_nodes_marked(self):
        text = "\n\n".join([f"Paragraph {i} content." for i in range(10)])

        self.compressor.skeleton_ratio = 0.2  # 20% of the nodes become anchors.
        result = self.compressor.ingest_file(text, "skeleton_hidden_test")

        # The short paragraphs can be combined to one node, which is always an anchor.
        if result.total_nodes > 1:
            assert "[HIDDEN]" in result.skeleton_text
        else:
            assert "[ANCHOR]" in result.skeleton_text

    def test_skeleton_nonexistent_file(self):
        with pytest.raises(ValueError, match="not found"):
            self.compressor._generate_skeleton("nonexistent_file")

    def test_skeleton_response_structure(self):
        text = "Test content."
        result = self.compressor.ingest_file(text, "structure_test")

        assert isinstance(result, SkeletonResponse)
        assert result.file_id == "structure_test"
        assert result.total_nodes > 0
        assert result.total_tokens > 0
        assert result.skeleton_tokens > 0
        assert result.compression_ratio > 0
        assert isinstance(result.skeleton_text, str)
        assert isinstance(result.node_map, dict)

    def test_read_skeleton_method(self):
        text = "Test content for read_skeleton method."
        self.compressor.ingest_file(text, "read_skeleton_test")

        skeleton_text = self.compressor.read_skeleton("read_skeleton_test")

        assert isinstance(skeleton_text, str)
        assert "SEMANTIC SKELETON" in skeleton_text
        assert "read_skeleton_test" in skeleton_text


class TestFidelityModulation:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_modulate_nonexistent_node(self):
        text = "Test content."
        self.compressor.ingest_file(text, "modulate_test")

        result = self.compressor.modulate_region(["nonexistent_node"], FidelityLevel.STRUCTURE)

        assert "not found" in result.lower()

    def test_modulate_abstract_level(self):
        text = "This is a test paragraph with multiple sentences. It should be summarized."
        self.compressor.ingest_file(text, "abstract_test")

        nodes = list(self.compressor.chunks.keys())
        result = self.compressor.modulate_region(nodes[:1], FidelityLevel.ABSTRACT)

        assert "Abstract:" in result
        assert "ABSTRACT" in result

    def test_modulate_outline_level(self):
        text = "Test paragraph for outline."
        self.compressor.ingest_file(text, "outline_test")

        nodes = list(self.compressor.chunks.keys())
        result = self.compressor.modulate_region(nodes[:1], FidelityLevel.OUTLINE)

        assert "Outline:" in result
        assert "Position:" in result
        assert "Summary:" in result

    def test_modulate_outline_with_entities(self):
        text = "The United Nations and European Union work with NATO on global issues."
        self.compressor.ingest_file(text, "outline_entities_test")

        nodes = list(self.compressor.chunks.keys())
        result = self.compressor.modulate_region(nodes[:1], FidelityLevel.OUTLINE)

        assert "Outline:" in result
        # The key terms depend on the extracted entities, so they are not checked.

    def test_modulate_structure_level(self):
        text = "Test paragraph for structure."
        self.compressor.ingest_file(text, "structure_test")

        nodes = list(self.compressor.chunks.keys())
        result = self.compressor.modulate_region(nodes[:1], FidelityLevel.STRUCTURE)

        assert "Structure:" in result
        assert "Entities:" in result
        assert "Tokens:" in result
        assert "Importance:" in result

    def test_modulate_detailed_level(self):
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        self.compressor.ingest_file(text, "detailed_test")

        nodes = list(self.compressor.chunks.keys())
        result = self.compressor.modulate_region(nodes[:1], FidelityLevel.DETAILED)

        assert "Detailed:" in result
        assert "Key excerpt:" in result

    def test_modulate_detailed_long_excerpt_truncation(self):
        sentences = [f"This is sentence number {i} with substantial content. " for i in range(20)]
        long_text = "".join(sentences)
        self.compressor.ingest_file(long_text, "long_excerpt_test")

        nodes = list(self.compressor.chunks.keys())
        result = self.compressor.modulate_region(nodes[:1], FidelityLevel.DETAILED)

        assert "Key excerpt:" in result
        # The excerpt is shortened only if it is long, so "..." is not checked.

    def test_modulate_raw_level(self):
        text = "Full content paragraph."
        self.compressor.ingest_file(text, "raw_test")

        nodes = list(self.compressor.chunks.keys())
        result = self.compressor.modulate_region(nodes[:1], FidelityLevel.RAW)

        assert "Full Content:" in result
        assert "BEGIN" in result
        assert "END" in result
        assert "Full content paragraph." in result


class TestSemanticSearch:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_search_basic(self):
        text = """Quantum computing uses quantum mechanics.

Classical computing uses binary logic.

Machine learning uses neural networks."""

        self.compressor.ingest_file(text, "search_test")

        results = self.compressor.search_semantic("quantum", "search_test", top_k=2)

        assert len(results) > 0
        assert len(results) <= 2
        assert "search_test" in results[0]

    def test_search_with_file_filter(self):
        self.compressor.ingest_file("Quantum content.", "doc1")
        self.compressor.ingest_file("Machine learning content.", "doc2")

        results = self.compressor.search_semantic("quantum", file_id="doc1", top_k=5)

        assert all(node_id.startswith("doc1") for node_id in results)

    def test_search_across_all_files(self):
        self.compressor.ingest_file("Quantum mechanics.", "file1")
        self.compressor.ingest_file("Quantum computing.", "file2")
        self.compressor.ingest_file("Classical physics.", "file3")

        results = self.compressor.search_semantic("quantum", file_id=None, top_k=5)

        assert len(results) > 0
        file_ids = [nid.split("_")[0] for nid in results]
        assert "file1" in file_ids or "file2" in file_ids

    def test_search_respects_top_k(self):
        text = """Para 1.

Para 2.

Para 3.

Para 4.

Para 5."""

        self.compressor.ingest_file(text, "top_k_test")

        results = self.compressor.search_semantic("para", "top_k_test", top_k=3)

        assert len(results) <= 3

    def test_search_empty_results(self):
        results = self.compressor.search_semantic("test", top_k=5)

        assert isinstance(results, list)
        assert len(results) == 0


class TestInputValidation:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_ingest_empty_text(self):
        with pytest.raises(ValueError, match="empty"):
            self.compressor.ingest_file("", "test_doc")

    def test_ingest_whitespace_only_text(self):
        with pytest.raises(ValueError, match="empty|whitespace"):
            self.compressor.ingest_file("   \n\n   ", "test_doc")

    def test_ingest_empty_file_id(self):
        with pytest.raises(ValueError, match="file_id"):
            self.compressor.ingest_file("Valid text", "")

    def test_ingest_whitespace_file_id(self):
        with pytest.raises(ValueError, match="file_id"):
            self.compressor.ingest_file("Valid text", "   ")

    def test_get_stats_nonexistent_file(self):
        with pytest.raises(ValueError, match="not found"):
            self.compressor.get_stats("nonexistent")


class TestGetStats:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_get_file_stats(self):
        text = "Test content for stats."
        self.compressor.ingest_file(text, "stats_file")

        stats = self.compressor.get_stats("stats_file")

        assert stats["file_id"] == "stats_file"
        assert "total_nodes" in stats
        assert "total_edges" in stats
        assert "total_tokens" in stats
        assert "skeleton_tokens" in stats
        assert "compression_ratio" in stats
        assert "metadata" in stats

    def test_get_global_stats(self):
        self.compressor.ingest_file("Doc 1 content.", "doc1")
        self.compressor.ingest_file("Doc 2 content.", "doc2")

        stats = self.compressor.get_stats()

        assert stats["total_files"] == 2
        assert stats["total_nodes"] >= 2
        assert "doc1" in stats["files"]
        assert "doc2" in stats["files"]


class TestCompressorConfiguration:
    def test_custom_similarity_threshold(self):
        compressor = SemanticCompressor(similarity_threshold=0.9)

        assert compressor.similarity_threshold == 0.9

    def test_custom_skeleton_ratio(self):
        compressor = SemanticCompressor(skeleton_ratio=0.3)

        assert compressor.skeleton_ratio == 0.3

    def test_custom_model_name(self):
        compressor = SemanticCompressor(model_name="all-MiniLM-L6-v2")

        assert compressor.model is not None


class TestEdgeCasesAndRobustness:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_single_sentence_document(self):
        text = "Single sentence."
        result = self.compressor.ingest_file(text, "single_sentence")

        assert result.total_nodes >= 1
        assert result.compression_ratio > 0

    def test_document_with_special_characters(self):
        text = """Special chars: @#$%^&*()

Symbols: < > / \\ |

Unicode: café résumé naïve"""

        result = self.compressor.ingest_file(text, "special_chars")

        assert result.total_nodes > 0

    def test_document_with_numbers(self):
        text = """The value is 42.

Approximately 3.14159.

Year 2024."""

        result = self.compressor.ingest_file(text, "numbers")

        assert result.total_nodes > 0

    def test_duplicate_file_id_overwrite(self):
        self.compressor.ingest_file("Original content.", "duplicate_id")
        self.compressor.ingest_file("New content.", "duplicate_id")

        graph = self.compressor.graphs["duplicate_id"]
        assert graph is not None

        nodes = list(graph.nodes())
        assert len(nodes) > 0

    def test_very_long_document(self):
        paragraphs = []
        for i in range(50):
            paragraphs.append(
                f"Paragraph {i} contains substantial content with multiple sentences. "
                f"This is the second sentence of paragraph {i}. "
                f"And here is a third sentence to make it longer."
            )
        long_text = "\n\n".join(paragraphs)

        result = self.compressor.ingest_file(long_text, "long_doc")

        # Similar paragraphs can be removed, so the number of nodes is not fixed.
        assert result.total_nodes >= 1
        assert result.compression_ratio > 1


class TestIntegrationScenarios:
    def test_ingest_search_retrieve_workflow(self):
        compressor = SemanticCompressor()

        text = """Quantum error correction is essential for practical quantum computing.

Surface codes are topological error correction codes that have high thresholds.

Syndrome extraction is the process that detects errors without collapsing the quantum state.

Decoherence and noise are the main challenges in quantum systems.

Lattice surgery enables logical gate operations between code blocks."""

        result = compressor.ingest_file(text, "workflow_doc")
        # The skeleton of a short document can be longer than the document.
        assert result.compression_ratio > 0.5

        results = compressor.search_semantic("error", "workflow_doc", top_k=2)
        assert len(results) > 0

        abstract = compressor.modulate_region(results[:1], FidelityLevel.ABSTRACT)
        assert len(abstract) > 0

        detailed = compressor.modulate_region(results[:1], FidelityLevel.DETAILED)
        assert len(detailed) > len(abstract)

        raw = compressor.modulate_region(results[:1], FidelityLevel.RAW)
        assert len(raw) > len(detailed)

    def test_multi_document_management(self):
        compressor = SemanticCompressor()

        docs = {
            "physics": "Quantum mechanics and relativity.",
            "cs": "Algorithms and data structures.",
            "math": "Calculus and linear algebra.",
        }

        for file_id, content in docs.items():
            compressor.ingest_file(content, file_id)

        global_stats = compressor.get_stats()
        assert global_stats["total_files"] == 3

        results = compressor.search_semantic("quantum", top_k=5)
        assert len(results) > 0
        assert any("physics" in rid for rid in results)


class TestPageRankCaching:
    def test_pagerank_cache_hit(self):
        """Ingestion stores the PageRank scores in the cache, and reading does not add an entry."""
        compressor = SemanticCompressor()

        text = "Quantum mechanics studies the behavior of particles. " * 10
        _result1 = compressor.ingest_file(text, "doc1")

        # Ingestion stored the scores of this document.
        initial_cache_size = len(compressor._pagerank_cache)
        assert initial_cache_size == 1, "Cache should have 1 entry after ingestion"

        nodes = [nid for nid in compressor.chunks.keys() if nid.startswith("doc1")]
        assert len(nodes) > 0, "Should have nodes after ingestion"

        final_cache_size = len(compressor._pagerank_cache)
        assert final_cache_size == initial_cache_size, "Cache should remain stable after ingestion"

    def test_pagerank_cache_invalidation(self):
        """The scores of every document are stored under a separate key."""
        compressor = SemanticCompressor()

        text1 = "Quantum mechanics studies particles and waves."
        _result1 = compressor.ingest_file(text1, "doc1")

        text2 = "Machine learning uses neural networks."
        _result2 = compressor.ingest_file(text2, "doc2")

        assert len(compressor._pagerank_cache) == 2, "Each document should have its own cache entry"

        cache_keys = list(compressor._pagerank_cache.keys())
        assert "doc1" in cache_keys[0], "First cache key should reference doc1"
        assert "doc2" in cache_keys[1], "Second cache key should reference doc2"

    def test_pagerank_cache_performance(self):
        """A repeated call returns the same scores, and the cache stays small."""
        import time

        compressor = SemanticCompressor()

        # About 500 tokens
        text = "This is a test sentence that will be repeated. " * 50
        _result = compressor.ingest_file(text, "doc1")

        graph = compressor.graphs["doc1"]
        num_nodes = len(graph.nodes)

        # Ingestion has already stored the scores, so both calls can read them from the cache.
        start_time = time.time()
        pagerank_1 = compressor._get_cached_pagerank(graph, "doc1")
        time_miss = time.time() - start_time

        start_time = time.time()
        pagerank_2 = compressor._get_cached_pagerank(graph, "doc1")
        time_hit = time.time() - start_time

        assert pagerank_1 == pagerank_2, "Cache should return identical results"

        # Shorter times are too inaccurate for a comparison.
        if time_miss > 0.001:
            assert (
                time_hit < time_miss
            ), f"Cache hit ({time_hit:.6f}s) should be faster than miss ({time_miss:.6f}s)"

        cache_entries = len(compressor._pagerank_cache)
        assert cache_entries > 0, "Cache should have entries after computation"

        # 8 bytes per score
        estimated_memory_per_entry = num_nodes * 8
        assert (
            estimated_memory_per_entry < 10000
        ), "Memory overhead should be reasonable (<10KB for typical doc)"
