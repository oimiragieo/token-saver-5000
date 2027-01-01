#!/usr/bin/env python3
"""Recommended fidelity levels, suggestions in error messages and estimates of the compression."""

import pytest
from src.fidelity_advisor import FidelityAdvisor, UseCase, FidelityLevel
from src.error_helpers import SmartError, suggest_file_id, suggest_node_id, suggest_enum
from src.compression_advisor import CompressionAdvisor, estimate_compression_size


class TestFidelityAdvisor:
    def test_quick_summary_use_case(self):
        advisor = FidelityAdvisor()
        rec = advisor.recommend(UseCase.QUICK_SUMMARY, num_nodes=3)

        assert rec.recommended_level == FidelityLevel.ABSTRACT
        assert rec.confidence > 0.8
        assert "ABSTRACT" in rec.reasoning.upper()

    def test_question_answering_use_case(self):
        advisor = FidelityAdvisor()
        rec = advisor.recommend(UseCase.QUESTION_ANSWERING, num_nodes=5)

        assert rec.recommended_level == FidelityLevel.DETAILED
        assert rec.token_estimate == 500  # 5 nodes * 100 tokens

    def test_exact_quotes_use_case(self):
        advisor = FidelityAdvisor()
        rec = advisor.recommend(UseCase.EXACT_QUOTES, num_nodes=2)

        assert rec.recommended_level == FidelityLevel.RAW
        assert "RAW" in rec.reasoning or "exact" in rec.reasoning.lower()

    def test_token_budget_downgrade(self):
        advisor = FidelityAdvisor()

        rec_no_budget = advisor.recommend(UseCase.QUESTION_ANSWERING, num_nodes=5)
        assert rec_no_budget.recommended_level == FidelityLevel.DETAILED

        rec_with_budget = advisor.recommend(
            UseCase.QUESTION_ANSWERING, num_nodes=5, token_budget=150
        )
        # At the level DETAILED, five nodes need 500 tokens. The level OUTLINE needs 150 tokens,
        # which is within the budget.
        assert rec_with_budget.recommended_level in [
            FidelityLevel.OUTLINE,
            FidelityLevel.STRUCTURE,
        ]

    def test_complex_query_upgrade(self):
        advisor = FidelityAdvisor()

        rec_medium = advisor.recommend(
            UseCase.TOPIC_OVERVIEW, num_nodes=3, query_complexity="medium"
        )

        rec_complex = advisor.recommend(
            UseCase.TOPIC_OVERVIEW, num_nodes=3, query_complexity="complex", token_budget=500
        )

        assert rec_complex.recommended_level.value >= rec_medium.recommended_level.value

    def test_alternatives_provided(self):
        advisor = FidelityAdvisor()
        rec = advisor.recommend(UseCase.QUESTION_ANSWERING, num_nodes=3)

        assert len(rec.alternatives) > 0
        assert any("Save" in alt["trade_off"] for alt in rec.alternatives)

    def test_token_estimate_accuracy(self):
        advisor = FidelityAdvisor()

        # 5 nodes * 10 tokens
        rec_abstract = advisor.recommend(UseCase.QUICK_SUMMARY, num_nodes=5)
        assert rec_abstract.token_estimate == 50

        # 5 nodes * 100 tokens
        rec_detailed = advisor.recommend(UseCase.DETAILED_ANALYSIS, num_nodes=5)
        assert rec_detailed.token_estimate == 500


class TestSmartError:
    def test_file_id_fuzzy_match_typo(self):
        available = ["quantum_paper", "neural_nets", "blockchain_intro"]
        error = SmartError.file_id_not_found("quantum_papper", available)

        error_msg = str(error)
        assert "quantum_paper" in error_msg
        assert "Did you mean" in error_msg

    def test_file_id_no_match(self):
        """Without a similar name, the message lists the available files."""
        available = ["quantum_paper", "neural_nets"]
        error = SmartError.file_id_not_found("totally_different", available)

        error_msg = str(error)
        assert "Available" in error_msg
        assert "quantum_paper" in error_msg or "neural_nets" in error_msg

    def test_node_id_fuzzy_match(self):
        available = ["quantum_paper_n0", "quantum_paper_n1", "quantum_paper_n2"]
        error = SmartError.node_id_not_found("quantum_paper_n99", available, "quantum_paper")

        error_msg = str(error)
        assert "Did you mean" in error_msg or "Format" in error_msg
        assert "quantum_paper" in error_msg

    def test_enum_value_fuzzy_match(self):
        valid = ["ABSTRACT", "OUTLINE", "STRUCTURE", "DETAILED", "RAW"]
        error = SmartError.invalid_enum_value("DETALED", valid, "fidelity_level")

        error_msg = str(error)
        assert "DETAILED" in error_msg
        assert "Did you mean" in error_msg

    def test_invalid_parameter_message(self):
        error = SmartError.invalid_parameter("num_nodes", -5, "positive integer", "between 1-1000")

        error_msg = str(error)
        assert "num_nodes" in error_msg
        assert "-5" in error_msg
        assert "positive integer" in error_msg
        assert "between 1-1000" in error_msg

    def test_missing_required_field(self):
        error = SmartError.missing_required_field("file_id", "ingest_context")
        assert str(error).count("Tip:") == 1

        error_msg = str(error)
        assert "file_id" in error_msg
        assert "required" in error_msg.lower()

    def test_convenience_functions(self):
        suggestion = suggest_file_id("quantum_papper", ["quantum_paper", "neural_nets"])
        assert "quantum_paper" in suggestion

        suggestion = suggest_node_id("doc_n99", ["doc_n0", "doc_n1", "doc_n2"])
        # The suggestion depends on the similarity of the names, so its text is not checked.
        assert isinstance(suggestion, str)

        suggestion = suggest_enum("DETALED", ["ABSTRACT", "DETAILED", "RAW"])
        assert "DETAILED" in suggestion


class TestCompressionAdvisor:
    def test_small_document_warning(self):
        """The advice for a very short document is to send it unchanged."""
        advisor = CompressionAdvisor()
        text = "Short document." * 5
        estimate = advisor.estimate_compression(text)

        assert estimate.original_tokens < 100
        assert estimate.confidence == "high"
        assert "as-is" in estimate.reasoning

    def test_medium_document_estimate(self):
        """The expected compression of a document with about 450 tokens is low."""
        advisor = CompressionAdvisor()
        text = "Quantum computing uses qubits for parallel computation. " * 50

        estimate = advisor.estimate_compression(text)

        assert 400 < estimate.original_tokens < 600
        # The skeleton of a document below 8,000 tokens keeps about 80% of the nodes.
        assert estimate.confidence == "low"
        assert 1.0 <= estimate.compression_ratio < 2.5

    def test_large_document_estimate(self):
        """The expected compression of a document with about 1,600 tokens is also low."""
        advisor = CompressionAdvisor()
        text = "Quantum error correction codes protect quantum information. " * 200

        estimate = advisor.estimate_compression(text)

        assert estimate.original_tokens > 1000
        # The skeleton keeps about 80% of the nodes.
        assert 1.0 <= estimate.compression_ratio < 2.5

    def test_redundancy_detection(self):
        """The expected compression is higher for repeated text."""
        advisor = CompressionAdvisor()

        unique_text = "\n".join([f"Sentence number {i} is unique." for i in range(100)])

        repetitive_text = "The same sentence repeated. " * 100

        est_unique = advisor.estimate_compression(unique_text)
        est_repetitive = advisor.estimate_compression(repetitive_text)

        assert est_repetitive.compression_ratio > est_unique.compression_ratio

    def test_structure_detection(self):
        """Headings and lists increase the score."""
        advisor = CompressionAdvisor()

        structured = """
# Introduction

Quantum computing is revolutionary.

## Background

Quantum bits enable parallel computation.

- Superposition
- Entanglement
- Decoherence

## Applications

Many potential uses exist.
"""

        unstructured = "Word " * 200

        structure_score_structured = advisor._estimate_structure(structured)
        structure_score_unstructured = advisor._estimate_structure(unstructured)

        assert structure_score_structured > structure_score_unstructured

    def test_best_worst_case_scenarios(self):
        advisor = CompressionAdvisor()
        text = "Medium length document. " * 100

        estimate = advisor.estimate_compression(text)

        assert "best_case" in estimate.__dict__
        assert "worst_case" in estimate.__dict__
        assert estimate.best_case["ratio"] > estimate.compression_ratio
        assert estimate.worst_case["ratio"] < estimate.compression_ratio

    def test_format_estimate_output(self):
        advisor = CompressionAdvisor()
        text = "Test document. " * 50

        estimate = advisor.estimate_compression(text)
        formatted = advisor.format_estimate(estimate)

        assert "COMPRESSION ESTIMATE" in formatted
        assert "Original tokens" in formatted
        assert "BEST CASE" in formatted
        assert "WORST CASE" in formatted

    def test_functional_interface(self):
        text = "Test document. " * 50
        result = estimate_compression_size(text)

        assert "original_tokens" in result
        assert "compression_ratio" in result
        assert "confidence" in result


class TestUXIntegration:
    def test_fidelity_recommendation_with_estimate(self):
        text = "Quantum paper content. " * 100

        comp_advisor = CompressionAdvisor()
        comp_est = comp_advisor.estimate_compression(text)

        # The number of nodes is an assumption.
        num_nodes = 10
        fid_advisor = FidelityAdvisor()
        fid_rec = fid_advisor.recommend(
            UseCase.QUESTION_ANSWERING, num_nodes=num_nodes, token_budget=300
        )

        assert comp_est.compression_ratio > 1
        assert fid_rec.token_estimate <= 300

    def test_error_message_improvements(self):
        available_files = ["quantum_paper_v1", "neural_nets_doc", "blockchain_research"]

        error = SmartError.file_id_not_found("quantum_papper_v1", available_files)
        error_msg = str(error)

        assert "quantum_paper_v1" in error_msg or "Did you mean" in error_msg
        assert any(file_id in error_msg for file_id in available_files)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
