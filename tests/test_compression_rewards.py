"""Tests for the quality scores of a compression and their weighted total."""

import numpy as np

from src.compression_rewards import (
    SchemaValidationResult,
    SemanticPreservationResult,
    FidelityAdherenceResult,
    CompositionIntegrityResult,
    MemoryDisciplineResult,
    CompressionReward,
    CompressionRewardCalculator,
    ProgressiveRewardShaper,
    RewardComponent,
    FIDELITY_TARGET_RATIOS,
    FIDELITY_TOKEN_BUDGETS,
)


class TestSchemaValidationResult:
    def test_all_valid(self):
        result = SchemaValidationResult()
        assert result.all_valid
        assert result.score == 1.0

    def test_input_invalid(self):
        result = SchemaValidationResult(input_valid=False, input_errors=["Empty input"])
        assert not result.all_valid
        assert result.score == 0.5

    def test_output_invalid(self):
        result = SchemaValidationResult(output_valid=False, output_errors=["Malformed output"])
        assert not result.all_valid
        assert result.score == 0.5

    def test_both_invalid(self):
        result = SchemaValidationResult(input_valid=False, output_valid=False)
        assert not result.all_valid
        assert result.score == 0.0


class TestSemanticPreservationResult:
    def test_perfect_preservation(self):
        result = SemanticPreservationResult(
            ssim_score=1.0,
            embedding_similarity=1.0,
            structure_preservation=1.0,
            keyword_retention=1.0,
        )
        assert result.score == 1.0

    def test_weighted_score(self):
        result = SemanticPreservationResult(
            ssim_score=0.8,  # Weight 0.35
            embedding_similarity=0.9,  # Weight 0.30
            structure_preservation=0.7,  # Weight 0.20
            keyword_retention=0.6,  # Weight 0.15
        )
        expected = 0.35 * 0.8 + 0.30 * 0.9 + 0.20 * 0.7 + 0.15 * 0.6
        assert abs(result.score - expected) < 0.001

    def test_zero_scores(self):
        result = SemanticPreservationResult()
        assert result.score == 0.0


class TestFidelityAdherenceResult:
    def test_perfect_adherence(self):
        result = FidelityAdherenceResult(
            target_fidelity="BALANCED",
            achieved_ratio=5.0,
            target_ratio=5.0,
            within_budget=True,
            budget_utilization=0.8,
        )
        assert result.ratio_score == 1.0
        assert result.score == 1.0

    def test_within_tolerance(self):
        result = FidelityAdherenceResult(
            achieved_ratio=4.5, target_ratio=5.0, within_budget=True  # 10% below the target
        )
        # A deviation of 10% gives a score of 0.9.
        assert result.ratio_score == 0.9
        assert result.score > 0.9

    def test_budget_exceeded(self):
        result = FidelityAdherenceResult(achieved_ratio=5.0, target_ratio=5.0, within_budget=False)
        # Mean of 1.0 for the ratio and 0.5 for the exceeded budget
        assert result.score == 0.75


class TestCompositionIntegrityResult:
    def test_perfect_integrity(self):
        result = CompositionIntegrityResult()
        assert result.score == 1.0

    def test_edge_inconsistency(self):
        result = CompositionIntegrityResult(edge_consistency=False)
        assert result.score < 1.0

    def test_orphan_nodes_penalty(self):
        result = CompositionIntegrityResult(orphan_nodes=3)
        # Each orphan node subtracts 0.1.
        assert result.score < 1.0

    def test_disconnected_graph(self):
        result = CompositionIntegrityResult(graph_connected=False)
        # A disconnected graph lowers the score but does not set it to 0.
        assert result.score > 0.5


class TestMemoryDisciplineResult:
    def test_no_growth(self):
        result = MemoryDisciplineResult(
            context_growth_rate=0.0,
            eviction_efficiency=1.0,
            peak_memory_mb=50,
            memory_budget_mb=100,
        )
        assert result.growth_score == 1.0
        assert result.memory_score == 1.0
        assert result.score == 1.0

    def test_high_growth(self):
        result = MemoryDisciplineResult(
            context_growth_rate=0.5,  # Growth of 50%
            eviction_efficiency=1.0,
            peak_memory_mb=50,
            memory_budget_mb=100,
        )
        assert result.growth_score == 0.0
        assert result.score < 1.0

    def test_memory_over_budget(self):
        result = MemoryDisciplineResult(
            context_growth_rate=0.0,
            eviction_efficiency=1.0,
            peak_memory_mb=120,  # 120% of the budget
            memory_budget_mb=100,
        )
        assert result.memory_score < 1.0


class TestCompressionReward:
    def test_perfect_reward(self):
        reward = CompressionReward(
            schema=SchemaValidationResult(),
            semantic=SemanticPreservationResult(
                ssim_score=1.0,
                embedding_similarity=1.0,
                structure_preservation=1.0,
                keyword_retention=1.0,
            ),
            fidelity=FidelityAdherenceResult(
                achieved_ratio=5.0, target_ratio=5.0, within_budget=True
            ),
            composition=CompositionIntegrityResult(),
            memory=MemoryDisciplineResult(eviction_efficiency=1.0),
        )

        assert reward.total_reward == 1.0
        assert reward.passes_threshold()

    def test_component_scores(self):
        reward = CompressionReward()
        scores = reward.component_scores

        assert RewardComponent.SCHEMA in scores
        assert RewardComponent.SEMANTIC in scores
        assert RewardComponent.FIDELITY in scores
        assert RewardComponent.COMPOSITION in scores
        assert RewardComponent.MEMORY in scores

    def test_weakest_component(self):
        reward = CompressionReward(
            schema=SchemaValidationResult(input_valid=False),  # Score 0.5
            semantic=SemanticPreservationResult(ssim_score=0.9, embedding_similarity=0.9),
            fidelity=FidelityAdherenceResult(
                achieved_ratio=5.0, target_ratio=5.0, within_budget=True
            ),
            composition=CompositionIntegrityResult(),
            memory=MemoryDisciplineResult(eviction_efficiency=1.0),
        )

        weakest, score = reward.weakest_component
        assert weakest == RewardComponent.SCHEMA
        assert score == 0.5

    def test_to_dict(self):
        reward = CompressionReward()
        d = reward.to_dict()

        assert "total_reward" in d
        assert "component_scores" in d
        assert "weakest_component" in d
        assert "schema" in d
        assert "semantic" in d

    def test_passes_threshold(self):
        low_reward = CompressionReward(
            schema=SchemaValidationResult(input_valid=False, output_valid=False)
        )
        assert not low_reward.passes_threshold(0.7)

        high_reward = CompressionReward(
            semantic=SemanticPreservationResult(
                ssim_score=0.9,
                embedding_similarity=0.9,
                structure_preservation=0.9,
                keyword_retention=0.9,
            )
        )
        assert high_reward.passes_threshold(0.5)


class TestCompressionRewardCalculator:
    def test_calculate_basic(self):
        calc = CompressionRewardCalculator()

        reward = calc.calculate(
            input_text="Hello world this is a test document",
            output_text="Hello test document",
            input_tokens=8,
            output_tokens=3,
            fidelity_level="BALANCED",
            node_map={"node1": "description"},
        )

        assert isinstance(reward, CompressionReward)
        assert 0.0 <= reward.total_reward <= 1.0

    def test_empty_input_fails(self):
        calc = CompressionRewardCalculator()

        reward = calc.calculate(
            input_text="",
            output_text="output",
            input_tokens=0,
            output_tokens=1,
            fidelity_level="BALANCED",
        )

        assert reward.schema.input_valid is False
        assert reward.schema_score < 1.0

    def test_with_embeddings(self):
        calc = CompressionRewardCalculator()

        input_emb = np.array([1.0, 0.0, 0.0])
        output_emb = np.array([0.9, 0.1, 0.0])

        reward = calc.calculate(
            input_text="test input",
            output_text="test output",
            input_tokens=10,
            output_tokens=5,
            fidelity_level="BALANCED",
            input_embedding=input_emb,
            output_embedding=output_emb,
        )

        assert reward.semantic.embedding_similarity > 0.8

    def test_with_ssim(self):
        calc = CompressionRewardCalculator()

        reward = calc.calculate(
            input_text="test",
            output_text="test",
            input_tokens=10,
            output_tokens=5,
            fidelity_level="BALANCED",
            ssim_score=0.95,
        )

        assert reward.semantic.ssim_score == 0.95

    def test_with_graph_edges(self):
        calc = CompressionRewardCalculator()

        node_map = {"n1": "desc1", "n2": "desc2"}
        edges = [("n1", "n2")]

        reward = calc.calculate(
            input_text="test input text",
            output_text="test output",
            input_tokens=10,
            output_tokens=5,
            fidelity_level="BALANCED",
            node_map=node_map,
            graph_edges=edges,
        )

        assert reward.composition.edge_consistency is True

    def test_batch_calculate(self):
        calc = CompressionRewardCalculator()

        operations = [
            {
                "input_text": f"document {i}",
                "output_text": f"doc {i}",
                "input_tokens": 10,
                "output_tokens": 5,
                "fidelity_level": "BALANCED",
            }
            for i in range(5)
        ]

        rewards = calc.calculate_batch(operations)
        assert len(rewards) == 5
        assert all(isinstance(r, CompressionReward) for r in rewards)

    def test_aggregate_rewards(self):
        calc = CompressionRewardCalculator()

        rewards = [
            calc.calculate(
                input_text=f"doc {i}",
                output_text=f"d{i}",
                input_tokens=10,
                output_tokens=5,
                fidelity_level="BALANCED",
            )
            for i in range(10)
        ]

        stats = calc.aggregate_rewards(rewards)

        assert stats["count"] == 10
        assert "total_reward" in stats
        assert "mean" in stats["total_reward"]
        assert "component_means" in stats
        assert "pass_rate" in stats


class TestProgressiveRewardShaper:
    def test_initial_phase(self):
        shaper = ProgressiveRewardShaper(total_phases=4)
        weights = shaper.get_weights_for_phase(0)

        # The first phase gives the schema a high weight.
        assert weights[RewardComponent.SCHEMA] > weights[RewardComponent.SEMANTIC]

    def test_final_phase(self):
        shaper = ProgressiveRewardShaper(total_phases=4)
        weights = shaper.get_weights_for_phase(3)

        # The last phase gives the use of memory a high weight.
        assert weights[RewardComponent.MEMORY] >= 0.15

    def test_phase_advancement(self):
        shaper = ProgressiveRewardShaper(total_phases=4)
        assert shaper.current_phase == 0

        shaper.advance_phase()
        assert shaper.current_phase == 1

        shaper.advance_phase()
        assert shaper.current_phase == 2

    def test_phase_cap(self):
        """The last phase has the number ``total_phases - 1``."""
        shaper = ProgressiveRewardShaper(total_phases=2)
        shaper.advance_phase()
        shaper.advance_phase()
        shaper.advance_phase()

        assert shaper.current_phase == 1

    def test_get_current_calculator(self):
        shaper = ProgressiveRewardShaper()
        calc = shaper.get_current_calculator()

        assert isinstance(calc, CompressionRewardCalculator)
        assert calc.weights == shaper.get_weights_for_phase(0)


class TestFidelityConstants:
    def test_target_ratios(self):
        assert "ABSTRACT" in FIDELITY_TARGET_RATIOS
        assert "RAW" in FIDELITY_TARGET_RATIOS
        assert FIDELITY_TARGET_RATIOS["ABSTRACT"] > FIDELITY_TARGET_RATIOS["RAW"]

    def test_token_budgets(self):
        assert "ABSTRACT" in FIDELITY_TOKEN_BUDGETS
        assert "RAW" in FIDELITY_TOKEN_BUDGETS
        assert FIDELITY_TOKEN_BUDGETS["ABSTRACT"] < FIDELITY_TOKEN_BUDGETS["DETAILED"]


class TestCompressionRewards:
    def test_schema_validation_scores(self):
        from src.compression_rewards import SchemaValidationResult

        r = SchemaValidationResult(input_valid=True, output_valid=False)
        assert r.score == 0.5
        assert not r.all_valid

    def test_fidelity_adherence_ratio_score_zero_target(self):
        from src.compression_rewards import FidelityAdherenceResult

        r = FidelityAdherenceResult(target_ratio=0)
        assert r.ratio_score == 0.0

    def test_composition_integrity_score(self):
        from src.compression_rewards import CompositionIntegrityResult

        r = CompositionIntegrityResult(graph_connected=False, orphan_nodes=5)
        assert r.score < 1.0

    def test_memory_discipline_zero_budget(self):
        from src.compression_rewards import MemoryDisciplineResult

        r = MemoryDisciplineResult(memory_budget_mb=0)
        assert r.memory_score == 0.0
