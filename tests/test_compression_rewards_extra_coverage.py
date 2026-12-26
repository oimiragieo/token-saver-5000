"""compression rewards — consolidated from coverage_boost1-4/4b (backlog N10 re-filing).

Moved verbatim (byte-for-byte class bodies); nothing reworded.
"""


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
