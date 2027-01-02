"""Tests for the scores by marginal information gain (COMI, arXiv 2602.01719)."""

from __future__ import annotations

from src.token_refiner import MIGConfig, MIGScorer, TokenRefiner


class TestMIGConfig:
    def test_mig_config_defaults(self):
        cfg = MIGConfig()
        assert cfg.lambda_redundancy == 0.5

    def test_mig_config_custom(self):
        cfg = MIGConfig(lambda_redundancy=0.8)
        assert cfg.lambda_redundancy == 0.8


class TestMIGScorer:
    def test_mig_scorer_returns_pairs(self):
        scorer = MIGScorer()
        tokens = ["python", "weather", "algorithm"]
        result = scorer.score_tokens_mig(tokens, query="python")
        assert isinstance(result, list)
        for item in result:
            assert len(item) == 2
            assert isinstance(item[0], str)
            assert isinstance(item[1], float)

    def test_mig_empty_tokens(self):
        scorer = MIGScorer()
        result = scorer.score_tokens_mig([], query="anything")
        assert result == []

    def test_mig_single_token(self):
        scorer = MIGScorer()
        result = scorer.score_tokens_mig(["python"], query="python")
        assert len(result) == 1
        token, score = result[0]
        assert token == "python"
        assert 0.0 <= score <= 1.0

    def test_mig_relevance_scores_query_tokens_higher(self):
        scorer = MIGScorer()
        tokens = ["python", "programming", "sunny", "weather"]
        result = scorer.score_tokens_mig(tokens, query="python programming")
        score_map = dict(result)
        relevant_avg = (score_map["python"] + score_map["programming"]) / 2
        irrelevant_avg = (score_map["sunny"] + score_map["weather"]) / 2
        assert relevant_avg > irrelevant_avg

    def test_mig_preserves_protected_patterns(self):
        """Numbers and identifiers get the highest score, so they are kept."""
        scorer = MIGScorer()
        tokens = ["42", "my_variable", "normal_word"]
        result = scorer.score_tokens_mig(tokens, query="something")
        score_map = dict(result)
        assert score_map["42"] == 1.0
        assert score_map["my_variable"] == 1.0

    def test_mig_scores_in_range(self):
        scorer = MIGScorer()
        tokens = ["the", "cat", "sat", "on", "the", "mat"]
        result = scorer.score_tokens_mig(tokens, query="feline")
        for _, score in result:
            assert 0.0 <= score <= 1.0, f"Score {score} out of range"

    def test_mig_token_count_preserved(self):
        scorer = MIGScorer()
        tokens = ["alpha", "beta", "gamma", "delta", "epsilon"]
        result = scorer.score_tokens_mig(tokens, query="test")
        assert len(result) == len(tokens)

    def test_mig_token_identity_preserved(self):
        scorer = MIGScorer()
        tokens = ["first", "second", "third"]
        result = scorer.score_tokens_mig(tokens, query="first")
        out_tokens = [t for t, _ in result]
        assert out_tokens == tokens


class TestTokenRefinerMIG:
    def test_refiner_scoring_mode_default_is_heuristic(self):
        refiner = TokenRefiner()
        assert refiner.scoring_mode == "heuristic"

    def test_refiner_with_mig_and_query(self):
        refiner = TokenRefiner(scoring_mode="mig")
        text = "the python interpreter is fast the python code is efficient"
        result = refiner.refine(text, target_ratio=0.7, query="python speed")
        assert result.refined_text != ""
        assert result.original_tokens > 0

    def test_refiner_backward_compat(self):
        refiner = TokenRefiner()
        text = "the cat sat on the mat the cat ran away"
        result = refiner.refine(text, target_ratio=0.7)
        assert result.original_tokens > 0
        assert isinstance(result.refined_text, str)

    def test_refiner_mig_mode_no_query_falls_back(self):
        """The mode "mig" uses the heuristic scores if there is no query."""
        refiner = TokenRefiner(scoring_mode="mig")
        text = "the python code is fast and efficient"
        result = refiner.refine(text, target_ratio=0.7)
        assert isinstance(result.refined_text, str)

    def test_refiner_mig_config_accepted(self):
        cfg = MIGConfig(lambda_redundancy=0.8)
        refiner = TokenRefiner(scoring_mode="mig", mig_config=cfg)
        assert refiner.mig_config is not None
        assert refiner.mig_config.lambda_redundancy == 0.8

    def test_mig_falls_back_without_query(self):
        scorer = MIGScorer()
        tokens = ["alpha", "beta", "gamma"]
        result = scorer.score_tokens_mig(tokens, query="")
        assert len(result) == len(tokens)
        for _, score in result:
            assert 0.0 <= score <= 1.0


def test_zero_vectors_in_mig_do_not_trigger_uniform_fallback():
    import numpy as np
    import pytest

    pytest.importorskip("sklearn")
    scorer = MIGScorer()
    with np.errstate(invalid="raise", divide="raise"):
        scores = scorer._score_tfidf_mig(["!", "cat", "cat", "other", "other"], "cat", {0})
    assert scores == [("!", 1), ("cat", 1), ("cat", 1), ("other", 0.5), ("other", 0.01)]


def test_short_words_with_a_meaning_survive_without_a_query():
    text = "There is no way to go on if we do it as an ox would."

    refined = TokenRefiner(scoring_mode="mig").refine(text, target_ratio=0.1).refined_text

    assert " no " in refined and " ox " in refined
