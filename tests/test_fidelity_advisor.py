"""Recommendations of a fidelity level for a token budget."""

import pytest

from src.fidelity_advisor import FidelityAdvisor, UseCase
from src.semantic_compressor import FidelityLevel


@pytest.mark.parametrize("use_case", list(UseCase))
def test_lowest_level_is_recommended_if_no_level_fits(use_case):
    result = FidelityAdvisor().recommend(use_case, num_nodes=100, token_budget=1)
    assert result.recommended_level is FidelityLevel.ABSTRACT
    assert "1 tokens" in result.reasoning
    assert "exceeds" in result.reasoning


@pytest.mark.parametrize("model", [None, "gemini-3.5-pro", "claude-opus-5"])
@pytest.mark.parametrize("use_case", list(UseCase))
def test_recommendation_stays_within_a_budget_that_some_level_fits(use_case, model):
    advisor = FidelityAdvisor()
    for tokens in advisor.TOKENS_PER_NODE.values():
        budget = tokens * 10
        result = advisor.recommend(use_case, 10, budget, query_complexity="complex", model=model)
        assert result.token_estimate <= budget
