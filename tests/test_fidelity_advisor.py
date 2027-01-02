"""Recommendations of a fidelity level for a token budget."""

import pytest

from src.model_optimizer import optimize_for_model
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


_NEEDS_ORIGINAL_TEXT = [UseCase.EXACT_QUOTES, UseCase.CODE_REVIEW, UseCase.FACT_VERIFICATION]


@pytest.mark.parametrize("use_case", _NEEDS_ORIGINAL_TEXT)
@pytest.mark.parametrize("model", ["claude-opus-4.6", "gpt-5.4", "gemini-2.5-pro"])
def test_tasks_that_need_the_original_text_get_it_for_every_model(use_case, model):
    """Without a budget in the call, the price of the model must not lead to an extract."""
    result = optimize_for_model(
        text="The timeout is 30 seconds. " * 100, model=model, use_case=use_case, num_nodes=5
    )
    assert result["recommended_fidelity"]["recommended_level"] == "RAW"


@pytest.mark.parametrize("use_case", _NEEDS_ORIGINAL_TEXT)
def test_a_small_budget_gives_a_warning_if_the_task_needs_the_original_text(use_case):
    lowered = FidelityAdvisor().recommend(use_case, num_nodes=5, token_budget=300)
    assert lowered.recommended_level is FidelityLevel.STRUCTURE
    assert "does not contain the original text" in lowered.reasoning

    fits = FidelityAdvisor().recommend(use_case, num_nodes=1, token_budget=300)
    assert "original text" not in fits.reasoning
