"""Recommend a fidelity level for reading nodes of a compressed document.

The recommendation follows fixed rules. Each use case has a default level. The token budget, the
query complexity and the model can change it.
"""

from enum import Enum
from typing import Any
from dataclasses import dataclass

from .semantic_compressor import FidelityLevel


class UseCase(str, Enum):
    """Supported use cases for reading content."""

    QUICK_SUMMARY = "quick_summary"
    TOPIC_OVERVIEW = "topic_overview"
    ENTITY_EXTRACTION = "entity_extraction"
    QUESTION_ANSWERING = "question_answering"
    DETAILED_ANALYSIS = "detailed_analysis"
    EXACT_QUOTES = "exact_quotes"
    CODE_REVIEW = "code_review"
    FACT_VERIFICATION = "fact_verification"


@dataclass
class FidelityRecommendation:
    """A recommended level with its reasoning, token estimate and alternatives."""

    recommended_level: FidelityLevel
    confidence: float  # 0.5 to 1.0
    reasoning: str
    token_estimate: int
    alternatives: list[dict[str, Any]]  # The next lower and the next higher level


class FidelityAdvisor:
    """Recommend a fidelity level from the use case, token budget, query complexity and model.

    Example:
        >>> advisor = FidelityAdvisor()
        >>> rec = advisor.recommend(
        ...     use_case=UseCase.QUESTION_ANSWERING,
        ...     num_nodes=5,
        ...     token_budget=300
        ... )
        >>> print(rec.recommended_level.name)
        STRUCTURE
        >>> print(rec.token_estimate)
        250
    """

    # Estimated tokens per node. The size of a node varies, most of all for RAW.
    TOKENS_PER_NODE = {
        FidelityLevel.ABSTRACT: 10,
        FidelityLevel.OUTLINE: 30,
        FidelityLevel.STRUCTURE: 50,
        FidelityLevel.DETAILED: 100,
        FidelityLevel.RAW: 200,
    }

    USE_CASE_DEFAULTS = {
        UseCase.QUICK_SUMMARY: FidelityLevel.ABSTRACT,
        UseCase.TOPIC_OVERVIEW: FidelityLevel.OUTLINE,
        UseCase.ENTITY_EXTRACTION: FidelityLevel.STRUCTURE,
        UseCase.QUESTION_ANSWERING: FidelityLevel.DETAILED,
        UseCase.DETAILED_ANALYSIS: FidelityLevel.DETAILED,
        UseCase.EXACT_QUOTES: FidelityLevel.RAW,
        UseCase.CODE_REVIEW: FidelityLevel.RAW,
        UseCase.FACT_VERIFICATION: FidelityLevel.RAW,
    }

    def recommend(
        self,
        use_case: UseCase,
        num_nodes: int,
        token_budget: int | None = None,
        query_complexity: str = "medium",
        model: str | None = None,
    ) -> FidelityRecommendation:
        """Recommend a fidelity level.

        If not even ABSTRACT fits the token budget, ABSTRACT is returned and the reasoning says so.

        Args:
            use_case: What the user wants to do with the content
            num_nodes: Number of nodes to read
            token_budget: Maximum number of tokens, or None for no limit
            query_complexity: "simple", "medium" or "complex". "complex" raises the level by one if
                the budget allows it
            model: Model name. Names with "opus" or "gpt-5.4" lower the level by one. Names with
                "gemini" raise it by one for complex queries if the budget allows it
        """
        default_level = self.USE_CASE_DEFAULTS.get(use_case, FidelityLevel.STRUCTURE)

        default_tokens = self.TOKENS_PER_NODE[default_level] * num_nodes

        recommended_level = default_level
        reasoning_parts = []

        if token_budget and default_tokens > token_budget:
            # Use the highest level that fits the budget.
            for level in [
                FidelityLevel.DETAILED,
                FidelityLevel.STRUCTURE,
                FidelityLevel.OUTLINE,
                FidelityLevel.ABSTRACT,
            ]:
                level_tokens = self.TOKENS_PER_NODE[level] * num_nodes
                if level_tokens <= token_budget:
                    recommended_level = level
                    reasoning_parts.append(
                        f"Lowered from {default_level.name} to fit the budget of {token_budget} tokens"
                    )
                    break
            else:
                recommended_level = FidelityLevel.ABSTRACT
                reasoning_parts.append(
                    f"Even the lowest level, ABSTRACT, exceeds the budget of {token_budget} tokens"
                )
        else:
            reasoning_parts.append(
                f"The default level for '{use_case.value}' is {default_level.name}"
            )

        def next_level_within_budget() -> FidelityLevel | None:
            level = self._upgrade_level(recommended_level)
            if level is None or not token_budget:
                return level
            return level if self.TOKENS_PER_NODE[level] * num_nodes <= token_budget else None

        if query_complexity == "complex":
            upgraded = next_level_within_budget()
            if upgraded is not None:
                recommended_level = upgraded
                reasoning_parts.append("Raised by one level because the query is complex")

        if model:
            model_name = model.lower()
            if ("opus" in model_name or "gpt-5.4" in model_name) and recommended_level not in {
                FidelityLevel.ABSTRACT,
                FidelityLevel.RAW,
            }:
                downgraded = self._downgrade_level(recommended_level)
                if downgraded is not None:
                    recommended_level = downgraded
                    reasoning_parts.append(
                        f"Lowered by one level because of the price of the model '{model}'"
                    )
            elif "gemini" in model_name and query_complexity == "complex":
                upgraded = next_level_within_budget()
                if upgraded is not None:
                    recommended_level = upgraded
                    reasoning_parts.append(
                        f"Raised by one level because '{model}' has a large context window"
                    )

        if default_level is FidelityLevel.RAW and recommended_level is not FidelityLevel.RAW:
            reasoning_parts.append(
                f"{recommended_level.name} does not contain the original text, which this use case "
                "needs. Read fewer nodes at RAW instead"
            )

        confidence = self._calculate_confidence(
            use_case, recommended_level, default_level, token_budget, num_nodes
        )

        alternatives = self._generate_alternatives(recommended_level, num_nodes, token_budget)

        reasoning = ". ".join(reasoning_parts) + "."
        token_estimate = self.TOKENS_PER_NODE[recommended_level] * num_nodes

        return FidelityRecommendation(
            recommended_level=recommended_level,
            confidence=confidence,
            reasoning=reasoning,
            token_estimate=token_estimate,
            alternatives=alternatives,
        )

    def _upgrade_level(self, current: FidelityLevel) -> FidelityLevel | None:
        """Return the next higher level, or None for RAW."""
        upgrades = {
            FidelityLevel.ABSTRACT: FidelityLevel.OUTLINE,
            FidelityLevel.OUTLINE: FidelityLevel.STRUCTURE,
            FidelityLevel.STRUCTURE: FidelityLevel.DETAILED,
            FidelityLevel.DETAILED: FidelityLevel.RAW,
        }
        return upgrades.get(current)

    def _downgrade_level(self, current: FidelityLevel) -> FidelityLevel | None:
        """Return the next lower level, or None for ABSTRACT."""
        downgrades = {
            FidelityLevel.RAW: FidelityLevel.DETAILED,
            FidelityLevel.DETAILED: FidelityLevel.STRUCTURE,
            FidelityLevel.STRUCTURE: FidelityLevel.OUTLINE,
            FidelityLevel.OUTLINE: FidelityLevel.ABSTRACT,
        }
        return downgrades.get(current)

    def _calculate_confidence(
        self,
        use_case: UseCase,
        recommended: FidelityLevel,
        default: FidelityLevel,
        token_budget: int | None,
        num_nodes: int,
    ) -> float:
        """Return a confidence between 0.5 and 1.0, calculated from fixed amounts."""
        confidence = 1.0

        if recommended != default:
            confidence -= 0.2

        if token_budget:
            recommended_tokens = self.TOKENS_PER_NODE[recommended] * num_nodes
            if recommended_tokens > token_budget * 0.9:
                confidence -= 0.1

        # These use cases have one clearly suitable level.
        if use_case in [UseCase.QUICK_SUMMARY, UseCase.EXACT_QUOTES]:
            confidence += 0.1

        return max(0.5, min(1.0, confidence))

    def _generate_alternatives(
        self,
        recommended: FidelityLevel,
        num_nodes: int,
        token_budget: int | None,
    ) -> list[dict[str, Any]]:
        """Return the next lower level, and the next higher level if it fits the budget."""
        alternatives = []

        lower = self._downgrade_level(recommended)
        if lower:
            lower_tokens = self.TOKENS_PER_NODE[lower] * num_nodes
            savings = self.TOKENS_PER_NODE[recommended] * num_nodes - lower_tokens
            alternatives.append(
                {
                    # modulate_region accepts the name of a level, not its number.
                    "level": lower.name,
                    "level_value": lower.value,
                    "tokens": lower_tokens,
                    "trade_off": f"Saves {savings} tokens, but shows less detail",
                }
            )

        higher = self._upgrade_level(recommended)
        if higher:
            higher_tokens = self.TOKENS_PER_NODE[higher] * num_nodes
            cost = higher_tokens - self.TOKENS_PER_NODE[recommended] * num_nodes

            if not token_budget or higher_tokens <= token_budget:
                alternatives.append(
                    {
                        "level": higher.name,
                        "level_value": higher.value,
                        "tokens": higher_tokens,
                        "trade_off": f"Uses {cost} more tokens, but shows more detail",
                    }
                )

        return alternatives

    def estimate_tokens(self, fidelity_level: FidelityLevel, num_nodes: int) -> int:
        """Return the estimated number of tokens for nodes at a fidelity level.

        Example:
            >>> FidelityAdvisor().estimate_tokens(FidelityLevel.DETAILED, 5)
            500
        """
        return self.TOKENS_PER_NODE[fidelity_level] * num_nodes


def recommend_fidelity(
    use_case: str,
    num_nodes: int,
    token_budget: int | None = None,
    query_complexity: str = "medium",
) -> dict[str, Any]:
    """Recommend a fidelity level for the name of a use case.

    Args:
        use_case: Name of the use case, for example "question_answering". An unknown name is
            treated as "question_answering"
        num_nodes: Number of nodes to read
        token_budget: Maximum number of tokens, or None for no limit
        query_complexity: "simple", "medium" or "complex"

    Returns:
        Dictionary with the recommendation. "recommended_level" is the number of the level

    Example:
        >>> result = recommend_fidelity("question_answering", 3)
        >>> print(result["token_estimate"])
        300
    """
    advisor = FidelityAdvisor()

    try:
        use_case_enum = UseCase(use_case)
    except ValueError:
        use_case_enum = UseCase.QUESTION_ANSWERING

    rec = advisor.recommend(use_case_enum, num_nodes, token_budget, query_complexity)

    return {
        "recommended_level": rec.recommended_level.value,
        "confidence": rec.confidence,
        "reasoning": rec.reasoning,
        "token_estimate": rec.token_estimate,
        "alternatives": rec.alternatives,
    }
