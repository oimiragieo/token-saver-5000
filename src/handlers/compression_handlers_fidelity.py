"""Recommendation endpoint for a requested use case and token budget."""

import json
from typing import Any, Dict

from ..fidelity_advisor import FidelityAdvisor, UseCase
from ..types import HandlerContext
from .compression_handlers_common import logger


async def handle_recommend_fidelity(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle recommend_fidelity tool call (NEW in v0.4.1).

    Args:
        context: Server context dict (not used but required for handler signature)
        args: Tool arguments containing use_case, num_nodes, optional token_budget and query_complexity

    Returns:
        JSON string with fidelity recommendation, reasoning, token estimate, and alternatives

    Raises:
        ValueError: If validation fails

    Example:
        >>> handle_recommend_fidelity(
        ...     {"use_case": "question_answering", "num_nodes": 3, "token_budget": 200},
        ...     context
        ... )
        '{"recommended_level": "STRUCTURE", "confidence": 0.9, ...}'
    """
    use_case_str = args["use_case"]
    num_nodes = args["num_nodes"]
    token_budget = args.get("token_budget")
    query_complexity = args.get("query_complexity", "medium")

    # Validation
    if num_nodes < 1:
        raise ValueError(
            f"num_nodes must be at least 1, got {num_nodes}\n"
            "Tip: Specify how many nodes you plan to retrieve"
        )

    if num_nodes > 1000:
        raise ValueError(
            f"num_nodes is very high ({num_nodes})\n"
            "Tip: Consider retrieving fewer nodes for better token efficiency.\n"
            "   Most queries work well with 3-10 nodes."
        )

    if token_budget is not None:
        if token_budget < 10:
            raise ValueError(
                f"token_budget is too low ({token_budget})\n"
                "Tip: Even ABSTRACT fidelity needs ~10 tokens per node.\n"
                f"   For {num_nodes} nodes, minimum budget: {num_nodes * 10} tokens"
            )

        if token_budget > 1_000_000:
            raise ValueError(
                f"token_budget is very high ({token_budget:,})\n"
                "Tip: Most use cases work well with 100-10,000 token budgets."
            )

    if query_complexity not in ["simple", "medium", "complex"]:
        raise ValueError(
            f"query_complexity must be 'simple', 'medium', or 'complex', got '{query_complexity}'\n"
            "Tip: Use 'medium' if unsure"
        )

    # Convert string to enum
    try:
        use_case_enum = UseCase(use_case_str)
    except ValueError:
        valid_cases = [case.value for case in UseCase]
        raise ValueError(
            f"Unknown use_case: '{use_case_str}'\n" f"[TIP] Valid options: {', '.join(valid_cases)}"
        )

    # Get recommendation
    logger.info(
        f"Recommending fidelity for use_case={use_case_str}, "
        f"num_nodes={num_nodes}, budget={token_budget}, complexity={query_complexity}"
    )

    advisor = FidelityAdvisor()
    rec = advisor.recommend(use_case_enum, num_nodes, token_budget, query_complexity)

    # Format response. recommended_level is the enum NAME (e.g. "DETAILED") —
    # modulate_region's fidelity_level takes the label, not the integer. The
    # pre-fix code emitted .value, so the usage_tip told agents to pass
    # fidelity_level='5', which modulate_region rejects (#92; codex production
    # dogfood, 2026-06-12). The numeric level stays available alongside.
    response = {
        "recommended_level": rec.recommended_level.name,
        "recommended_level_value": rec.recommended_level.value,
        "confidence": rec.confidence,
        "reasoning": rec.reasoning,
        "token_estimate": rec.token_estimate,
        "alternatives": rec.alternatives,
        "usage_tip": (
            f"Use modulate_region with fidelity_level='{rec.recommended_level.name}' "
            f"to retrieve {num_nodes} nodes (~{rec.token_estimate} tokens)"
        ),
    }

    return json.dumps(response, indent=2)
