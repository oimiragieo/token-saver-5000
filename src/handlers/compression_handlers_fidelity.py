"""Handler of the recommend_fidelity tool."""

import json
from typing import Any

from ..fidelity_advisor import FidelityAdvisor, UseCase
from ..types import HandlerContext
from .compression_handlers_common import logger


async def handle_recommend_fidelity(context: HandlerContext, args: dict[str, Any]) -> str:
    """Recommend a fidelity level for a use case and a number of nodes.

    Args:
        context: Server context (not used)
        args: Tool arguments ``use_case``, ``num_nodes`` and optionally ``token_budget`` and
            ``query_complexity``

    Returns:
        JSON with the recommended level, the reasoning, a token estimate and alternatives

    Raises:
        ValueError: If an argument is invalid
    """
    use_case_str = args["use_case"]
    num_nodes = args["num_nodes"]
    token_budget = args.get("token_budget")
    query_complexity = args.get("query_complexity", "medium")

    if num_nodes < 1:
        raise ValueError(
            f"num_nodes must be at least 1, got {num_nodes}\n"
            "Specify how many nodes you plan to retrieve."
        )

    if num_nodes > 1000:
        raise ValueError(f"num_nodes is too high ({num_nodes})\n" "The maximum is 1000.")

    if token_budget is not None:
        if token_budget < 10:
            raise ValueError(
                f"token_budget is too low ({token_budget})\n"
                "ABSTRACT needs about 10 tokens per node. "
                f"Use at least {num_nodes * 10} tokens for {num_nodes} nodes."
            )

        if token_budget > 1_000_000:
            raise ValueError(
                f"token_budget is too high ({token_budget:,})\n" "The maximum is 1,000,000."
            )

    if query_complexity not in ["simple", "medium", "complex"]:
        raise ValueError(
            f"query_complexity must be 'simple', 'medium', or 'complex', got '{query_complexity}'\n"
            "The default is 'medium'."
        )

    try:
        use_case_enum = UseCase(use_case_str)
    except ValueError as error:
        valid_cases = [case.value for case in UseCase]
        raise ValueError(
            f"Unknown use_case: '{use_case_str}'\nValid options: {', '.join(valid_cases)}"
        ) from error

    logger.info(
        f"Recommending fidelity for use_case={use_case_str}, "
        f"num_nodes={num_nodes}, budget={token_budget}, complexity={query_complexity}"
    )

    advisor = FidelityAdvisor()
    rec = advisor.recommend(use_case_enum, num_nodes, token_budget, query_complexity)

    # The name of the level is returned because modulate_region does not accept the number.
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
