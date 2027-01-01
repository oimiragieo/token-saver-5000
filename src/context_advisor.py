"""Recommend models, documents to remove and a strategy from the token counts of all documents."""

from typing import List

# Context window sizes in tokens by model.
MODEL_CONTEXT_WINDOWS = {
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-3.5-turbo": 16_385,
    "claude-3.5-sonnet": 200_000,
    "claude-3-opus": 200_000,
    "claude-3-haiku": 200_000,
    "gemini-1.5-pro": 2_000_000,
    "gemini-1.5-flash": 1_000_000,
    "llama-3.1-405b": 128_000,
    "llama-3.1-70b": 128_000,
    "mistral-large": 128_000,
    "deepseek-v3": 128_000,
}


def advise_context(
    doc_stats: List[dict],
    safety_margin: float = 0.75,
) -> dict:
    """Recommend how to fit a set of documents into a context window.

    Args:
        doc_stats: List of {"doc_id": str, "tokens": int, "importance": float}
        safety_margin: Fraction of a context window that the documents may use

    Returns:
        Dictionary with the total number of tokens, the models whose context window holds the
        uncompressed documents (recommended_models), all documents by ascending importance
        (prune_first), the recommended strategy and the share of each document (token_breakdown)
    """
    if not doc_stats:
        return {
            "total_tokens": 0,
            "recommended_models": list(MODEL_CONTEXT_WINDOWS.keys()),
            "prune_first": [],
            "strategy": (
                "There are no documents. Ingest a document with ingest_context to get "
                "recommendations."
            ),
            "token_breakdown": [],
        }

    total_tokens = sum(d["tokens"] for d in doc_stats)

    recommended = []
    for model, window in sorted(MODEL_CONTEXT_WINDOWS.items(), key=lambda x: x[1]):
        usable = int(window * safety_margin)
        if total_tokens <= usable:
            recommended.append(
                {
                    "model": model,
                    "context_window": window,
                    "usable_tokens": usable,
                    "utilization": round(total_tokens / usable * 100, 1),
                }
            )

    sorted_docs = sorted(doc_stats, key=lambda d: d.get("importance", 0))
    prune_first = [
        {
            "doc_id": d["doc_id"],
            "tokens": d["tokens"],
            "importance": d.get("importance", 0),
            "savings_percent": (
                round(d["tokens"] / total_tokens * 100, 1) if total_tokens > 0 else 0
            ),
        }
        for d in sorted_docs
    ]

    if total_tokens < 8_000:
        strategy = (
            "The documents are small. Compression is optional for the models in recommended_models."
        )
    elif total_tokens < 32_000:
        strategy = (
            "The documents have a moderate size. Send them uncompressed to a model in "
            "recommended_models, or compress them with the balanced profile for a smaller context "
            "window."
        )
    elif total_tokens < 128_000:
        strategy = (
            "The documents are large. Send them uncompressed to a model in recommended_models, or "
            "compress them with a skeleton_ratio of 0.2 or less for a smaller context window."
        )
    elif total_tokens < 500_000:
        strategy = (
            "The documents are very large. recommended_models lists the models that can hold them "
            "uncompressed. For other models, use the headline level of get_multi_level_skeleton."
        )
    else:
        strategy = (
            "The documents are larger than the context window of most listed models. Use the "
            "headline level of get_multi_level_skeleton, and find the nodes for a query with "
            "prune_by_relevance. recommended_models lists the models that can hold the documents "
            "uncompressed."
        )

    return {
        "total_tokens": total_tokens,
        "recommended_models": recommended,
        "prune_first": prune_first,
        "strategy": strategy,
        "token_breakdown": [
            {
                "doc_id": d["doc_id"],
                "tokens": d["tokens"],
                "percent": round(d["tokens"] / total_tokens * 100, 1),
            }
            for d in sorted(doc_stats, key=lambda d: d["tokens"], reverse=True)
        ],
    }
