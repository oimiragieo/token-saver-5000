"""Create prompts with which a client can ask its language model to rewrite a text.

The server itself does not call a language model.
"""

from typing import List, Optional


def _estimate_tokens(text: str) -> int:
    """Estimate the number of tokens as one token for four characters."""
    return max(0, len(text) // 4)


def generate_rewrite_prompt(
    original_text: str,
    target_ratio: float = 0.5,
    preserve_keywords: Optional[List[str]] = None,
) -> dict:
    """Return a system instruction and a user prompt that ask a model to shorten a text.

    Args:
        original_text: The text to shorten
        target_ratio: Desired length as a fraction of the original length, from 0 to 1
        preserve_keywords: Words that the model must keep unchanged
    """
    original_tokens = _estimate_tokens(original_text)
    target_tokens = int(original_tokens * target_ratio)

    keyword_instruction = ""
    if preserve_keywords:
        kw_list = ", ".join(preserve_keywords)
        keyword_instruction = f"\n- Preserve these keywords exactly: {kw_list}"

    system_instruction = (
        "You compress text. Rewrite the following text to be more concise "
        "while preserving all key information, relationships, and technical accuracy.\n"
        "Rules:\n"
        f"- Target approximately {target_tokens} tokens (currently {original_tokens} tokens)\n"
        "- Preserve all factual claims and technical details\n"
        "- Maintain logical structure and relationships\n"
        "- Remove redundancy, filler words, and unnecessary elaboration\n"
        "- Keep domain-specific terminology intact"
        f"{keyword_instruction}"
    )

    user_prompt = (
        f"Compress the following text to approximately {target_ratio:.0%} of its original length:\n\n"
        f"{original_text}"
    )

    return {
        "system_instruction": system_instruction,
        "user_prompt": user_prompt,
        "original_token_count": original_tokens,
        "target_token_count": target_tokens,
        "target_ratio": target_ratio,
    }
