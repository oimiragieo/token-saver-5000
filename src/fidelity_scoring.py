"""Score a compression from 0 to 1 by the similarity of the embeddings before and after it."""

from collections.abc import Callable

import numpy as np


def compute_fidelity_score(
    original_text: str,
    compressed_text: str,
    encode_fn: Callable[[list[str]], np.ndarray],
) -> float:
    """Return the cosine similarity of the embeddings of two texts, limited to 0 through 1.

    The score estimates how much of the meaning is preserved. It is 1.0 if both texts are empty and
    0.0 if only one is empty.

    Args:
        original_text: The text before compression
        compressed_text: The text after compression
        encode_fn: Function that returns one embedding for each text
    """
    if not original_text and not compressed_text:
        return 1.0

    if not original_text or not compressed_text:
        return 0.0

    embeddings = encode_fn([original_text, compressed_text])

    emb_orig = embeddings[0]
    emb_comp = embeddings[1]

    norm_orig = np.linalg.norm(emb_orig)
    norm_comp = np.linalg.norm(emb_comp)

    if norm_orig == 0 or norm_comp == 0:
        return 0.0

    similarity = float(np.dot(emb_orig, emb_comp) / (norm_orig * norm_comp))
    return max(0.0, min(1.0, similarity))
