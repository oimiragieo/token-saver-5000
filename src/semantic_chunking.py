"""Splits text into chunks where the topic changes.

A new chunk starts where the embeddings of two consecutive sentences are not similar.
"""

from typing import Callable, List, Optional

import numpy as np


def _word_token_count(text: str) -> int:
    """Count the words as an estimate of the number of tokens."""
    return len(text.split())


def detect_semantic_boundaries(
    sentences: List[str],
    encode_fn: Callable[[List[str]], np.ndarray],
    threshold: float = 0.5,
) -> List[int]:
    """Find the positions where the topic changes.

    Args:
        sentences: List of sentences
        encode_fn: Function that encodes texts to embeddings
        threshold: A boundary is placed where the cosine similarity of two consecutive sentences is
            below this value

    Returns:
        Indices of the sentences that start a new chunk
    """
    if len(sentences) <= 1:
        return []

    embeddings = encode_fn(sentences)
    boundaries = []

    for i in range(1, len(sentences)):
        a = embeddings[i - 1]
        b = embeddings[i]
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            sim = 0.0
        else:
            sim = float(np.dot(a, b) / (norm_a * norm_b))

        if sim < threshold:
            boundaries.append(i)

    return boundaries


def chunk_by_semantics(
    sentences: List[str],
    encode_fn: Callable[[List[str]], np.ndarray],
    threshold: float = 0.5,
    max_chunk_size: int = 512,
    token_count_fn: Optional[Callable[[str], int]] = None,
) -> List[List[str]]:
    """Group consecutive sentences or paragraphs about the same topic.

    A new chunk starts where the similarity drops below ``threshold`` or where the chunk would
    exceed ``max_chunk_size`` tokens. Without the size limit, a long document about one topic would
    become a single chunk, and a skeleton or search could not select parts of it.

    Args:
        sentences: List of sentences or paragraphs.
        encode_fn: Function that encodes texts to embeddings.
        threshold: Similarity below which a new chunk starts.
        max_chunk_size: Maximum number of tokens per chunk. A longer sentence or paragraph becomes
            a chunk of its own.
        token_count_fn: Function that counts tokens (default: number of words).

    Returns:
        List of chunks (each chunk is a list of sentences).
    """
    if not sentences:
        return []

    counter = token_count_fn or _word_token_count

    boundaries = detect_semantic_boundaries(sentences, encode_fn, threshold)
    boundary_set = set(boundaries)

    chunks: List[List[str]] = []
    current_chunk: List[str] = []
    current_tokens = 0

    for i, sentence in enumerate(sentences):
        sent_tokens = counter(sentence)

        if i in boundary_set and current_chunk:
            chunks.append(current_chunk)
            current_chunk = []
            current_tokens = 0

        # The caller splits a single sentence or paragraph that is above the limit.
        if current_chunk and current_tokens + sent_tokens > max_chunk_size:
            chunks.append(current_chunk)
            current_chunk = []
            current_tokens = 0

        current_chunk.append(sentence)
        current_tokens += sent_tokens

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
