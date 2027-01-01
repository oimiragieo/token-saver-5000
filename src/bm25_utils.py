"""BM25 keyword scores, and the test for queries that benefit from them."""

from __future__ import annotations

import math
import re

# Terms of at least this length also match words that start with the same characters. With a lower
# value, "python" would match "pythonic", which is a different word.
_BM25_PREFIX_MATCH_MIN_LEN = 8

# Common default parameters of BM25Okapi.
_BM25_K1 = 1.5
_BM25_B = 0.75


def bm25_tokenize(text: str) -> list[str]:
    """Return the lowercase words of a text. Digits and underscores are part of a word."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def bm25_idf(term: str, tokenized_docs: list[list[str]]) -> float:
    """Return the smoothed inverse document frequency of a term.

    idf(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    where N = total docs, df(t) = docs containing term t.
    The value stays above zero for a term that is in every document.
    """
    docs_with_term = sum(1 for doc in tokenized_docs if term in doc)
    return math.log(1 + (len(tokenized_docs) - docs_with_term + 0.5) / (docs_with_term + 0.5))


def bm25_term_freq_with_stemming(term: str, doc: list[str]) -> int:
    """Count the words of ``doc`` that match ``term``.

    For a term of at least ``_BM25_PREFIX_MATCH_MIN_LEN`` characters, every word with the same
    first ``_BM25_PREFIX_MATCH_MIN_LEN`` characters counts. Shorter terms match exactly.
    """
    exact = doc.count(term)
    if len(term) < _BM25_PREFIX_MATCH_MIN_LEN:
        return exact
    prefix = term[:_BM25_PREFIX_MATCH_MIN_LEN]
    return sum(1 for tok in doc if tok == term or tok.startswith(prefix))


_GATE_DIGIT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_]*\d[A-Za-z0-9_]*")
_GATE_CAMELCASE_RE = re.compile(r"[a-z][A-Z]")

# A phrase in double quotes, straight or typographic. Single quotes do not count, because they
# cannot be told apart from the apostrophe in words such as "don't".
_GATE_QUOTED_PHRASE_RES = (
    re.compile(r'"[^"]*\w[^"]*"'),
    re.compile("“[^”]*\\w[^”]*”"),
)


def _query_has_quoted_phrase(query: str) -> bool:
    """Return whether the query contains a phrase in double quotes."""
    return any(rx.search(query) for rx in _GATE_QUOTED_PHRASE_RES)


def query_has_lexical_shape(query: str) -> bool:
    """Return whether the query contains text that suits an exact keyword match.

    That is a word with a digit, an identifier with an underscore or in camel case, or a phrase
    in double quotes.
    """
    if _query_has_quoted_phrase(query):
        return True
    for token in re.findall(r"[A-Za-z0-9_]+", query):
        if _GATE_DIGIT_TOKEN_RE.fullmatch(token):
            return True
        if "_" in token:
            return True
        if _GATE_CAMELCASE_RE.search(token):
            return True
    return False


def bm25_top1_is_discriminative(
    query: str,
    top1_text: str,
    all_candidate_texts: list[str],
    *,
    top1_score: float,
    idf_tau: float,
    score_floor: float,
) -> bool:
    """Return whether the best BM25 result matches a distinctive term of the query.

    A term is distinctive when few candidates contain it. A result with a score of at least
    ``score_floor`` always counts.

    Args:
        query: The search query.
        top1_text: Text of the candidate with the highest BM25 score.
        all_candidate_texts: Texts of all candidates that BM25 scored.
        top1_score: BM25 score of the best candidate.
        idf_tau: Minimum inverse document frequency (see ``bm25_idf``) of a distinctive term.
        score_floor: BM25 score from which the terms are not checked.
    """
    if top1_score >= score_floor:
        return True
    query_terms = bm25_tokenize(query)
    if not query_terms:
        return False
    tokenized_docs = [bm25_tokenize(t) for t in all_candidate_texts]
    top1_tokens = bm25_tokenize(top1_text)
    # Use the same matching as bm25_scores, where a long term also matches by prefix.
    return any(
        bm25_term_freq_with_stemming(term, top1_tokens) > 0
        and bm25_idf(term, tokenized_docs) >= idf_tau
        for term in query_terms
    )


def bm25_scores(
    query: str,
    texts: list[str],
    k1: float = _BM25_K1,
    b: float = _BM25_B,
) -> list[float]:
    """Return the BM25Okapi score of each text for a query.

    Args:
        query: The search query.
        texts: The texts to score.
        k1: How strongly repeated terms raise the score.
        b: How strongly long texts are penalized, from 0 to 1.

    Returns:
        The scores in the order of ``texts``. A score is 0 when no query term matches.
    """
    query_terms = bm25_tokenize(query)
    if not query_terms or not texts:
        return [0.0] * len(texts)

    tokenized_docs = [bm25_tokenize(t) for t in texts]
    avgdl = sum(len(doc) for doc in tokenized_docs) / max(1, len(tokenized_docs))
    scores: list[float] = []

    for doc in tokenized_docs:
        if not doc:
            scores.append(0.0)
            continue
        score = 0.0
        doc_len = len(doc)
        for term in query_terms:
            freq = bm25_term_freq_with_stemming(term, doc)
            if freq == 0:
                continue
            numerator = freq * (k1 + 1)
            denominator = freq + k1 * (1 - b + b * doc_len / max(avgdl, 1))
            score += bm25_idf(term, tokenized_docs) * numerator / denominator
        scores.append(score)

    return scores
