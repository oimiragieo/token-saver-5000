"""Assign a category to an insight by keywords.

The categories are:

- ``gotcha``: a warning about behavior that the reader does not expect
- ``issue``: an error or a failure
- ``decision``: a choice between alternatives and its reason
- ``pattern``: a convention or a repeated approach
- ``general``: no keyword matches
"""

import re
from dataclasses import dataclass
from typing import List


@dataclass
class ClassificationResult:
    """Category of an insight."""

    text: str
    category: str  # "gotcha", "issue", "decision", "pattern" or "general"
    confidence: float  # 0.0 to 1.0


# Regular expressions for each category. They ignore case.
_CATEGORY_PATTERNS = {
    "gotcha": [
        r"\bwatch\s*out\b",
        r"\bgotcha\b",
        r"\bcaveat\b",
        r"\bpitfall\b",
        r"\btrap\b",
        r"\bcareful\b",
        r"\bsilently\b",
        r"\bnever\b.*\buse\b",
        r"\bwarning\b",
        r"\bbeware\b",
        r"\bgotchas?\b",
        r"\bavoid\b",
        r"\bdon'?t\b.*\bforget\b",
        r"\bsubtl[ey]\b",
    ],
    "issue": [
        r"\bbug\b",
        r"\berror\b",
        r"\bfail(?:s|ed|ure|ing)?\b",
        r"\bcrash\b",
        r"\bbroken\b",
        r"\bregression\b",
        r"\btimeout\b",
        r"\bnull\s*pointer\b",
        r"\bexception\b",
        r"\bflaw\b",
        r"\bdefect\b",
    ],
    "decision": [
        r"\bdecid(?:e|ed)\b",
        r"\bchose\b",
        r"\bchoice\b",
        r"\binstead\s*of\b",
        r"\bopt(?:ed)?\s*for\b",
        r"\bwe\s*went\s*with\b",
        r"\breason(?:ing)?\s*(?:for|behind)\b",
        r"\btrade-?off\b",
        r"\bselect(?:ed|ion)\b",
    ],
    "pattern": [
        r"\bpattern\b",
        r"\bconsistently\b",
        r"\balways\b.*\buse\b",
        r"\bconvention\b",
        r"\bbest\s*practice\b",
        r"\bidiom\b",
        r"\brecurring\b",
        r"\bstandard\b.*\bapproach\b",
    ],
}

_COMPILED = {
    cat: [re.compile(p, re.IGNORECASE) for p in patterns]
    for cat, patterns in _CATEGORY_PATTERNS.items()
}


def classify_insight(text: str) -> ClassificationResult:
    """Return the category with the largest share of matching expressions.

    The confidence is three times this share, limited to 1.0. It is 0.3 for ``general``.
    """
    scores = {}
    for category, patterns in _COMPILED.items():
        matches = sum(1 for p in patterns if p.search(text))
        if matches > 0:
            scores[category] = matches / len(patterns)

    if not scores:
        return ClassificationResult(text=text, category="general", confidence=0.3)

    best_category = max(scores, key=scores.get)
    confidence = min(1.0, scores[best_category] * 3)

    return ClassificationResult(
        text=text,
        category=best_category,
        confidence=round(confidence, 2),
    )


def classify_insights(texts: List[str]) -> List[ClassificationResult]:
    """Return the category of each text in the same order."""
    return [classify_insight(t) for t in texts]
