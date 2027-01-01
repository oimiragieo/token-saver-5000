"""Extract decisions, lessons and preferences from a conversation and store them as memories.

The transcript is split into passages. ``memory_classifier`` assigns each passage a category, and
``MemoryAPI`` stores the result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .memory_api import MemoryAPI
from .memory_classifier import classify_insight, ClassificationResult

# A passage ends after a period, exclamation mark or question mark before whitespace, or at an empty
# line. A single line break alone does not end it.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")

# Words that mark a passage as an insight, by type of signal.
_SIGNAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "decision",
        re.compile(r"\b(?:decid(?:e|ed)|chose|choice|went\s+with|opt(?:ed)?\s+for)\b", re.I),
    ),
    (
        "lesson",
        re.compile(r"\b(?:lesson|learned|takeaway|insight|realize[ds]?|turns?\s+out)\b", re.I),
    ),
    (
        "pattern",
        re.compile(r"\b(?:always|never|convention|best\s+practice|pattern|recurring)\b", re.I),
    ),
    ("gotcha", re.compile(r"\b(?:gotcha|caveat|pitfall|watch\s+out|careful|beware|avoid)\b", re.I)),
    ("issue", re.compile(r"\b(?:bug|error|fail(?:ed|ure)?|broken|regression|crash)\b", re.I)),
    ("preference", re.compile(r"\b(?:prefer|like\s+to|rather|instead\s+of|don'?t\s+like)\b", re.I)),
    (
        "action",
        re.compile(
            r"\b(?:going\s+forward|from\s+now\s+on|next\s+time|we\s+should|must|need\s+to)\b",
            re.I,
        ),
    ),
]

_MIN_INSIGHT_LENGTH = 20  # Passages with fewer characters are ignored.
_MAX_INSIGHT_LENGTH = 500  # Longer passages are cut.


@dataclass
class ExtractionResult:
    """Stored memories and the number of passages in each step."""

    insights: list[dict[str, Any]] = field(default_factory=list)
    total_sentences: int = 0
    extracted_count: int = 0
    stored_count: int = 0
    source: str = "transcript"


def _split_sentences(text: str) -> list[str]:
    """Split a text into passages, mostly sentences."""
    raw = _SENTENCE_RE.split(text.strip())
    return [s.strip() for s in raw if s and s.strip()]


def _has_signal(sentence: str) -> bool:
    """Return whether the passage contains a signal of any type."""
    return any(pat.search(sentence) for _, pat in _SIGNAL_PATTERNS)


def _strip_role_prefix(sentence: str) -> str:
    """Remove the speaker at the start of a passage, such as ``[user]`` or ``Human:``."""
    return re.sub(
        r"^\s*(?:\[\s*(?:user|assistant|human|ai|system)\s*\]\s*:?"
        r"|(?:user|assistant|human|ai|system)\s*:)\s*",
        "",
        sentence,
        flags=re.I,
    )


def extract_insights(
    text: str,
    *,
    mode: str = "all",
) -> list[tuple[str, ClassificationResult]]:
    """Return the passages that contain a signal, each with its category.

    A passage that occurs several times is returned once. Case is ignored.

    Args:
        text: Text of the transcript.
        mode: Signals that are searched: ``"all"``, ``"decisions"`` for decisions and planned
            actions, or ``"patterns"`` for patterns, warnings and preferences. Any other value has
            the effect of ``"all"``.
    """
    sentences = _split_sentences(text)
    allowed_signals: set[str] | None = None
    if mode == "decisions":
        allowed_signals = {"decision", "action"}
    elif mode == "patterns":
        allowed_signals = {"pattern", "gotcha", "preference"}

    results: list[tuple[str, ClassificationResult]] = []
    seen: set[str] = set()

    for sentence in sentences:
        cleaned = _strip_role_prefix(sentence)
        if len(cleaned) < _MIN_INSIGHT_LENGTH:
            continue
        if len(cleaned) > _MAX_INSIGHT_LENGTH:
            cleaned = cleaned[:_MAX_INSIGHT_LENGTH]

        if allowed_signals is not None:
            matched = any(
                pat.search(cleaned)
                for sig_name, pat in _SIGNAL_PATTERNS
                if sig_name in allowed_signals
            )
        else:
            matched = _has_signal(cleaned)

        if not matched:
            continue

        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)

        classification = classify_insight(cleaned)
        results.append((cleaned, classification))

    return results


def ingest_transcript(
    text: str,
    *,
    mode: str = "all",
    source: str = "transcript",
    workspace_id: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
    session_id: str | None = None,
    memory_api: MemoryAPI | None = None,
) -> ExtractionResult:
    """Extract the insights of a transcript and store each of them as a memory.

    Args:
        text: Text of the transcript.
        mode: Signals that are searched, as in ``extract_insights``.
        source: Value of the field ``source`` of the memories.
        workspace_id: Workspace of the memories.
        user_id: User of the memories.
        agent_id: Agent of the memories.
        session_id: Session of the memories.
        memory_api: Storage for the memories, by default the one of the process.
    """
    api = memory_api or MemoryAPI.get_api()
    sentences = _split_sentences(text)
    extracted = extract_insights(text, mode=mode)

    result = ExtractionResult(
        total_sentences=len(sentences),
        extracted_count=len(extracted),
        source=source,
    )

    for cleaned_text, classification in extracted:
        memory = api.add_memory(
            text=cleaned_text,
            category=classification.category,
            source=source,
            metadata={"confidence": classification.confidence, "extraction_mode": mode},
            workspace_id=workspace_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
        )
        result.insights.append(memory)
        result.stored_count += 1

    return result
