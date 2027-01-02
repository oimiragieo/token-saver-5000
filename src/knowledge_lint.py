"""Checks of stored memories and ACE bullets for quality problems.

The checks find old memories, near-duplicates, possible contradictions, memories without a compiled
article and bullets with a low success rate.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any

if sys.version_info >= (3, 11):
    from datetime import UTC
else:
    UTC = timezone.utc

from .memory_api import MemoryAPI
from .word_split import split_words

# Texts of this length or more are compared by words, because a comparison by characters is slow.
_LONG_TEXT_CHARACTERS = 200

# Two memories of a category may contradict each other if one matches the first expression of a pair
# and the other matches the second one. The expressions compare words, not meaning.
_NEGATION_PAIRS: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (re.compile(r"\balways\b", re.I), re.compile(r"\bnever\b", re.I)),
    (re.compile(r"\bshould\b(?!\s+not\b)", re.I), re.compile(r"\bshould(?:\s+not|n['’]t)\b", re.I)),
    (re.compile(r"\bmust\b(?!\s+not\b)", re.I), re.compile(r"\bmust(?:\s+not|n['’]t)\b", re.I)),
    (re.compile(r"\buse\b", re.I), re.compile(r"\bavoid\b", re.I)),
    (re.compile(r"\benable\b", re.I), re.compile(r"\bdisable\b", re.I)),
]


def _similarity(a: Sequence[str], b: Sequence[str], minimum: float) -> float:
    """Return the similarity of two sequences. A value below ``minimum`` can be too low."""
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    # The quick ratio is an upper bound and needs much less time.
    return matcher.ratio() if matcher.quick_ratio() >= minimum else 0.0


def _letter_groups(text: str) -> set[str]:
    """Return all groups of two and three adjacent characters."""
    padded = f" {text} "
    return {padded[i : i + size] for size in (2, 3) for i in range(len(padded) - size + 1)}


def _negation_sides(text: str) -> tuple[set[int], set[int]]:
    """Return the negation pairs whose first and whose second expression occurs in a text."""
    return (
        {i for i, (positive, _) in enumerate(_NEGATION_PAIRS) if positive.search(text)},
        {i for i, (_, negative) in enumerate(_NEGATION_PAIRS) if negative.search(text)},
    )


def _parse_iso(ts: str) -> datetime | None:
    """Return the time of an ISO 8601 string, or None if it cannot be parsed."""
    try:
        cleaned = ts.replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned)
    except (ValueError, TypeError):
        return None


@dataclass
class LintFinding:
    """A problem that one check found."""

    severity: str  # "error", "warning" or "info"
    check: str  # "stale", "duplicate", "contradiction", "ace_decay" or "orphan"
    message: str
    memory_ids: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "check": self.check,
            "message": self.message,
            "memory_ids": self.memory_ids,
            "details": self.details,
        }


@dataclass
class LintReport:
    """All findings with the number of memories and the names of the checks that ran."""

    findings: list[LintFinding] = field(default_factory=list)
    total_memories: int = 0
    checks_run: list[str] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_memories": self.total_memories,
            "findings_count": len(self.findings),
            "errors": self.error_count,
            "warnings": self.warning_count,
            "checks_run": self.checks_run,
            "findings": [f.to_dict() for f in self.findings],
        }


class KnowledgeLinter:
    """Run the quality checks on memories.

    Args:
        stale_days: Age in days from which a memory is reported as old
        duplicate_threshold: Text similarity from which two memories are near-duplicates, from 0 to
            1
    """

    def __init__(
        self,
        *,
        stale_days: int = 30,
        duplicate_threshold: float = 0.75,
    ):
        self._stale_days = stale_days
        self._dup_threshold = duplicate_threshold

    def lint(
        self,
        memories: list[dict[str, Any]],
        *,
        ace_bullets: list[dict[str, Any]] | None = None,
        compiled_article_titles: list[str] | None = None,
    ) -> LintReport:
        """Run all checks for which data is available.

        Args:
            memories: Dictionaries from ``MemoryAPI``
            ace_bullets: Bullets with ``success_rate`` and ``total_usage``. Without them, the check
                for a low success rate does not run
            compiled_article_titles: Titles of the compiled articles. Without them, the check for
                memories without an article does not run
        """
        report = LintReport(total_memories=len(memories))

        report.findings.extend(self._check_stale(memories))
        report.checks_run.append("stale")

        report.findings.extend(self._check_duplicates(memories))
        report.checks_run.append("duplicates")

        report.findings.extend(self._check_contradictions(memories))
        report.checks_run.append("contradictions")

        if ace_bullets is not None:
            report.findings.extend(self._check_ace_decay(ace_bullets))
            report.checks_run.append("ace_decay")

        if compiled_article_titles is not None:
            report.findings.extend(self._check_orphans(memories, compiled_article_titles))
            report.checks_run.append("orphans")

        return report

    def lint_from_api(
        self,
        *,
        memory_api: MemoryAPI | None = None,
        workspace_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        ace_bullets: list[dict[str, Any]] | None = None,
        compiled_article_titles: list[str] | None = None,
    ) -> LintReport:
        """Check the memories of a scope. Without ``memory_api`` the shared instance is used."""
        api = memory_api or MemoryAPI.get_api()
        memories = api.list_memories(
            workspace_id=workspace_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
        )
        return self.lint(
            memories,
            ace_bullets=ace_bullets,
            compiled_article_titles=compiled_article_titles,
        )

    def _check_stale(self, memories: list[dict[str, Any]]) -> list[LintFinding]:
        findings: list[LintFinding] = []
        now = datetime.now(UTC)
        for mem in memories:
            created = _parse_iso(str(mem.get("created_at", "")))
            if created is None:
                continue
            age_days = (now - created).days
            if age_days > self._stale_days:
                findings.append(
                    LintFinding(
                        severity="warning",
                        check="stale",
                        message=f"Memory '{mem.get('memory_id')}' is {age_days} days old",
                        memory_ids=[str(mem.get("memory_id", ""))],
                        details={"age_days": age_days},
                    )
                )
        return findings

    def _check_duplicates(self, memories: list[dict[str, Any]]) -> list[LintFinding]:
        findings: list[LintFinding] = []
        texts = [(str(m.get("memory_id", "")), str(m.get("text", "")).lower()) for m in memories]
        words = [split_words(text) for _, text in texts]
        groups = [_letter_groups(text) for _, text in texts]
        seen_pairs: set[tuple[str, str]] = set()
        for i, (id_a, text_a) in enumerate(texts):
            for j in range(i + 1, len(texts)):
                # Most pairs have too few letter groups in common to be similar. This test is much
                # faster than a full comparison.
                common = len(groups[i] & groups[j])
                if common < self._dup_threshold / 4 * (len(groups[i]) + len(groups[j])):
                    continue
                id_b, text_b = texts[j]
                pair = (min(id_a, id_b), max(id_a, id_b))
                if pair in seen_pairs:
                    continue
                is_long = max(len(text_a), len(text_b)) >= _LONG_TEXT_CHARACTERS
                similarity = _similarity(
                    words[i] if is_long else text_a,
                    words[j] if is_long else text_b,
                    self._dup_threshold,
                )
                if similarity >= self._dup_threshold:
                    seen_pairs.add(pair)
                    findings.append(
                        LintFinding(
                            severity="warning",
                            check="duplicate",
                            message=f"Memories '{id_a}' and '{id_b}' are near-duplicates",
                            memory_ids=[id_a, id_b],
                            details={"similarity": round(similarity, 3)},
                        )
                    )
        return findings

    def _check_contradictions(self, memories: list[dict[str, Any]]) -> list[LintFinding]:
        findings: list[LintFinding] = []
        sides = [_negation_sides(str(mem.get("text", ""))) for mem in memories]
        for i, mem_a in enumerate(memories):
            positive_a, negative_a = sides[i]
            for j in range(i + 1, len(memories)):
                mem_b = memories[j]
                positive_b, negative_b = sides[j]
                if not (positive_a & negative_b or positive_b & negative_a):
                    continue
                if mem_a.get("category", "") != mem_b.get("category", ""):
                    continue
                findings.append(
                    LintFinding(
                        severity="error",
                        check="contradiction",
                        message=(
                            f"Possible contradiction between "
                            f"'{mem_a.get('memory_id')}' and '{mem_b.get('memory_id')}'"
                        ),
                        memory_ids=[
                            str(mem_a.get("memory_id", "")),
                            str(mem_b.get("memory_id", "")),
                        ],
                        details={
                            "text_a": str(mem_a.get("text", ""))[:100],
                            "text_b": str(mem_b.get("text", ""))[:100],
                        },
                    )
                )
        return findings

    def _check_ace_decay(self, bullets: list[dict[str, Any]]) -> list[LintFinding]:
        findings: list[LintFinding] = []
        for bullet in bullets:
            success_rate = bullet.get("success_rate", 1.0)
            total_usage = bullet.get("total_usage", 0)
            if total_usage >= 5 and success_rate < 0.3:
                findings.append(
                    LintFinding(
                        severity="warning",
                        check="ace_decay",
                        message=(
                            f"ACE bullet '{bullet.get('bullet_id', '?')}' has decayed "
                            f"(success_rate={success_rate:.0%}, usage={total_usage})"
                        ),
                        details={
                            "bullet_id": bullet.get("bullet_id", ""),
                            "success_rate": success_rate,
                            "total_usage": total_usage,
                        },
                    )
                )
        return findings

    def _check_orphans(
        self,
        memories: list[dict[str, Any]],
        compiled_titles: list[str],
    ) -> list[LintFinding]:
        findings: list[LintFinding] = []
        compiled_cats = {t.lower().replace(" ", "_") for t in compiled_titles}
        for mem in memories:
            cat = str(mem.get("category", "general"))
            if cat not in compiled_cats:
                findings.append(
                    LintFinding(
                        severity="info",
                        check="orphan",
                        message=(
                            f"Memory '{mem.get('memory_id')}' (category '{cat}') "
                            f"has no compiled article"
                        ),
                        memory_ids=[str(mem.get("memory_id", ""))],
                    )
                )
        return findings
