"""Graders that check whether a compressed text keeps the information of its source.

The expected answers and tokens are written by hand in ``tests/fixtures/quality_gate_fixtures.py``.
This makes the result independent of the ranking that is being tested. In contrast,
``benchmark_harness.py::_quality_overlap_metrics`` takes the relevant nodes from the search of the
engine itself, so it cannot detect that the search got worse.

The graders only search for text. They load no model and use no network or random numbers.

``tests/test_quality_gate.py`` checks the graders with three reference compressors. One keeps
everything and passes, one keeps nothing and fails, and one keeps the first paragraph and gets a
score between 0 and 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol
from collections.abc import Callable, Sequence

from .semantic_compressor import FidelityLevel, SemanticCompressor


@dataclass(frozen=True)
class GradeResult:
    """Result of one grader for one compressed text."""

    passed: bool
    score: float
    missing: list[str] = field(default_factory=list)


# --- Graders ---


def grade_answerability(compressed_text: str, answer_spans: Sequence[str]) -> GradeResult:
    """Check that every answer appears unchanged in the output."""
    if not answer_spans:
        return GradeResult(passed=True, score=1.0, missing=[])
    missing = [span for span in answer_spans if span not in compressed_text]
    hits = len(answer_spans) - len(missing)
    return GradeResult(
        passed=not missing,
        score=hits / len(answer_spans),
        missing=missing,
    )


def grade_byte_identity(compressed_text: str, load_bearing_tokens: Sequence[str]) -> GradeResult:
    """Check that numbers, identifiers and code tokens appear unchanged in the output."""
    if not load_bearing_tokens:
        return GradeResult(passed=True, score=1.0, missing=[])
    missing = [tok for tok in load_bearing_tokens if tok not in compressed_text]
    hits = len(load_bearing_tokens) - len(missing)
    return GradeResult(
        passed=not missing,
        score=hits / len(load_bearing_tokens),
        missing=missing,
    )


def grade_source_order(compressed_text: str, order_markers: Sequence[str]) -> GradeResult:
    """Check that the markers appear in the given order. A missing marker fails the check."""
    if not order_markers:
        return GradeResult(passed=True, score=1.0, missing=[])
    positions: list[int] = []
    missing: list[str] = []
    for marker in order_markers:
        idx = compressed_text.find(marker)
        if idx == -1:
            missing.append(marker)
        else:
            positions.append(idx)
    if missing:
        return GradeResult(passed=False, score=0.0, missing=missing)
    in_order = positions == sorted(positions)
    return GradeResult(passed=in_order, score=1.0 if in_order else 0.0, missing=[])


def grade_modulate_region_roundtrip(
    compressor: SemanticCompressor,
    node_id: str,
    expected_substring: str,
) -> GradeResult:
    """Check that a node ID from a skeleton returns the original text."""
    output = compressor.modulate_region([node_id], fidelity_level=FidelityLevel.RAW)
    passed = "[WARN] Node not found" not in output and expected_substring in output
    return GradeResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        missing=[] if passed else [expected_substring],
    )


# --- Evaluation of a compressor ---


class UtilityFixtureLike(Protocol):
    """Attributes that a fixture needs.

    This is a protocol because ``src`` must not import the fixture class from ``tests``.
    """

    fixture_id: str
    doc_type: str
    source_text: str
    answer_spans: list[str]
    load_bearing_tokens: list[str]


@dataclass(frozen=True)
class CorpusFixtureReport:
    """Result for one fixture."""

    fixture_id: str
    doc_type: str
    answerability: GradeResult
    byte_identity: GradeResult

    @property
    def passed(self) -> bool:
        return self.answerability.passed and self.byte_identity.passed


@dataclass(frozen=True)
class CorpusReport:
    """Result for all fixtures."""

    fixture_reports: tuple[CorpusFixtureReport, ...]

    @property
    def all_passed(self) -> bool:
        return all(report.passed for report in self.fixture_reports)

    @property
    def failed_fixture_ids(self) -> tuple[str, ...]:
        return tuple(report.fixture_id for report in self.fixture_reports if not report.passed)


def evaluate_compressor(
    compressor: Callable[[str], str],
    fixtures: Sequence[UtilityFixtureLike],
) -> CorpusReport:
    """Compress the text of every fixture and grade the results.

    Args:
        compressor: Function that returns the compressed form of a text
        fixtures: Fixtures with the expected answers and tokens
    """
    reports: list[CorpusFixtureReport] = []
    for fixture in fixtures:
        compressed = compressor(fixture.source_text)
        reports.append(
            CorpusFixtureReport(
                fixture_id=fixture.fixture_id,
                doc_type=fixture.doc_type,
                answerability=grade_answerability(compressed, fixture.answer_spans),
                byte_identity=grade_byte_identity(compressed, fixture.load_bearing_tokens),
            )
        )
    return CorpusReport(fixture_reports=tuple(reports))


# --- Reference compressors for the tests ---


def identity_compressor(text: str) -> str:
    """Return the text unchanged. This compressor passes every fixture."""
    return text


def empty_compressor(text: str) -> str:
    """Return an empty text. This compressor fails every fixture."""
    return ""


def first_paragraph_compressor(text: str) -> str:
    """Return the first paragraph.

    Each fixture has three paragraphs with about a third of the expected text in each, so this
    compressor gets a score between 0 and 1.
    """
    return text.split("\n\n", 1)[0]
