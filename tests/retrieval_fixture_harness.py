"""Compare the rankers on the documents in ``tests/fixtures/retrieval_fixtures.py``.

Runs every query with ``GOTCONTEXT_SEARCH_RANKING`` set to ``vector`` (embedding similarity, the default) and
``hybrid`` (fusion with BM25), and optionally ``auto`` (gated fusion). The skeletons are graded with
``src/quality_gate.py``. Results are reported per query class, because an average can hide
that a ranker improves one class and harms another. With a few queries per class the numbers
show trends, not statistical significance, so no test depends on them.

Usage::

    python -m tests.retrieval_fixture_harness          # vector and hybrid
    python -m tests.retrieval_fixture_harness --all    # also auto
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Allow running the file directly as well as with -m.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.semantic_compressor import SemanticCompressor  # noqa: E402
from src.quality_gate import grade_answerability, grade_byte_identity  # noqa: E402

from tests.fixtures.retrieval_fixtures import (  # noqa: E402
    ALL_RETRIEVAL_FIXTURES,
    ALL_QUERY_CLASSES,
    MultiNodeFixture,
    RetrievalQuery,
    QUERY_CLASS_MULTI_HOP,
)
from tests.search_ranking_helpers import restore_search_ranking, set_search_ranking  # noqa: E402

SEARCH_RANKINGS: Tuple[str, str] = ("vector", "hybrid")

ALL_RANKINGS: Tuple[str, str, str] = ("vector", "hybrid", "auto")

# Reports are written to the directory for generated benchmark output, which Git ignores.
_REPORT_DIR = os.path.join(_REPO_ROOT, "artifacts", "benchmarks")


# ---------------------------------------------------------------------------
# Model availability
# ---------------------------------------------------------------------------


def probe_model_load() -> Tuple[bool, str]:
    """Load the embedding model and repair the Hugging Face cache once if that fails."""
    try:
        SemanticCompressor()
        return True, ""
    except Exception as first_exc:  # noqa: BLE001 -- broad probe, not app logic
        try:
            from huggingface_hub import snapshot_download

            snapshot_download("BAAI/bge-small-en-v1.5")
            snapshot_download("sentence-transformers/all-MiniLM-L6-v2")
            SemanticCompressor()
            return True, ""
        except Exception as second_exc:  # noqa: BLE001
            return False, (
                f"model load failed ({first_exc!r}); repair attempt also failed "
                f"({second_exc!r})"
            )


def node_section_marker(compressor: SemanticCompressor, node_id: str) -> Optional[str]:
    """The '## MARKER_SECTION' heading at the start of the node, or None."""
    text = compressor.chunks[node_id].text
    for line in text.split("\n"):
        stripped = line.strip().lstrip("#").strip()
        if stripped.endswith("_SECTION"):
            return stripped
    return None


# ---------------------------------------------------------------------------
# Results per query
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerQueryResult:
    fixture_id: str
    query_id: str
    query_class: str
    path: str
    gold_markers: Tuple[str, ...]
    ranked_markers: Tuple[str, ...]  # top-K markers in rank order, path's ranker
    rank_of_best_gold: Optional[int]  # 1-indexed; None if no gold marker in top-K
    top1_hit: Optional[bool]  # None for multi_hop (not a well-defined metric there)
    recall_at_3: bool
    recall_at_5: bool
    mrr_at_5: float
    answerability_score: float
    answerability_passed: bool
    byte_identity_passed: bool
    evidence_sufficient: bool


def _rank_metrics(
    gold_markers: List[str], ranked_markers: List[str]
) -> Tuple[Optional[int], bool, bool, float]:
    """Return (rank_of_best_gold, recall_at_3, recall_at_5, mrr_at_5).

    recall_at_N is True if all gold markers are among the first N ranked markers.
    """
    positions = {}
    for idx, marker in enumerate(ranked_markers, start=1):
        if marker in gold_markers and marker not in positions:
            positions[marker] = idx

    if len(positions) < len(gold_markers):
        # At least one gold marker was not retrieved.
        best_rank = min(positions.values()) if positions else None
        return best_rank, False, False, 0.0

    best_rank = min(positions.values())
    worst_rank = max(positions.values())
    recall_at_3 = worst_rank <= 3
    recall_at_5 = worst_rank <= 5
    mrr_at_5 = 1.0 / best_rank if best_rank <= 5 else 0.0
    return best_rank, recall_at_3, recall_at_5, mrr_at_5


def run_query(
    compressor: SemanticCompressor,
    file_id: str,
    query: RetrievalQuery,
    *,
    rank_top_k: int = 5,
    evidence_top_k: int = 3,
    min_similarity: float = 0.35,
) -> Tuple[Optional[int], bool, bool, float, List[str], str]:
    """Run one query on an ingested document. Returns
    (rank_of_best_gold, recall_at_3, recall_at_5, mrr_at_5, ranked_markers,
    evidence_aware_skeleton_text).
    """
    ranked = compressor.search_semantic_with_scores(
        query.query_text, file_id=file_id, top_k=rank_top_k
    )
    ranked_markers = [
        m for m in (node_section_marker(compressor, nid) for nid, _score in ranked) if m
    ]
    rank_of_best_gold, recall_at_3, recall_at_5, mrr_at_5 = _rank_metrics(
        query.gold_markers, ranked_markers
    )

    skeleton_text = compressor.read_skeleton_evidence_aware(
        file_id=file_id,
        query=query.query_text,
        top_k=evidence_top_k,
        min_similarity=min_similarity,
    )
    return rank_of_best_gold, recall_at_3, recall_at_5, mrr_at_5, ranked_markers, skeleton_text


def run_fixture(
    fixture: MultiNodeFixture,
    path: str,
    *,
    skeleton_ratio: float = 0.34,
    rank_top_k: int = 5,
    evidence_top_k: int = 3,
    min_similarity: float = 0.35,
) -> List[PerQueryResult]:
    """Ingest ``fixture``, run its queries with one ranker and grade the skeletons."""
    original_path = set_search_ranking(path)
    try:
        compressor = SemanticCompressor(skeleton_ratio=skeleton_ratio)
        file_id = f"{fixture.fixture_id}_{path}"
        compressor.ingest_file(fixture.source_text, file_id)

        results: List[PerQueryResult] = []
        for query in fixture.queries:
            (
                rank_of_best_gold,
                recall_at_3,
                recall_at_5,
                mrr_at_5,
                ranked_markers,
                skeleton_text,
            ) = run_query(
                compressor,
                file_id,
                query,
                rank_top_k=rank_top_k,
                evidence_top_k=evidence_top_k,
                min_similarity=min_similarity,
            )

            top1_hit: Optional[bool]
            if query.query_class == QUERY_CLASS_MULTI_HOP:
                top1_hit = None
            else:
                top1_hit = bool(ranked_markers) and ranked_markers[0] == query.gold_markers[0]

            answerability = grade_answerability(skeleton_text, query.answer_spans)
            byte_identity = grade_byte_identity(skeleton_text, query.load_bearing_tokens)
            evidence_sufficient = "STATUS: SUFFICIENT" in skeleton_text.split("\n", 1)[0]

            results.append(
                PerQueryResult(
                    fixture_id=fixture.fixture_id,
                    query_id=query.query_id,
                    query_class=query.query_class,
                    path=path,
                    gold_markers=tuple(query.gold_markers),
                    ranked_markers=tuple(ranked_markers),
                    rank_of_best_gold=rank_of_best_gold,
                    top1_hit=top1_hit,
                    recall_at_3=recall_at_3,
                    recall_at_5=recall_at_5,
                    mrr_at_5=mrr_at_5,
                    answerability_score=answerability.score,
                    answerability_passed=answerability.passed,
                    byte_identity_passed=byte_identity.passed,
                    evidence_sufficient=evidence_sufficient,
                )
            )
        return results
    finally:
        restore_search_ranking(original_path)


def compare_paths(
    fixtures: List[MultiNodeFixture] = ALL_RETRIEVAL_FIXTURES,
    *,
    paths: Tuple[str, ...] = SEARCH_RANKINGS,
    **run_kwargs,
) -> Dict[str, List[PerQueryResult]]:
    """Run every fixture's queries through every ranker path in ``paths``.

    Returns ``{"vector": [...], "hybrid": [...], ...}``, each a flat list of
    ``PerQueryResult`` across all fixtures (query order preserved so
    ``results["vector"][i]`` and ``results["hybrid"][i]`` are the same query).

    Pass ``paths=ALL_RANKINGS`` to include gated fusion.
    """
    by_path: Dict[str, List[PerQueryResult]] = {p: [] for p in paths}
    for fixture in fixtures:
        for path in paths:
            by_path[path].extend(run_fixture(fixture, path, **run_kwargs))
    return by_path


# ---------------------------------------------------------------------------
# Summary per query class
# ---------------------------------------------------------------------------


@dataclass
class ClassSummary:
    query_class: str
    n: int
    top1_hit_rate_a: Optional[float]
    top1_hit_rate_c: Optional[float]
    recall_at_5_rate_a: float
    recall_at_5_rate_c: float
    mean_answerability_a: float
    mean_answerability_c: float
    byte_identity_rate_a: float
    byte_identity_rate_c: float
    wins_c: int  # A wrong (recall@5), C right
    losses_c: int  # A right, C wrong
    ties: int


def per_class_summary(by_path: Dict[str, List[PerQueryResult]]) -> Dict[str, ClassSummary]:
    a_results = {r.query_id: r for r in by_path["vector"]}
    c_results = {r.query_id: r for r in by_path["hybrid"]}
    assert a_results.keys() == c_results.keys(), "both rankings must cover the same queries"

    summaries: Dict[str, ClassSummary] = {}
    for qclass in ALL_QUERY_CLASSES:
        ids = [qid for qid, r in a_results.items() if r.query_class == qclass]
        if not ids:
            continue
        a_rows = [a_results[qid] for qid in ids]
        c_rows = [c_results[qid] for qid in ids]
        n = len(ids)

        top1_a = [r.top1_hit for r in a_rows if r.top1_hit is not None]
        top1_c = [r.top1_hit for r in c_rows if r.top1_hit is not None]

        wins_c = losses_c = ties = 0
        for qid in ids:
            a_ok = a_results[qid].recall_at_5
            c_ok = c_results[qid].recall_at_5
            if a_ok == c_ok:
                ties += 1
            elif c_ok and not a_ok:
                wins_c += 1
            else:
                losses_c += 1

        summaries[qclass] = ClassSummary(
            query_class=qclass,
            n=n,
            top1_hit_rate_a=(sum(top1_a) / len(top1_a)) if top1_a else None,
            top1_hit_rate_c=(sum(top1_c) / len(top1_c)) if top1_c else None,
            recall_at_5_rate_a=sum(r.recall_at_5 for r in a_rows) / n,
            recall_at_5_rate_c=sum(r.recall_at_5 for r in c_rows) / n,
            mean_answerability_a=sum(r.answerability_score for r in a_rows) / n,
            mean_answerability_c=sum(r.answerability_score for r in c_rows) / n,
            byte_identity_rate_a=sum(r.byte_identity_passed for r in a_rows) / n,
            byte_identity_rate_c=sum(r.byte_identity_passed for r in c_rows) / n,
            wins_c=wins_c,
            losses_c=losses_c,
            ties=ties,
        )
    return summaries


def format_report(summaries: Dict[str, ClassSummary]) -> str:
    def fmt_pct(v: Optional[float]) -> str:
        return "n/a" if v is None else f"{v:.0%}"

    lines = [
        f"{'class':<16} {'n':>3} {'top1 A':>7} {'top1 C':>7} {'rec5 A':>7} {'rec5 C':>7} "
        f"{'ans A':>6} {'ans C':>6} {'byte A':>7} {'byte C':>7} {'W/L/T':>8}",
        "-" * 100,
    ]
    for qclass in ALL_QUERY_CLASSES:
        s = summaries.get(qclass)
        if s is None:
            continue
        lines.append(
            f"{qclass:<16} {s.n:>3} {fmt_pct(s.top1_hit_rate_a):>7} {fmt_pct(s.top1_hit_rate_c):>7} "
            f"{s.recall_at_5_rate_a:>6.0%} {s.recall_at_5_rate_c:>6.0%} "
            f"{s.mean_answerability_a:>5.2f} {s.mean_answerability_c:>5.2f} "
            f"{s.byte_identity_rate_a:>6.0%} {s.byte_identity_rate_c:>6.0%} "
            f"{s.wins_c}/{s.losses_c}/{s.ties:>2}"
        )
    total_wins = sum(s.wins_c for s in summaries.values())
    total_losses = sum(s.losses_c for s in summaries.values())
    total_ties = sum(s.ties for s in summaries.values())
    lines.append("-" * 100)
    lines.append(
        f"TOTAL (all classes, recall@5 win/loss/tie for c vs a): "
        f"{total_wins}W / {total_losses}L / {total_ties}T"
    )
    return "\n".join(lines)


def main() -> None:
    available, reason = probe_model_load()
    if not available:
        print(f"SKIPPED: real embedding model unavailable ({reason})")
        return

    by_path = compare_paths()
    summaries = per_class_summary(by_path)
    print(format_report(summaries))

    os.makedirs(_REPORT_DIR, exist_ok=True)
    report_path = os.path.join(_REPORT_DIR, "retrieval_rankers_a_c.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "results": {path: [r.__dict__ for r in rows] for path, rows in by_path.items()},
                "summary": {qc: s.__dict__ for qc, s in summaries.items()},
            },
            f,
            indent=2,
            default=list,
        )
    print(f"\nReport written to {report_path}")


# ---------------------------------------------------------------------------
# Comparison with gated fusion
# ---------------------------------------------------------------------------


@dataclass
class ThreeWayClassSummary:
    query_class: str
    n: int
    top1_hit_rate_a: Optional[float]
    top1_hit_rate_c: Optional[float]
    top1_hit_rate_g: Optional[float]
    recall_at_5_rate_a: float
    recall_at_5_rate_c: float
    recall_at_5_rate_g: float
    mean_answerability_a: float
    mean_answerability_c: float
    mean_answerability_g: float
    byte_identity_rate_a: float
    byte_identity_rate_c: float
    byte_identity_rate_g: float
    wins_g_vs_a: int  # A wrong (recall@5), G right
    losses_g_vs_a: int  # A right, G wrong
    ties_g_vs_a: int


def per_class_summary_all(
    by_path: Dict[str, List[PerQueryResult]],
) -> Dict[str, ThreeWayClassSummary]:
    """Summary per query class. Wins and losses compare recall@5 of ``auto`` with the default."""
    a_results = {r.query_id: r for r in by_path["vector"]}
    c_results = {r.query_id: r for r in by_path["hybrid"]}
    g_results = {r.query_id: r for r in by_path["auto"]}
    assert (
        a_results.keys() == c_results.keys() == g_results.keys()
    ), "all rankings must cover the same queries"

    summaries: Dict[str, ThreeWayClassSummary] = {}
    for qclass in ALL_QUERY_CLASSES:
        ids = [qid for qid, r in a_results.items() if r.query_class == qclass]
        if not ids:
            continue
        a_rows = [a_results[qid] for qid in ids]
        c_rows = [c_results[qid] for qid in ids]
        g_rows = [g_results[qid] for qid in ids]
        n = len(ids)

        def _top1_rate(rows: List[PerQueryResult]) -> Optional[float]:
            vals = [r.top1_hit for r in rows if r.top1_hit is not None]
            return (sum(vals) / len(vals)) if vals else None

        wins_g = losses_g = ties_g = 0
        for qid in ids:
            a_ok = a_results[qid].recall_at_5
            g_ok = g_results[qid].recall_at_5
            if a_ok == g_ok:
                ties_g += 1
            elif g_ok and not a_ok:
                wins_g += 1
            else:
                losses_g += 1

        summaries[qclass] = ThreeWayClassSummary(
            query_class=qclass,
            n=n,
            top1_hit_rate_a=_top1_rate(a_rows),
            top1_hit_rate_c=_top1_rate(c_rows),
            top1_hit_rate_g=_top1_rate(g_rows),
            recall_at_5_rate_a=sum(r.recall_at_5 for r in a_rows) / n,
            recall_at_5_rate_c=sum(r.recall_at_5 for r in c_rows) / n,
            recall_at_5_rate_g=sum(r.recall_at_5 for r in g_rows) / n,
            mean_answerability_a=sum(r.answerability_score for r in a_rows) / n,
            mean_answerability_c=sum(r.answerability_score for r in c_rows) / n,
            mean_answerability_g=sum(r.answerability_score for r in g_rows) / n,
            byte_identity_rate_a=sum(r.byte_identity_passed for r in a_rows) / n,
            byte_identity_rate_c=sum(r.byte_identity_passed for r in c_rows) / n,
            byte_identity_rate_g=sum(r.byte_identity_passed for r in g_rows) / n,
            wins_g_vs_a=wins_g,
            losses_g_vs_a=losses_g,
            ties_g_vs_a=ties_g,
        )
    return summaries


def format_report_all(summaries: Dict[str, ThreeWayClassSummary]) -> str:
    def fmt_pct(v: Optional[float]) -> str:
        return "n/a" if v is None else f"{v:.0%}"

    lines = [
        f"{'class':<16} {'n':>3} {'top1 A':>7} {'top1 C':>7} {'top1 G':>7} "
        f"{'rec5 A':>7} {'rec5 C':>7} {'rec5 G':>7} "
        f"{'ans A':>6} {'ans C':>6} {'ans G':>6} "
        f"{'byte A':>7} {'byte C':>7} {'byte G':>7} {'G-vs-A W/L/T':>14}",
        "-" * 145,
    ]
    for qclass in ALL_QUERY_CLASSES:
        s = summaries.get(qclass)
        if s is None:
            continue
        lines.append(
            f"{qclass:<16} {s.n:>3} "
            f"{fmt_pct(s.top1_hit_rate_a):>7} {fmt_pct(s.top1_hit_rate_c):>7} "
            f"{fmt_pct(s.top1_hit_rate_g):>7} "
            f"{s.recall_at_5_rate_a:>6.0%} {s.recall_at_5_rate_c:>6.0%} "
            f"{s.recall_at_5_rate_g:>6.0%} "
            f"{s.mean_answerability_a:>5.2f} {s.mean_answerability_c:>5.2f} "
            f"{s.mean_answerability_g:>5.2f} "
            f"{s.byte_identity_rate_a:>6.0%} {s.byte_identity_rate_c:>6.0%} "
            f"{s.byte_identity_rate_g:>6.0%} "
            f"{s.wins_g_vs_a}/{s.losses_g_vs_a}/{s.ties_g_vs_a:>2}"
        )
    total_wins = sum(s.wins_g_vs_a for s in summaries.values())
    total_losses = sum(s.losses_g_vs_a for s in summaries.values())
    total_ties = sum(s.ties_g_vs_a for s in summaries.values())
    lines.append("-" * 145)
    lines.append(
        f"TOTAL (all classes, recall@5 win/loss/tie for g vs a): "
        f"{total_wins}W / {total_losses}L / {total_ties}T"
    )
    return "\n".join(lines)


def main_all() -> None:
    """Compare all three rankers."""
    available, reason = probe_model_load()
    if not available:
        print(f"SKIPPED: real embedding model unavailable ({reason})")
        return

    by_path = compare_paths(paths=ALL_RANKINGS)
    summaries = per_class_summary_all(by_path)
    print(format_report_all(summaries))

    os.makedirs(_REPORT_DIR, exist_ok=True)
    report_path = os.path.join(_REPORT_DIR, "retrieval_rankers_a_c_g.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "results": {path: [r.__dict__ for r in rows] for path, rows in by_path.items()},
                "summary": {qc: s.__dict__ for qc, s in summaries.items()},
            },
            f,
            indent=2,
            default=list,
        )
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    if "--all" in sys.argv:
        main_all()
    else:
        main()
