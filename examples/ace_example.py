#!/usr/bin/env python3
"""
Playbooks that change with task outcomes.

``ACEFramework`` implements the generate, reflect and curate steps of Agentic Context
Engineering (arXiv:2510.04618). The example:

1. creates a code review playbook from seed guidelines
2. records the outcome of two reviews and updates the confidence of the guidelines used
3. curates the resulting insights into the playbook
4. uses the playbook to select passages from a compressed document

The built-in generator and reflector are templates: they select guidelines by similarity and
confidence and do not call a language model. In an application, a model performs the task and
supplies the outcome.

Run from the repository root:

    python examples/ace_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ace_framework import ACEContext, ACEFramework, BulletType
from src.semantic_compressor import SemanticCompressor

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_PATH = REPO_ROOT / "benchmarks" / "corpus" / "small.txt"
FILE_ID = "configuration_guide"

SEED_GUIDELINES = [
    ("Check security vulnerabilities first", BulletType.PRINCIPLE),
    ("Verify input validation at all boundaries", BulletType.STRATEGY),
    ("Check SQL queries for injection vulnerabilities", BulletType.TACTIC),
    ("Secrets must not be hardcoded or logged", BulletType.CONSTRAINT),
    ("All database queries must use parameterized statements", BulletType.CONSTRAINT),
]

REVIEWS = [
    {
        "task": "Review the login function for SQL injection",
        "outcome": "The query was built with string formatting. It now uses parameters.",
        "success": True,
    },
    {
        "task": "Review the order search for SQL injection",
        "outcome": "An unvalidated sort column reached the query. It is now checked.",
        "success": True,
    },
]


def print_section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def print_playbook(context: ACEContext) -> None:
    print(f"Version {context.version}, {len(context.bullets)} guidelines")
    for bullet in context.bullets.values():
        print(
            f"  {bullet.confidence:.2f} [{bullet.bullet_type.value}] {bullet.text} "
            f"(used {bullet.total_usage} times)"
        )


def main() -> int:
    ace = ACEFramework(deduplication_threshold=0.85, max_bullets=100)

    print_section("1. Seed playbook")
    context = ace.create_initial_context(initial_bullets=SEED_GUIDELINES)
    print_playbook(context)

    print_section("2. Record review outcomes")
    for review in REVIEWS:
        trajectory = ace.generator.generate_trajectory(
            task=review["task"], context=context, max_steps=1, top_k_bullets=2
        )
        print(f"Task: {review['task']}")
        for used in trajectory[0]["relevant_bullets"]:
            bullet = context.bullets[used["bullet_id"]]
            bullet.update_performance(success=review["success"], confidence_boost=0.15)
            print(f"  Applied: {bullet.text} (confidence {bullet.confidence:.2f})")

    print_section("3. Curate insights")
    review = REVIEWS[-1]
    trajectory = ace.generator.generate_trajectory(
        task=review["task"], context=context, max_steps=1, top_k_bullets=2
    )
    insights = ace.reflector.reflect_on_trajectory(
        trajectory=trajectory, outcome=review["outcome"], success=review["success"]
    )
    context = ace.curator.curate_insights(context, insights, max_bullets=ace.max_bullets)
    print(f"Insights from the last review: {len(insights)}\n")
    print_playbook(context)

    print_section("4. Select document passages with the playbook")
    compressor = SemanticCompressor()
    result = compressor.ingest_file(DOCUMENT_PATH.read_text(encoding="utf-8"), FILE_ID)
    print(
        f"{DOCUMENT_PATH.name}: {result.total_tokens:,} tokens, "
        f"skeleton {result.skeleton_tokens:,} tokens"
    )
    for constraint in context.get_bullets_by_type(BulletType.CONSTRAINT):
        print(f"Guideline: {constraint.text}")
        for node_id in compressor.search_semantic(constraint.text, file_id=FILE_ID, top_k=2):
            heading = compressor.chunks[node_id].text.strip().splitlines()[0]
            print(f"  {node_id}: {heading}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
