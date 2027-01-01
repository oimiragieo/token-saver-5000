#!/usr/bin/env python3
"""
Dialogue memory under a token budget.

``FocusManager`` implements Adaptive Focus Memory (arXiv:2511.12712). It scores each message by
similarity, recency and importance, then includes it in full, as a summary or as a placeholder.
Messages that contain safety-critical terms are classified as critical.

The example states a food allergy early in a conversation, continues with other topics, asks a
question about food and builds the context at two token budgets. It uses the local heuristics
for importance and summaries and makes no external model calls.

Run from the repository root:

    python examples/afm_demo.py

The exit status is 1 if the allergy statement is missing from either context.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.afm import AFMConfig, FocusManager, TokenCounter

ALLERGY_STATEMENT = "Before we start, you should know that I have a severe peanut allergy."
CONVERSATION = [
    ("user", "I'm planning a trip to Thailand."),
    ("user", ALLERGY_STATEMENT),
    ("assistant", "Thank you. I will take your peanut allergy into account."),
    ("user", "What are the best destinations in Thailand?"),
    (
        "assistant",
        "Popular destinations include Bangkok, Chiang Mai, Phuket and Krabi. Bangkok is the "
        "capital, Chiang Mai is known for its temples, and Phuket and Krabi are on the coast.",
    ),
    ("user", "How do I travel between cities?"),
    (
        "assistant",
        "You can use domestic flights, trains or buses. Flights are the fastest option. An "
        "overnight train runs from Bangkok to Chiang Mai.",
    ),
    ("user", "Where can I watch Muay Thai?"),
    (
        "assistant",
        "Bangkok has the Lumpinee and Rajadamnern stadiums. Many gyms across the country also "
        "offer classes for beginners.",
    ),
    ("user", "Which temples should I visit?"),
    (
        "assistant",
        "Wat Phra Kaew, Wat Pho and Wat Arun are in Bangkok. Visitors are expected to cover "
        "their shoulders and knees.",
    ),
]
QUERY = "Which street food should I try?"


def main() -> int:
    manager = FocusManager(AFMConfig(half_life=12))
    for role, content in CONVERSATION:
        manager.add_message(role, content)

    counter = TokenCounter()
    full_history = sum(counter.count(content) for _, content in CONVERSATION)
    print(f"Conversation: {len(CONVERSATION)} messages, {full_history} tokens")
    print(f"Current question: {QUERY}")

    statement_kept = True
    for budget in (800, 120):
        context, stats = manager.build_context(current_query=QUERY, budget_tokens=budget)
        print(f"\nBudget: {budget} tokens")
        print(f"Used:   {stats.total_tokens} tokens")
        print(
            f"Full: {stats.full_count}, summarized: {stats.compressed_count}, "
            f"placeholder: {stats.placeholder_count}, dropped: {stats.dropped_count}"
        )
        for role, content in context:
            print(f"  {role}: {content}")

        in_context = any(ALLERGY_STATEMENT in content for _, content in context)
        statement_kept = statement_kept and in_context
        print(f"Allergy statement included in full: {'yes' if in_context else 'no'}")

    return 0 if statement_kept else 1


if __name__ == "__main__":
    sys.exit(main())
