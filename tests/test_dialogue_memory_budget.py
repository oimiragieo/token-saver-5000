"""The token budget of dialogue memory goes to the latest and the critical messages."""

import pytest

from src.afm import AFMConfig, FidelityLevel, FocusManager, ImportanceLevel, Message
from src.context_visibility import ContextVisibilityManager
from src.temporal_graph import TemporalGraph


def _message(index, text, level=FidelityLevel.FULL, importance=ImportanceLevel.TRIVIAL, **fields):
    return Message("user", text, index, intended_fidelity=level, importance=importance, **fields)


@pytest.fixture(scope="module")
def manager():
    return FocusManager(AFMConfig())


def _filler(index):
    return _message(index, f"Filler sentence number {index} about the weather. " * 6)


def test_small_budget_keeps_the_latest_and_critical_messages(manager):
    allergy = _message(0, "I am allergic to penicillin.", importance=ImportanceLevel.CRITICAL)
    latest = _message(30, "Which antibiotic should I take?")
    messages = [(allergy, 1.0)] + [(_filler(i), 0.5) for i in range(1, 30)] + [(latest, 0.1)]

    packed, stats = manager._pack_messages(messages, 120)

    texts = [text for _, text in packed]
    assert texts[0] == allergy.content
    assert texts[-1] == latest.content
    assert stats.total_tokens <= 120
    assert stats.dropped_count + len(packed) == len(messages)


def test_relevant_messages_come_before_older_irrelevant_ones(manager):
    messages = [(_filler(i), 0.1) for i in range(10)]
    wanted = _message(5, "The deployment password rotates on Monday.")
    messages[5] = (wanted, 0.9)
    messages.append((_message(10, "When does it rotate?"), 0.2))

    packed, _ = manager._pack_messages(messages, 60)

    assert wanted.content in [text for _, text in packed]


def test_messages_stay_in_dialogue_order(manager):
    messages = [(_message(i, f"Message {i}."), 1.0 / (i + 1)) for i in (3, 1, 0, 2)]
    packed, _ = manager._pack_messages(messages, 1000)
    assert [text for _, text in packed] == [f"Message {i}." for i in range(4)]


def test_message_with_an_unknown_tool_key_keeps_its_text():
    visibility = ContextVisibilityManager()
    visibility.register("known", "Output of another session.", session_id="other")
    manager = FocusManager(AFMConfig(), context_visibility=visibility)
    messages = [
        (_message(0, "First result.", tool_key="never-registered"), 1.0),
        (_message(1, "Second result.", tool_key="known"), 1.0),
    ]
    packed, _ = manager._pack_messages(messages, 1000)
    assert [text for _, text in packed] == ["First result.", "Second result."]


def test_timeline_accepts_updates_after_a_fact_was_invalidated():
    graph = TemporalGraph()
    facts = [{"fact_id": "owner", "content": "Ada"}, {"fact_id": "team", "content": "Core"}]
    graph.record_document_state("doc", facts, timestamp=100)
    graph.invalidate_fact("owner", reason="left the company", timestamp=200)

    result = graph.record_document_state("doc", facts[1:], timestamp=300)

    assert result["active_fact_count"] == 1
