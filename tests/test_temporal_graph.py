"""Facts are recorded, become invalid and can be searched in the timeline."""

import pytest

from src.temporal_graph import TemporalGraph, coerce_timestamp


def test_record_document_state_and_invalidation():
    graph = TemporalGraph()
    graph.record_document_state(
        "doc1",
        [
            {"fact_id": "doc1_n0", "content": "alpha"},
            {"fact_id": "doc1_n1", "content": "beta"},
        ],
        timestamp=100.0,
    )
    graph.invalidate_fact("doc1_n0", reason="stale", timestamp=200.0)

    active_facts = graph.get_active_facts("doc1", as_of=300.0)
    history = graph.list_fact_history(doc_id="doc1", as_of=300.0)

    assert {fact["fact_id"] for fact in active_facts} == {"doc1_n1"}
    assert any(
        item["fact_id"] == "doc1_n0" and item["invalidation_reason"] == "stale" for item in history
    )


def test_reingest_invalidates_removed_facts():
    graph = TemporalGraph()
    graph.record_document_state(
        "doc2",
        [
            {"fact_id": "doc2_n0", "content": "old alpha"},
            {"fact_id": "doc2_n1", "content": "old beta"},
        ],
        timestamp=100.0,
    )
    graph.record_document_state(
        "doc2",
        [{"fact_id": "doc2_n1", "content": "old beta"}],
        timestamp=150.0,
    )

    assert graph.is_fact_active("doc2_n1", as_of=200.0) is True
    assert graph.is_fact_active("doc2_n0", as_of=200.0) is False


def test_a_replaced_text_is_returned_for_the_time_when_it_was_valid():
    graph = TemporalGraph()
    graph.record_document_state(
        "doc", [{"fact_id": "doc_n0", "content": "The office is in Berlin."}], timestamp=100.0
    )
    graph.record_document_state(
        "doc", [{"fact_id": "doc_n0", "content": "The office is in Paris."}], timestamp=200.0
    )

    facts = graph.get_active_facts("doc", as_of=150.0)

    assert [fact["content"] for fact in facts] == ["The office is in Berlin."]
    # Only the newest text is stored in the document, and it was not valid at this time.
    assert graph.is_fact_active("doc_n0", as_of=150.0) is False
    assert graph.get_invalidated_fact_ids("doc", as_of=150.0) == {"doc_n0"}
    assert graph.is_fact_active("doc_n0", as_of=250.0) is True
    assert graph.get_invalidated_fact_ids("doc", as_of=250.0) == set()


def test_a_fact_is_not_valid_before_its_first_observation():
    graph = TemporalGraph()
    graph.record_document_state("doc", [{"fact_id": "doc_n0", "content": "alpha"}], timestamp=100.0)

    assert graph.is_fact_active("doc_n0", as_of=50.0) is False
    assert graph.get_invalidated_fact_ids("doc", as_of=50.0) == {"doc_n0"}
    assert graph.get_active_facts("doc", as_of=50.0) == []
    assert graph.is_fact_active("unknown_n0", as_of=50.0) is True


def test_a_removed_fact_is_returned_for_the_time_before_its_removal():
    graph = TemporalGraph()
    alpha = {"fact_id": "doc_n0", "content": "alpha"}
    beta = {"fact_id": "doc_n1", "content": "beta"}
    graph.record_document_state("doc", [alpha, beta], timestamp=100.0)
    graph.record_document_state(
        "other", [{"fact_id": "other_n0", "content": "gamma"}], timestamp=100.0
    )
    graph.record_document_state("doc", [alpha], timestamp=200.0)

    def contents(**options):
        return sorted(fact["content"] for fact in graph.get_active_facts("doc", **options))

    assert contents(as_of=150.0) == ["alpha", "beta"]
    assert contents(as_of=250.0) == ["alpha"]
    assert contents(as_of=250.0, include_invalidated=True) == ["alpha"]
    assert contents() == ["alpha"]


def test_new_metadata_does_not_hide_an_unchanged_text():
    graph = TemporalGraph()
    for importance, timestamp in ((0.1, 100.0), (0.2, 200.0)):
        graph.record_document_state(
            "doc",
            [{"fact_id": "doc_n0", "content": "alpha", "metadata": {"importance": importance}}],
            timestamp=timestamp,
        )

    assert graph.is_fact_active("doc_n0", as_of=150.0) is True
    assert graph.get_invalidated_fact_ids("doc", as_of=150.0) == set()


def test_search_timeline_filters_by_query():
    graph = TemporalGraph()
    graph.record_event(
        "document_ingested", doc_id="doc3", summary="Captured auth policy", timestamp=100.0
    )
    graph.record_event(
        "search_semantic", doc_id="doc3", summary="billing question", timestamp=120.0
    )

    events = graph.search_timeline(query="auth", doc_id="doc3")

    assert len(events) == 1
    assert events[0]["event_type"] == "document_ingested"


def test_timestamp_coercion_is_utc_for_naive_dates_and_accepts_unix_strings():
    from src.temporal_graph import coerce_timestamp

    assert coerce_timestamp("1970-01-01T00:00:00") == 0
    assert coerce_timestamp("1700000000.25") == 1700000000.25
    assert coerce_timestamp("20261024") == coerce_timestamp("2026-10-24T00:00:00Z")


@pytest.mark.parametrize("value", ["yesterday", "", "2026-13-01"])
def test_an_invalid_time_is_named_in_the_error(value):
    with pytest.raises(ValueError, match=f"Invalid time '{value}'.*ISO 8601"):
        coerce_timestamp(value)


@pytest.mark.parametrize("value", [1e20, "1e20", "nan", float("inf"), -1e18])
def test_a_time_outside_the_supported_range_does_not_change_a_fact(value):
    """A stored time that has no text form would break every later query."""
    graph = TemporalGraph()
    graph.record_document_state("doc", [{"fact_id": "doc_n0", "content": "A"}], timestamp=1000)
    with pytest.raises(ValueError, match="outside the supported range"):
        graph.invalidate_fact("doc_n0", reason="wrong", timestamp=value)

    assert graph.is_fact_active("doc_n0")
    assert len(graph.search_timeline()) == 2


def test_the_history_has_a_limit(monkeypatch):
    monkeypatch.setattr("src.temporal_graph.MAX_TIMELINE_EVENTS", 10)
    monkeypatch.setattr("src.temporal_graph.MAX_FACT_VERSIONS", 3)
    graph = TemporalGraph()
    for i in range(1, 9):
        graph.record_document_state(
            "doc", [{"fact_id": "doc_n0", "content": f"text {i}"}], timestamp=i * 1000
        )
    graph.forget_document("other")
    graph.record_access("doc", timestamp=9000)

    assert [fact["version"] for fact in graph.list_fact_history(doc_id="doc")] == [8, 7, 6]
    assert graph.get_active_facts("doc")[0]["content"] == "text 8"
    events = graph.search_timeline(limit=None)
    assert len(events) == 10 and events[0]["event_type"] == "access"
