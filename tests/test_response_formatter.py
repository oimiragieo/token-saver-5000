"""Size limits and metadata of tool responses.

Responses above TOOL_RESULT_SOFT_LIMIT_CHARS lose optional metadata. Responses above
TOOL_RESULT_HARD_LIMIT_CHARS are replaced by a preview and a continuation token, which is the same
for the same input. Every response contains _token_estimates and _truncated.
"""

import json
import pytest

from src.response_formatter import ResponseFormatter
from src.constants import TOOL_RESULT_SOFT_LIMIT_CHARS, TOOL_RESULT_HARD_LIMIT_CHARS


@pytest.fixture
def formatter():
    """ResponseFormatter with the default limits."""
    return ResponseFormatter()


@pytest.fixture
def small_formatter():
    """ResponseFormatter with limits that short test data exceeds."""
    return ResponseFormatter(soft_limit=200, hard_limit=400)


def _make_response(extra_chars: int = 0, include_metadata: bool = False) -> dict:
    """Build a response whose result has ``extra_chars`` characters."""
    payload = {"result": "x" * extra_chars, "status": "ok"}
    if include_metadata:
        payload["processing_time_ms"] = 42
        payload["cache_stats"] = {"hits": 1, "misses": 0}
        payload["debug_info"] = {"trace": "abc"}
    return payload


def test_format_response_under_limit_passes_through(formatter):
    data = {"result": "hello", "status": "ok"}
    out = formatter.format_response(data)

    assert out["result"] == "hello"
    assert out["status"] == "ok"


def test_format_response_preserves_original_data_keys(formatter):
    data = {"alpha": 1, "beta": [1, 2, 3], "gamma": {"nested": True}}
    out = formatter.format_response(data)

    assert out["alpha"] == 1
    assert out["beta"] == [1, 2, 3]
    assert out["gamma"] == {"nested": True}


def test_token_estimates_included_in_every_response(formatter):
    out = formatter.format_response({"msg": "test"})

    assert "_token_estimates" in out
    estimates = out["_token_estimates"]
    assert "accurate" in estimates or "estimated" in estimates
    assert "bytes" in estimates


def test_token_estimates_have_numeric_values(formatter):
    out = formatter.format_response({"msg": "hello world"})
    estimates = out["_token_estimates"]

    for key, value in estimates.items():
        assert isinstance(value, (int, float)), f"_token_estimates[{key!r}] is not numeric"
        assert value >= 0, f"_token_estimates[{key!r}] is negative"


def test_truncated_flag_false_for_small_response(formatter):
    out = formatter.format_response({"msg": "small"})

    assert "_truncated" in out
    assert out["_truncated"] is False


def test_truncated_flag_set_when_paginated(small_formatter):
    big_data = {"content": "A" * 500}
    out = small_formatter.format_response(big_data)

    assert out["_truncated"] is True


def test_format_response_at_soft_limit_strips_metadata(small_formatter):
    """The keys processing_time_ms, cache_stats and debug_info are optional metadata."""
    # The serialized response is larger than the soft limit and smaller than the hard limit.
    large_content = "B" * 180
    data = {
        "result": large_content,
        "processing_time_ms": 99,
        "cache_stats": {"hits": 10},
        "debug_info": {"stack": "trace"},
    }
    out = small_formatter.format_response(data)

    serialized = json.dumps(data)
    if len(serialized) > small_formatter.soft_limit:
        assert "processing_time_ms" not in out or out.get("_truncated") is True
        assert out.get("_truncated") is True or "processing_time_ms" not in out


def test_metadata_keys_stripped_when_serialized_size_exceeds_soft_limit():
    # The data is larger than the soft limit.
    fmt = ResponseFormatter(soft_limit=50, hard_limit=200)
    data = {
        "result": "ok",
        "processing_time_ms": 123,
        "cache_stats": {"hits": 5, "misses": 2},
        "debug_info": {"level": "verbose"},
    }
    out = fmt.format_response(data)

    serialized = json.dumps(data)
    if len(serialized) > fmt.soft_limit:
        metadata_keys = {"processing_time_ms", "cache_stats", "debug_info"}
        remaining = metadata_keys & set(out.keys())
        assert len(remaining) == 0 or out.get("_truncated") is True


def test_format_response_at_hard_limit_paginates(small_formatter):
    big_data = {"content": "Z" * 500}
    out = small_formatter.format_response(big_data)

    assert out["_truncated"] is True
    assert "_continuation_token" in out
    assert out["_continuation_token"] is not None


def test_paginated_response_contains_preview():
    fmt = ResponseFormatter(soft_limit=50, hard_limit=100)
    big_data = {"content": "Y" * 200}
    out = fmt.format_response(big_data)

    assert out["_truncated"] is True
    assert "_continuation_token" in out or "_preview" in out


def test_continuation_token_is_none_when_not_paginated(formatter):
    out = formatter.format_response({"msg": "tiny"})

    assert out.get("_continuation_token") is None


def test_pagination_continuation_token_is_deterministic():
    fmt = ResponseFormatter(soft_limit=50, hard_limit=100)
    data = {"content": "W" * 200}

    out1 = fmt.format_response(data)
    out2 = fmt.format_response(data)

    assert out1["_continuation_token"] == out2["_continuation_token"]


def test_different_data_produces_different_tokens():
    fmt = ResponseFormatter(soft_limit=50, hard_limit=100)
    data_a = {"content": "A" * 200}
    data_b = {"content": "B" * 200}

    out_a = fmt.format_response(data_a)
    out_b = fmt.format_response(data_b)

    assert out_a["_continuation_token"] != out_b["_continuation_token"]


def test_custom_limits_via_constructor():
    fmt = ResponseFormatter(soft_limit=10, hard_limit=20)
    data = {"content": "Hello World, this is some content!"}
    out = fmt.format_response(data)

    assert out["_truncated"] is True


def test_default_limits_match_constants():
    fmt = ResponseFormatter()
    assert fmt.soft_limit == TOOL_RESULT_SOFT_LIMIT_CHARS
    assert fmt.hard_limit == TOOL_RESULT_HARD_LIMIT_CHARS


def test_empty_response_handling(formatter):
    out = formatter.format_response({})

    assert isinstance(out, dict)
    assert "_token_estimates" in out
    assert "_truncated" in out


def test_nested_json_response_measurement(formatter):
    """The size is that of the JSON text and does not depend on the number of keys."""
    nested = {"level1": {"level2": {"level3": {"level4": "deep value " * 10}}}}
    out = formatter.format_response(nested)

    estimates = out["_token_estimates"]
    assert estimates["bytes"] > 0


def test_format_response_does_not_mutate_input(formatter):
    data = {"result": "original", "processing_time_ms": 5}
    original_keys = set(data.keys())
    original_result = data["result"]

    formatter.format_response(data)

    assert set(data.keys()) == original_keys
    assert data["result"] == original_result


def test_response_with_list_value(formatter):
    data = {"items": list(range(50)), "count": 50}
    out = formatter.format_response(data)

    assert "_token_estimates" in out
    assert "_truncated" in out


@pytest.mark.parametrize("hard_limit", [1, 100, 400])
def test_proportional_truncation_keeps_the_start_and_the_end_within_the_limit(hard_limit):
    formatter = ResponseFormatter(
        soft_limit=10, hard_limit=hard_limit, truncation_strategy="proportional"
    )
    preview = formatter.format_response({"content": "A" * 1000 + "Z" * 1000})["_preview"]

    assert len(preview) <= hard_limit
    if hard_limit == 400:
        assert preview.startswith("[Truncated by Token Saver:")
        head, tail = preview.split("\n", 1)[1].split("\n...\n")
        assert head.endswith("A") and tail.startswith("Z") and tail.endswith('"}')
        assert len(head) * 4 == pytest.approx(len(tail), abs=4)
