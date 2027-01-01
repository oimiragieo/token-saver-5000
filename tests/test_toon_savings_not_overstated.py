"""`estimate_token_savings` reports the saving that tiktoken measures.

The comparison uses compact JSON. Indented JSON would count its whitespace as a saving, and
counting words would treat a whole TOON row as one word, because TOON has no spaces:

    n0,0.900,src/module_0.py,function,handler_0,100

The fixture below saves about 37%.
"""

from __future__ import annotations

import json

import pytest

from src import toon_serializer as ts

tiktoken = pytest.importorskip("tiktoken", reason="tiktoken is a declared dependency here")


def _payload(n: int = 40) -> dict:
    """A list of records, the kind of data for which TOON is intended."""
    return {
        "results": [
            {
                "node_id": f"n{i}",
                "score": round(0.9 - i * 0.01, 3),
                "path": f"src/module_{i}.py",
                "kind": "function",
                "name": f"handler_{i}",
                "line": 100 + i,
            }
            for i in range(n)
        ]
    }


def _real_savings_pct(json_str: str, toon_str: str) -> float:
    enc = tiktoken.get_encoding("cl100k_base")
    j, t = len(enc.encode(json_str)), len(enc.encode(toon_str))
    assert j > 0, "control: the JSON payload tokenised to nothing"
    return (j - t) / j * 100


def test_the_reported_saving_matches_a_real_tokenizer():
    """The estimate is close to the saving measured with tiktoken."""
    payload = _payload()
    # The same baseline as in the estimator: compact JSON.
    json_str = json.dumps(payload, separators=(",", ":"))
    toon_str = ts.format_response(payload, ts.OutputFormat.TOON)

    claimed = ts.estimate_token_savings(json_str, toon_str)["savings_percentage"]
    real = _real_savings_pct(json_str, toon_str)

    assert (
        abs(claimed - real) <= 5.0
    ), f"reported {claimed}%, measured {real:.1f}% ({claimed - real:+.1f} points)"


def test_toon_really_does_save_a_lot():
    """A list of records is shorter in TOON than in compact JSON."""
    payload = _payload()
    json_str = json.dumps(payload, separators=(",", ":"))
    toon_str = ts.format_response(payload, ts.OutputFormat.TOON)

    real = _real_savings_pct(json_str, toon_str)
    # The fixture measures about 37%.
    assert real > 30.0, f"TOON saved only {real:.1f}% for a list of records"
    assert ts.estimate_token_savings(json_str, toon_str)["savings_percentage"] > 30.0


def test_it_does_not_divide_by_zero_on_empty_input():
    out = ts.estimate_token_savings("", "")
    assert out["savings_percentage"] == 0


def test_toon_encode_handler_compares_with_compact_json():
    """savings_percent of toon_encode is computed from tokens and compact JSON."""
    import asyncio

    from src.handlers.experimental_handlers import handle_toon_encode

    rows = [
        {
            "id": i,
            "title": f"Result {i}",
            "url": f"https://example.com/{i}",
            "score": round(0.9 - i * 0.01, 3),
            "snippet": "Semantic compression reduces token usage.",
        }
        for i in range(12)
    ]

    raw = handle_toon_encode(None, {"data": rows})
    if asyncio.iscoroutine(raw):
        raw = asyncio.run(raw)
    out = json.loads(raw)

    assert out.get("original_tokens", 0) > 0, f"no baseline tokens to compare: {out}"
    assert out.get("toon_output"), "handler produced no TOON output"

    # The baseline must be compact JSON, byte-for-byte.
    assert out["original_chars"] == len(
        json.dumps(rows, separators=(",", ":"))
    ), "the baseline must be compact JSON"
    assert out["original_chars"] < len(
        json.dumps(rows, indent=2)
    ), "compact JSON must be shorter than indented JSON"

    # savings_percent is computed from tokens, not from characters.
    expected = round(
        (out["original_tokens"] - out["toon_tokens"]) / out["original_tokens"] * 100, 1
    )
    assert out["savings_percent"] == expected, (
        f"savings_percent {out['savings_percent']} does not equal the token savings " f"{expected}"
    )
    assert out["char_savings_percent"] != out["savings_percent"], (
        "char and token savings are identical, so this fixture cannot detect the two "
        "being conflated — pick a payload where they differ"
    )


def test_estimator_normalizes_a_pretty_printed_baseline():
    """Removing the whitespace of indented JSON does not count as a saving of TOON."""
    payload = {"rows": [{"id": i, "name": f"item {i}", "note": "n" * 20} for i in range(10)]}
    toon = ts.format_response(payload, ts.OutputFormat.TOON)

    pretty = json.dumps(payload, indent=2, sort_keys=True)
    compact = json.dumps(payload, sort_keys=True, separators=(",", ":"))

    assert len(pretty) > len(compact), "fixture has no whitespace to normalize away"

    from_pretty = ts.estimate_token_savings(pretty, toon)
    from_compact = ts.estimate_token_savings(compact, toon)
    assert from_pretty == from_compact, (
        f"formatting changed the reported saving ({from_pretty['savings_percentage']}% vs "
        f"{from_compact['savings_percentage']}%) — the baseline is not normalized, so we are "
        "billing TOON for our own indentation"
    )


def test_estimator_does_not_zero_out_non_json_input():
    """Text that is not JSON is counted as it is, not as zero tokens."""
    out = ts.estimate_token_savings("not json at all, just some prose", "prose")
    assert out["json_tokens"] > 0, "non-JSON baseline was zeroed instead of counted"
