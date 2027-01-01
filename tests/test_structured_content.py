"""Detection of structured content and splitting into records.

Each record of a JSON array becomes a chunk of its own, so that it can be ranked and expanded
separately.
"""

from __future__ import annotations

import json

from src.structured_content import (
    detect_structured_content,
    group_records_by_size,
    split_csv_records,
    split_json_records,
    split_jsonl_records,
)


class TestDetectStructuredContent:
    def test_json_array_of_objects(self):
        text = json.dumps([{"id": 1, "name": "a"}, {"id": 2, "name": "b"}])
        assert detect_structured_content(text) == "json_array"

    def test_json_single_object(self):
        assert detect_structured_content('{"a": 1, "b": 2}') == "json_object"

    def test_jsonl(self):
        text = '{"id": 1}\n{"id": 2}\n{"id": 3}'
        assert detect_structured_content(text) == "jsonl"

    def test_csv(self):
        text = "id,name,score\n1,alice,90\n2,bob,85"
        assert detect_structured_content(text) == "csv"

    def test_prose_is_none(self):
        assert (
            detect_structured_content("The quick brown fox jumps over the lazy dog. It ran fast.")
            is None
        )

    def test_markdown_is_none(self):
        assert detect_structured_content("# Heading\n\nSome **bold** text and a [link](x).") is None

    def test_pretty_printed_array_resolves_as_array_not_jsonl(self):
        text = '[\n  {"id": 1},\n  {"id": 2}\n]'
        assert detect_structured_content(text) == "json_array"

    def test_empty_is_none(self):
        assert detect_structured_content("") is None
        assert detect_structured_content("   ") is None

    def test_malformed_json_is_none(self):
        assert detect_structured_content('[{"id": 1}, ') is None

    def test_single_element_array_not_structured(self):
        assert detect_structured_content('[{"id": 1}]') is None

    def test_prose_with_commas_not_csv(self):
        # Uneven comma counts per line -> not a table.
        assert (
            detect_structured_content("Hello, world, this is prose.\nA single line here.") is None
        )


class TestSplitJsonRecords:
    def test_splits_array_into_records(self):
        records = [{"id": i, "v": i * 2} for i in range(5)]
        out = split_json_records(json.dumps(records))
        assert out is not None
        assert len(out) == 5
        assert [json.loads(r) for r in out] == records

    def test_non_array_returns_none(self):
        assert split_json_records('{"a": 1}') is None

    def test_prose_returns_none(self):
        assert split_json_records("not json at all") is None

    def test_single_element_returns_none(self):
        assert split_json_records('[{"a": 1}]') is None

    def test_scalar_array_splits(self):
        assert split_json_records("[1, 2, 3]") == ["1", "2", "3"]

    def test_records_preserve_original_source(self):
        # Each element keeps its original text.
        out = split_json_records('[{"a": 1, "b": 2}, {"a": 3, "b": 4}]')
        assert out == ['{"a": 1, "b": 2}', '{"a": 3, "b": 4}']

    def test_split_preserves_duplicate_keys_and_exact_numbers(self):
        # Parsing and serializing would drop the duplicate key and turn 1e400 into "Infinity".
        out = split_json_records('[{"id":1,"id":2}, 1e400]')
        assert out == ['{"id":1,"id":2}', "1e400"]


class TestGroupRecordsBySize:
    def test_groups_within_budget(self):
        # 4-char records + a 1-char separator -> "aaaa\nbbbb" is 9; budget 9 packs two.
        assert group_records_by_size(["aaaa", "bbbb", "cccc"], 9, len) == ["aaaa\nbbbb", "cccc"]

    def test_all_records_preserved_in_order(self):
        records = [str(i) for i in range(20)]
        out = group_records_by_size(records, 5, len)
        assert "\n".join(out).split("\n") == records

    def test_oversized_record_is_its_own_chunk(self):
        out = group_records_by_size(["x" * 100, "y"], 10, len)
        assert out[0] == "x" * 100
        assert "y" in out[-1]

    def test_empty_records(self):
        assert group_records_by_size([], 512, len) == []


class TestSplitJsonlRecords:
    def test_splits_lines_into_records(self):
        text = '{"id": 1}\n{"id": 2}\n{"id": 3}'
        assert split_jsonl_records(text) == ['{"id": 1}', '{"id": 2}', '{"id": 3}']

    def test_preserves_original_line_source(self):
        # span-preserving: keep each line's own JSON text (dup keys, exact numbers).
        text = '{"id":1,"id":2}\n{"x": 1e400}'
        assert split_jsonl_records(text) == ['{"id":1,"id":2}', '{"x": 1e400}']

    def test_ignores_blank_lines(self):
        text = '{"a": 1}\n\n  \n{"a": 2}'
        assert split_jsonl_records(text) == ['{"a": 1}', '{"a": 2}']

    def test_single_line_returns_none(self):
        assert split_jsonl_records('{"a": 1}') is None

    def test_prose_returns_none(self):
        assert split_jsonl_records("just some prose\nmore prose") is None

    def test_line_that_is_not_json_returns_none(self):
        # one bad line poisons the whole split -> fall back to the text chunker.
        assert split_jsonl_records('{"a": 1}\nnot json\n{"a": 3}') is None

    def test_empty_returns_none(self):
        assert split_jsonl_records("") is None
        assert split_jsonl_records("   ") is None


class TestSplitCsvRecords:
    def test_splits_header_and_rows(self):
        text = "id,name,score\n1,alice,90\n2,bob,85"
        assert split_csv_records(text) == ("id,name,score", ["1,alice,90", "2,bob,85"])

    def test_preserves_original_row_source(self):
        header, rows = split_csv_records("a,b\n1,2\n3,4")
        assert header == "a,b"
        assert rows == ["1,2", "3,4"]

    def test_ignores_blank_lines(self):
        assert split_csv_records("a,b\n1,2\n\n3,4\n") == ("a,b", ["1,2", "3,4"])

    def test_multiline_quoted_field_bails(self):
        # A quoted field contains a line break: three rows, but four lines. The text is not
        # split in this case.
        text = 'a,b\n1,"line1\nline2"\n3,4'
        assert split_csv_records(text) is None

    def test_header_only_returns_none(self):
        assert split_csv_records("a,b,c") is None

    def test_empty_returns_none(self):
        assert split_csv_records("") is None
        assert split_csv_records("   ") is None
