"""Tests for the generic fallback strategy of CLIOutputOptimizer.

Covers:
- the rules of `_generic_conservative` in isolation
- `filter(..., fallback_strategy=...)`: it applies only to "unknown" commands and to log output
  that `_log_dedup` barely compresses, `command_detected` keeps the detected type and
  `strategy_applied` names the fallback; without the parameter nothing changes
- a log of repeated retries, which must shrink by at least 30% and keep every identifier
- unique prose, which must stay almost unchanged (less than 5% savings)
- the limits of the strategy: no deduplication across the whole text, JSON and YAML lines are
  protected, blocks of up to 8 stack frames stay complete, blank runs never disappear, and a
  run with distinct URLs, UUIDs or error codes stays complete
- only timestamps and UUIDs are masked when lines are compared, never numbers or hex values
- a line with ``\\r`` passes unchanged, apart from ``\\r\\n`` to ``\\n``
- lines longer than `_MAX_COLLAPSE_LINE_CHARS` are never collapsed or masked
"""

from __future__ import annotations

from src.cli_output_optimizer import CLIOutputOptimizer, STRATEGY_MAP
from src.identifier_preservation import apply_identifier_guard, extract_critical_identifiers

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _retry_storm_lines(n: int = 300) -> list[str]:
    """`n` retry log lines that differ only in their timestamp, so they mask to one shape."""
    lines = []
    for i in range(n):
        minute, second = divmod(i, 60)
        ts = f"2026-07-21T10:{minute:02d}:{second:02d}.123Z"
        lines.append(f"{ts} [WARN] retry failed: connection refused to db.internal:5432")
    return lines


def _distinct_batch_lines(n: int = 20) -> list[str]:
    """`n` lines of the same form with different data, which must never collapse."""
    return [f"processed batch {i}: {i * 137} records, ${i * 42}.50 total" for i in range(n)]


def _python_traceback_lines(n_frames: int = 38) -> list[str]:
    """A Python-style traceback with `n_frames` header+context-line frames."""
    lines = ["Traceback (most recent call last):"]
    for i in range(n_frames):
        lines.append(f'  File "src/module_{i}.py", line {100 + i}, in function_{i}')
        lines.append(f"    do_something_{i}()")
    lines.append("ValueError: something went wrong at the deepest frame")
    return lines


def build_retry_storm_fixture() -> tuple[str, list[str]]:
    """About 400 lines of tool output and the identifiers that must remain in it.

    The output consists of progress lines, 300 retry messages with timestamps, 10 equal npm
    warnings, a Python traceback with 38 frames and a few unique lines with identifiers.
    """
    lines: list[str] = []

    # Progress lines, which are dropped. They contain only dots, because a "%" anywhere makes
    # detect_command classify the whole text as "progress_output" instead of "unknown".
    lines.append("Connecting to upstream service...")
    lines.append("..")
    lines.append("...")
    lines.append("....")
    lines.append("Connected.")
    lines.append("")
    lines.append("")
    lines.append("")  # blank run of 3 -> collapses to 1

    lines.extend(_retry_storm_lines(300))

    lines.extend(["npm warn deprecated inflight@1.0.6 this module is not supported"] * 10)

    lines.extend(_python_traceback_lines(38))

    critical_ids = [
        "ECONNREFUSED",
        "src/api/webhooks/stripe.ts:98",
        "https://api.gotcontext.ai/v1/compress",
        "550e8400-e29b-41d4-a716-446655440000",
        "CLERK_SECRET_KEY",
    ]
    lines.append("Fatal: ECONNREFUSED while calling connectToDB")
    lines.append("  at connectToDB (src/api/webhooks/stripe.ts:98:12)")
    lines.append("  URL: https://api.gotcontext.ai/v1/compress")
    lines.append("  project: 550e8400-e29b-41d4-a716-446655440000")
    lines.append("  env: CLERK_SECRET_KEY missing")

    return "\n".join(lines), critical_ids


UNIQUE_PROSE_FIXTURE = (
    "The quarterly report highlights steady growth across every major region.\n"
    "Local partnerships have accelerated distribution ahead of the original roadmap.\n"
    "Customer feedback remains overwhelmingly positive across every surveyed segment.\n"
    "The support team continues to close tickets faster than the target service level.\n"
    "Leadership expects the next two quarters to test the durability of these gains.\n"
    "Seasonal demand shifts and new competitors may pressure margins in adjacent categories.\n"
    "Engineering shipped four major releases this quarter, each with its own retrospective.\n"
    "Marketing attributes the lift to a redesigned onboarding sequence launched in March.\n"
    "Finance flagged a modest increase in cloud spend tied to the new analytics pipeline.\n"
    "Overall sentiment across every department remains cautiously optimistic heading into Q3.\n"
)


# ---------------------------------------------------------------------------
# STRATEGY_MAP + filter() wiring
# ---------------------------------------------------------------------------


class TestStrategyMapAndFilterWiring:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_generic_registered_in_strategy_map(self):
        assert STRATEGY_MAP["generic"] == "_generic_conservative"

    def test_unknown_without_fallback_still_passthrough(self):
        plain = "Hello world.\nThis is a simple sentence.\nNothing special here.\n" * 2
        result = self.opt.filter(plain)
        assert result.command_detected == "unknown"
        assert result.strategy_applied == "passthrough"

    def test_unknown_with_fallback_generic_applies_strategy(self):
        text = "\n".join(f"2026-07-21T10:00:{i:02d}.000Z [WARN] retry to db" for i in range(6))
        result = self.opt.filter(text, fallback_strategy="generic")
        assert result.command_detected == "unknown"  # truthful — still don't know the TYPE
        assert result.strategy_applied == "_generic_conservative"
        assert "similar lines elided" in result.filtered_text

    def test_fallback_strategy_ignored_when_command_type_known(self):
        git_diff = (
            "diff --git a/src/main.py b/src/main.py\n"
            "index abc1234..def5678 100644\n"
            "--- a/src/main.py\n"
            "+++ b/src/main.py\n"
            "@@ -10,6 +10,8 @@ def main():\n"
            '     print("hello")\n'
            '+    print("world")\n'
        )
        result = self.opt.filter(git_diff, fallback_strategy="generic")
        assert result.command_detected == "git_diff"
        assert result.strategy_applied == "_git_diff_stats"

    def test_command_hint_generic_forces_strategy_directly(self):
        text = "some plain unclassified text with no signal " * 10
        result = self.opt.filter(text, command_hint="generic")
        assert result.strategy_applied == "_generic_conservative"


# ---------------------------------------------------------------------------
# log_output uses the generic strategy if _log_dedup, which removes only consecutive exact
# duplicates, barely compresses. This needs fallback_strategy="generic".
# ---------------------------------------------------------------------------


def _py_traceback(n_frames: int) -> str:
    """A Python traceback with exactly *n_frames* File/context frame units."""
    lines = ["Traceback (most recent call last):"]
    for i in range(n_frames):
        lines.append(f'  File "module_{i}.py", line {i + 1}, in func_{i}')
        lines.append(f"    result = step_{i}(payload)")
    lines.append("ValueError: pipeline failed at the final step")
    return "\n".join(lines)


# A >8-frame traceback repeated twice: classifies log_output (duplicated ->
# <70% unique), _log_dedup gets 0% (no consecutive-identical lines), the
# generic pipeline elides each >8-frame block.
_TB10 = _py_traceback(10)
_REPEATED_TRACEBACK = _TB10 + "\n" + _TB10

# Cycling timestamps (4 distinct, x3): classifies log_output (33% unique),
# _log_dedup gets 0% (dups non-consecutive), every line masks to the same
# shape -> generic masked-run collapse fires.
_TS_CYCLE = "\n".join(
    f"2026-01-01T00:00:0{s}.000Z [WARN] connection retry to primary"
    for _ in range(3)
    for s in range(1, 5)
)


class TestLogOutputGenericFallback137c:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    @staticmethod
    def _char_savings_pct(before: str, after: str) -> float:
        return (1.0 - len(after) / len(before)) * 100.0 if before else 0.0

    def test_log_output_repeated_long_traceback_falls_back_and_elides(self):
        # Precondition: this classifies log_output and _log_dedup no-ops.
        assert self.opt.detect_command(_REPEATED_TRACEBACK) == "log_output"
        dedup_only = self.opt._log_dedup(_REPEATED_TRACEBACK)
        assert self._char_savings_pct(_REPEATED_TRACEBACK, dedup_only) < 5.0

        result = self.opt.filter(_REPEATED_TRACEBACK, fallback_strategy="generic")
        assert result.command_detected == "log_output"
        assert "generic" in result.strategy_applied  # truthful fallback surfaced
        assert "frames elided" in result.filtered_text
        assert self._char_savings_pct(_REPEATED_TRACEBACK, result.filtered_text) > 20.0
        # The kept top/bottom frames survive verbatim (execution-critical).
        assert 'File "module_0.py"' in result.filtered_text
        assert "ValueError: pipeline failed at the final step" in result.filtered_text

    def test_log_output_timestamp_cycle_falls_back_and_collapses(self):
        assert self.opt.detect_command(_TS_CYCLE) == "log_output"
        dedup_only = self.opt._log_dedup(_TS_CYCLE)
        assert self._char_savings_pct(_TS_CYCLE, dedup_only) < 5.0

        result = self.opt.filter(_TS_CYCLE, fallback_strategy="generic")
        assert result.command_detected == "log_output"
        assert "generic" in result.strategy_applied
        assert "similar lines elided" in result.filtered_text
        assert self._char_savings_pct(_TS_CYCLE, result.filtered_text) > 20.0

    def test_log_output_exact_dup_storm_keeps_log_dedup(self):
        # _log_dedup compresses 80 identical lines well, so the fallback must not run.
        blob = "\n".join(["checkpoint saved for shard, continuing"] * 80)
        assert self.opt.detect_command(blob) == "log_output"
        result = self.opt.filter(blob, fallback_strategy="generic")
        assert result.strategy_applied == "_log_dedup"
        assert "(repeated 80 times)" in result.filtered_text
        assert self._char_savings_pct(blob, result.filtered_text) >= 95.0

    def test_fallback_only_applies_to_log_output_not_other_known_types(self):
        # git_diff and test_output keep their own strategy even with the fallback enabled.
        git_diff = (
            "diff --git a/src/main.py b/src/main.py\n"
            "index abc1234..def5678 100644\n"
            "--- a/src/main.py\n"
            "+++ b/src/main.py\n"
            "@@ -10,6 +10,8 @@ def main():\n"
            '     print("hello")\n'
            '+    print("world")\n'
        )
        r1 = self.opt.filter(git_diff, fallback_strategy="generic")
        assert r1.command_detected == "git_diff"
        assert r1.strategy_applied == "_git_diff_stats"

        test_out = "\n".join(
            [
                "============ test session starts ============",
                "tests/test_a.py::test_one PASSED",
                "tests/test_b.py::test_two PASSED",
                "tests/test_c.py::test_three FAILED",
                "tests/test_d.py::test_four PASSED",
                "============ 1 failed, 3 passed ============",
            ]
        )
        r2 = self.opt.filter(test_out, fallback_strategy="generic")
        assert r2.command_detected == "test_output"
        assert r2.strategy_applied == "_test_failure_focus"

    def test_log_output_without_optin_stays_log_dedup(self):
        # Same repeated-traceback blob, NO fallback_strategy -> unchanged
        # behavior for the shared filter() callers (MCP / /v1/filter-cli / wrap).
        result = self.opt.filter(_REPEATED_TRACEBACK)
        assert result.command_detected == "log_output"
        assert result.strategy_applied == "_log_dedup"
        assert result.filtered_text == self.opt._log_dedup(_REPEATED_TRACEBACK)

    def test_log_output_distinct_lines_not_corrupted_after_fallback(self):
        # The repeated lines are shortened, the three different error lines are kept.
        blob = (
            _TS_CYCLE
            + "\n"
            + "\n".join(
                [
                    "ERROR disk full on volume /data/alpha code E1001",
                    "ERROR disk full on volume /data/beta code E1002",
                    "ERROR disk full on volume /data/gamma code E1003",
                ]
            )
        )
        assert self.opt.detect_command(blob) == "log_output"
        result = self.opt.filter(blob, fallback_strategy="generic")
        assert "generic" in result.strategy_applied
        for token in ("alpha", "beta", "gamma", "E1001", "E1002", "E1003"):
            assert token in result.filtered_text, f"distinct token {token!r} was lost"

    def test_log_output_masked_collapse_preserves_temporal_envelope(self):
        # Collapsing a run must keep its first and last line verbatim and count the lines in
        # between, so the start, the end and the number of events remain visible.
        first = "2026-01-01T00:00:01.000Z [WARN] connection retry to primary"
        last = "2026-01-01T00:00:04.000Z [WARN] connection retry to primary"
        result = self.opt.filter(_TS_CYCLE, fallback_strategy="generic")
        out_lines = result.filtered_text.splitlines()
        assert out_lines[0] == first, "start of the temporal envelope must survive verbatim"
        assert out_lines[-1] == last, "end of the temporal envelope must survive verbatim"
        # "similar" instead of "repeated": the removed lines were not identical.
        assert "similar lines elided" in result.filtered_text


# ---------------------------------------------------------------------------
# (a) CR-resolve
# ---------------------------------------------------------------------------


class TestCrResolve:
    """Carriage returns are not interpreted.

    A line with ``\\r`` passes unchanged. Only ``\\r\\n`` is normalized to ``\\n``.
    """

    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_crlf_is_normalized_to_plain_newline(self):
        text = "line one\r\nline two\r\nline three"
        result = self.opt._generic_conservative(text)
        assert "line one" in result
        assert "line two" in result
        assert "line three" in result
        assert "\r" not in result  # CRLF normalized away, not a lone \r

    def test_lone_cr_data_line_passes_through_verbatim(self):
        """A data line that contains ``\\r`` keeps every field."""
        text = "field1\rfield2\rfield3"
        result = self.opt._generic_conservative(text)
        assert result == text
        assert "field1" in result
        assert "field2" in result
        assert "field3" in result

    def test_cr_percentage_sequence_is_kept(self):
        """Percentages that are overwritten with carriage returns are not shortened."""
        text = "Downloading 10%\rDownloading 50%\rDownloading 100%\nNext line"
        result = self.opt._generic_conservative(text)
        assert result == text

    def test_cr_single_overwrite_with_real_pre_segment_survives_whole(self):
        """Text before a single `\\r`, such as "discount 95%", is kept."""
        text = "discount 95%\rprice=10"
        result = self.opt._generic_conservative(text)
        assert result == text
        assert "discount 95%" in result
        assert "price=10" in result

    def test_cr_old_mac_style_record_survives_whole(self):
        text = "record_one_data\rrecord_two_data\rrecord_three_data"
        result = self.opt._generic_conservative(text)
        assert result == text

    def test_spinner_sequence_with_lone_cr_passes_through(self):
        """Only the leading spinner character is removed. The rest keeps its ``\\r``."""
        text = "⠋ loading\r⠙ loading\r⠹ loading\nDone"
        result = self.opt._generic_conservative(text)
        assert "\r" in result
        assert result.count("\r") == 2
        assert "loading" in result
        assert "Done" in result


# ---------------------------------------------------------------------------
# (b) progress noise
# ---------------------------------------------------------------------------


class TestProgressNoiseDrop:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_bare_percentage_lines_dropped(self):
        text = "Downloading\n  10%\n  50%\n  100%\nDone"
        result = self.opt._generic_conservative(text)
        assert "10%" not in result
        assert "50%" not in result
        assert "100%" not in result
        assert "Downloading" in result
        assert "Done" in result

    def test_spinner_only_lines_dropped(self):
        text = "⠋ loading\n⠙ loading\nDone"
        result = self.opt._generic_conservative(text)
        assert "⠋" not in result
        assert "Done" in result

    def test_dots_only_lines_dropped(self):
        text = "Working\n...\n....\nDone"
        result = self.opt._generic_conservative(text)
        assert result == "Working\nDone"

    def test_spinner_with_real_content_keeps_message(self):
        """A spinner line with a message loses the spinner character, not the message."""
        text = "⠋ candidate accepted\nDone"
        result = self.opt._generic_conservative(text)
        assert "candidate accepted" in result
        assert "⠋" not in result

    def test_spinner_with_bare_percentage_still_drops(self):
        """A spinner followed only by a percentage is progress output and is removed."""
        text = "Downloading\n⠋ 45%\nDone"
        result = self.opt._generic_conservative(text)
        assert "45%" not in result
        assert "⠋" not in result
        assert "Downloading" in result
        assert "Done" in result

    def test_multiple_leading_spinner_chars_with_message_kept(self):
        text = "⠋⠙ processing request\nDone"
        result = self.opt._generic_conservative(text)
        assert "processing request" in result
        assert "⠋" not in result
        assert "⠙" not in result


# ---------------------------------------------------------------------------
# (c) exact duplicates and the protection of JSON and YAML lines
# ---------------------------------------------------------------------------


class TestExactDupCollapse:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_exact_dup_run_collapses_with_repeated_count(self):
        text = "\n".join(["npm warn deprecated inflight@1.0.6 unsupported package"] * 6)
        result = self.opt._generic_conservative(text)
        assert "(repeated 6 times)" in result
        assert result.count("npm warn deprecated") == 1

    def test_short_json_structural_lines_never_collapsed_even_if_repeated(self):
        text = "\n".join(["},"] * 5)
        result = self.opt._generic_conservative(text)
        assert result.count("},") == 5
        assert "repeated" not in result

    def test_short_yaml_structural_lines_never_collapsed_even_if_repeated(self):
        text = "\n".join(["- name:"] * 6)
        result = self.opt._generic_conservative(text)
        assert result.count("- name:") == 6
        assert "repeated" not in result

    def test_single_occurrence_is_not_annotated(self):
        text = "unique line one\nunique line two\nunique line three"
        result = self.opt._generic_conservative(text)
        assert "repeated" not in result
        assert result == text


# ---------------------------------------------------------------------------
# (d) masked near-dup collapse + the distinct-identifier exemption
# ---------------------------------------------------------------------------


class TestMaskedNearDupCollapse:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_masked_near_dup_run_collapses_to_first_and_last(self):
        # The lines differ only in their timestamp, so they collapse.
        lines = [f"2026-07-21T10:00:{i:02d}.000Z [WARN] retry connecting to db" for i in range(8)]
        result = self.opt._generic_conservative("\n".join(lines))
        assert lines[0] in result
        assert lines[-1] in result
        assert "similar lines elided" in result
        for middle in lines[1:-1]:
            assert middle not in result

    def test_masked_run_below_min_length_not_collapsed(self):
        lines = [f"2026-07-21T10:00:{i:02d}.000Z [WARN] retry" for i in range(4)]
        result = self.opt._generic_conservative("\n".join(lines))
        for line in lines:
            assert line in result
        assert "elided" not in result

    def test_masked_run_containing_url_is_not_collapsed(self):
        # Only the timestamp varies, but a line with a URL must not be collapsed.
        lines = [
            f"2026-07-21T10:00:{i:02d}.000Z [WARN] health check failed for "
            f"https://svc.internal/api/v2/health"
            for i in range(10)
        ]
        result = self.opt._generic_conservative("\n".join(lines))
        for original_line in lines:
            assert original_line in result
        assert "similar lines elided" not in result

    def test_masked_run_containing_uuid_is_not_collapsed(self):
        lines = [
            f"2026-07-21T10:00:{i:02d}.000Z [INFO] request "
            f"550e8400-e29b-41d4-a716-446655440000 processed"
            for i in range(10)
        ]
        result = self.opt._generic_conservative("\n".join(lines))
        for original_line in lines:
            assert original_line in result
        assert "similar lines elided" not in result

    def test_masked_run_containing_file_path_is_not_collapsed(self):
        lines = [
            f"2026-07-21T10:00:{i:02d}.000Z [INFO] loaded config from "
            f"src/config/settings.yaml successfully"
            for i in range(10)
        ]
        result = self.opt._generic_conservative("\n".join(lines))
        for original_line in lines:
            assert original_line in result
        assert "similar lines elided" not in result

    def test_masked_run_containing_real_error_code_is_not_collapsed(self):
        lines = [
            f"2026-07-21T10:00:{i:02d}.000Z [WARN] upstream call failed ECONNREFUSED retry"
            for i in range(10)
        ]
        result = self.opt._generic_conservative("\n".join(lines))
        for original_line in lines:
            assert original_line in result
        assert "similar lines elided" not in result

    def test_common_log_level_word_alone_does_not_exempt_the_run(self):
        # Log levels are not error codes, so lines that differ only in time are combined.
        lines = [f"2026-07-21T10:00:{i:02d}.000Z [WARN] retry to db" for i in range(8)]
        result = self.opt._generic_conservative("\n".join(lines))
        assert "similar lines elided" in result

    def test_masking_never_mutates_kept_line_content(self):
        lines = [f"2026-07-21T10:00:{i:02d}.000Z [INFO] job status ok" for i in range(3)]
        result = self.opt._generic_conservative("\n".join(lines))
        # Below the 5-line minimum -- every original timestamp survives
        # byte-identical (no placeholder text leaks into output).
        for line in lines:
            assert line in result
        assert "\x00" not in result
        assert "TS\x00" not in result

    def test_uuid_masked_as_one_unit_by_mask_line(self):
        """A UUID is replaced by one placeholder."""
        from src.cli_generic_cleanup import _mask_line

        a = _mask_line("request 550e8400-e29b-41d4-a716-446655440000 done")
        b = _mask_line("request 6ba7b810-9dad-11d1-80b4-00c04fd430c8 done")
        assert a == b
        assert "\x00UUID\x00" in a

    def test_plain_numbers_never_masked_by_mask_line(self):
        """Direct unit check: `_mask_line` leaves plain integers/decimals
        untouched -- only timestamps/UUIDs/long hex blobs are masked.
        """
        from src.cli_generic_cleanup import _mask_line

        assert _mask_line("processed batch 1: 137 records") != _mask_line(
            "processed batch 2: 274 records"
        )


# ---------------------------------------------------------------------------
# Distinct numeric data never collapses
# ---------------------------------------------------------------------------


class TestDistinctNumericData:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_distinct_batch_lines_survive_uncollapsed(self):
        """20 lines `processed batch N: ...` with different counts and amounts are not changed."""
        lines = _distinct_batch_lines(20)
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text
        assert "similar lines elided" not in result
        assert "repeated" not in result

    def test_distinct_dollar_amounts_survive_uncollapsed(self):
        lines = [
            f"charged customer_{i}: ${100 + i * 7}.50 for plan tier {i % 3}" for i in range(20)
        ]
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text

    def test_distinct_port_numbers_survive_uncollapsed(self):
        lines = [f"listening on port {8000 + i} for worker" for i in range(15)]
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text

    def test_timestamp_only_varying_run_collapses_but_counter_varying_does_not(self):
        """Lines that differ in the timestamp collapse, lines that differ in a counter do not."""
        ts_only = [f"2026-07-21T10:00:{i:02d}.000Z [INFO] heartbeat ok" for i in range(20)]
        ts_result = self.opt._generic_conservative("\n".join(ts_only))
        assert "similar lines elided" in ts_result

        counter_varying = _distinct_batch_lines(20)
        counter_result = self.opt._generic_conservative("\n".join(counter_varying))
        assert counter_result == "\n".join(counter_varying)
        assert "similar lines elided" not in counter_result

    def test_distinct_8_digit_ids_survive_uncollapsed(self):
        """Eight-digit ids look like hex values and must not be masked as such."""
        lines = [f"batch {12345678 + i}: processing" for i in range(10)]
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text
        assert "similar lines elided" not in result

    def test_mask_line_keeps_distinct_hex_looking_digit_runs(self):
        """Different numbers of eight digits stay different, although they are valid hex."""
        from src.cli_generic_cleanup import _mask_line

        a = _mask_line("batch 12345678: processing")
        b = _mask_line("batch 12345679: processing")
        assert a != b


# ---------------------------------------------------------------------------
# JSON and YAML lines bypass deduplication
# ---------------------------------------------------------------------------


class TestStructuredContentBypass:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_jsonl_block_with_varying_ids_passes_through_unchanged(self):
        lines = [f'{{"id": {i}, "name": "user_{i}", "status": "active"}}' for i in range(20)]
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text  # every JSONL record survives byte-identical

    def test_jsonl_exact_duplicate_records_not_collapsed(self):
        """Identical JSON records are kept, so that the output is valid JSONL."""
        lines = ['{"event": "heartbeat", "status": "ok"}'] * 10
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text
        assert "repeated" not in result

    def test_yaml_flat_list_with_varying_ids_passes_through_unchanged(self):
        lines = [f"- id: {i}, name: user_{i}, active: true" for i in range(20)]
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text

    def test_yaml_exact_duplicate_list_items_not_collapsed(self):
        lines = ["- status: ok, checked: true"] * 8
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text
        assert "repeated" not in result

    def test_json_structural_bracket_only_lines_survive(self):
        lines = ["{", '  "id": 1,', "},", "{", '  "id": 2,', "},"]
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text

    def test_is_structured_line_detector_directly(self):
        from src.cli_generic_cleanup import _is_structured_line

        assert _is_structured_line('{"id": 1, "name": "alice"}')
        assert _is_structured_line('{"id": 1, "name": "alice"},')
        assert _is_structured_line("},")
        assert _is_structured_line("- name: alice")
        assert _is_structured_line('"key": "value",')
        assert not _is_structured_line("npm warn deprecated inflight@1.0.6 unsupported package")
        assert not _is_structured_line("2026-07-21T10:00:00.000Z [WARN] retry failed")

    def test_oversized_json_object_line_not_collapsed_when_repeated(self):
        """Identical JSON lines of more than 2000 characters are not collapsed."""
        long_line = '{"event": "heartbeat", "payload": "' + ("x" * 2100) + '"}'
        assert len(long_line) > 2000
        lines = [long_line] * 8
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text
        assert "repeated" not in result

    def test_oversized_json_array_element_line_not_collapsed(self):
        long_line = "[" + ", ".join(str(i) for i in range(500)) + "],"
        assert len(long_line) > 2000
        lines = [long_line] * 6
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text

    def test_is_structured_line_detects_oversized_json_regardless_of_length(self):
        """Direct unit check: the shape-based detector fires on a
        >2000-char JSON object without needing (or risking) a full
        `json.loads` parse of the whole line.
        """
        from src.cli_generic_cleanup import _is_structured_line

        long_obj = '{"id": 1, "payload": "' + ("x" * 2100) + '"}'
        assert len(long_obj) > 2000
        assert _is_structured_line(long_obj)
        assert _is_structured_line(long_obj + ",")

        long_array = "[" + ", ".join(str(i) for i in range(500)) + "]"
        assert len(long_array) > 2000
        assert _is_structured_line(long_array)
        assert _is_structured_line(long_array + ",")

        long_string = '"' + ("y" * 2100) + '"'
        assert len(long_string) > 2000
        assert _is_structured_line(long_string)
        assert _is_structured_line(long_string + ",")


# ---------------------------------------------------------------------------
# Length limit
# ---------------------------------------------------------------------------


class TestLengthCeiling:
    """Lines longer than `_MAX_COLLAPSE_LINE_CHARS` are never collapsed or masked."""

    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_oversized_plain_text_line_repeated_not_collapsed(self):
        """Identical plain text lines of more than 2000 characters are not collapsed."""
        long_line = "processing record with payload=" + ("z" * 2000)
        assert len(long_line) > 2000
        lines = [long_line] * 6
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text
        assert "repeated" not in result

    def test_oversized_masked_near_dup_run_not_collapsed(self):
        """A >2000-char line that would otherwise mask-group (timestamp-
        only-varying) must still never be collapsed once past the
        length ceiling.
        """
        long_suffix = "z" * 2000
        lines = [f"2026-07-22T10:00:{i:02d}.000Z [INFO] payload={long_suffix}" for i in range(8)]
        assert all(len(ln) > 2000 for ln in lines)
        text = "\n".join(lines)
        result = self.opt._generic_conservative(text)
        assert result == text
        assert "similar lines elided" not in result

    def test_is_collapsible_content_line_rejects_oversized_lines_directly(self):
        from src.cli_generic_cleanup import _is_collapsible_content_line

        short_line = "a normal log line with plenty of content here"
        long_line = "a normal log line with plenty of content here " + ("x" * 2000)
        assert _is_collapsible_content_line(short_line)
        assert not _is_collapsible_content_line(long_line)

    def test_line_at_exactly_the_ceiling_is_still_collapsible(self):
        from src.cli_generic_cleanup import _MAX_COLLAPSE_LINE_CHARS, _is_collapsible_content_line

        exactly_at_ceiling = "x" * _MAX_COLLAPSE_LINE_CHARS
        one_over_ceiling = "x" * (_MAX_COLLAPSE_LINE_CHARS + 1)
        assert _is_collapsible_content_line(exactly_at_ceiling)
        assert not _is_collapsible_content_line(one_over_ceiling)


# ---------------------------------------------------------------------------
# (e) stack-frame elision
# ---------------------------------------------------------------------------


class TestStackFrameElision:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_long_python_traceback_elides_middle_keeps_top5_bottom2(self):
        lines = _python_traceback_lines(38)
        result = self.opt._generic_conservative("\n".join(lines))
        assert "(31 frames elided)" in result
        # Top 5 headers survive
        for i in range(5):
            assert f"function_{i}" in result
        # Bottom 2 headers survive
        for i in (36, 37):
            assert f"function_{i}" in result
        # A solidly-middle frame is gone
        assert "function_20" not in result

    def test_block_of_exactly_8_frames_never_elided(self):
        lines = _python_traceback_lines(8)
        result = self.opt._generic_conservative("\n".join(lines))
        assert "elided" not in result
        for i in range(8):
            assert f"function_{i}" in result

    def test_block_of_9_frames_elides(self):
        lines = _python_traceback_lines(9)
        result = self.opt._generic_conservative("\n".join(lines))
        assert "(2 frames elided)" in result

    def test_caused_by_starts_a_new_block(self):
        first = _python_traceback_lines(9)
        second = _python_traceback_lines(9)
        # Rename the second traceback's functions so we can distinguish them.
        second = [ln.replace("function_", "cause_function_") for ln in second]
        text = "\n".join(first + ["Caused by: ValueError: root cause"] + second)
        result = self.opt._generic_conservative(text)
        # Each block of 9 frames is shortened separately, 2 frames each.
        assert result.count("(2 frames elided)") == 2
        assert "Caused by: ValueError: root cause" in result

    def test_js_style_frames_elide_without_context_lines(self):
        lines = [f"    at handler{i} (src/server.js:{100 + i}:5)" for i in range(12)]
        result = self.opt._generic_conservative("\n".join(lines))
        assert "frames elided" in result
        assert "handler0" in result
        assert "handler11" in result
        assert "handler6" not in result


# ---------------------------------------------------------------------------
# (f) blank-run collapse
# ---------------------------------------------------------------------------


class TestBlankRunCollapse:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_blank_run_of_three_collapses_to_one(self):
        text = "line one\n\n\n\nline two"
        result = self.opt._generic_conservative(text)
        assert result == "line one\n\nline two"

    def test_blank_run_of_two_is_unchanged(self):
        text = "line one\n\n\nline two"
        result = self.opt._generic_conservative(text)
        assert result == "line one\n\n\nline two"

    def test_blank_run_never_collapses_to_zero(self):
        text = "line one\n\n\n\n\n\nline two"
        result = self.opt._generic_conservative(text)
        lines = result.splitlines()
        idx = lines.index("line one")
        assert lines[idx + 1] == ""
        assert lines[idx + 2] == "line two"


# ---------------------------------------------------------------------------
# (g) timestamp+level-only line drop
# ---------------------------------------------------------------------------


class TestTimestampOnlyLineDrop:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_timestamp_and_level_only_lines_are_dropped(self):
        text = "\n".join(
            [
                "2026-07-21T10:00:00.000Z [INFO]",
                "2026-07-21T10:00:01.000Z [INFO] request completed successfully",
                "2026-07-21T10:00:02.000Z [INFO]",
            ]
        )
        result = self.opt._generic_conservative(text)
        assert "request completed successfully" in result
        lines_out = [ln for ln in result.splitlines() if ln.strip()]
        assert len(lines_out) == 1

    def test_message_bearing_line_keeps_its_timestamp_prefix(self):
        text = "2026-07-21T10:00:00.000Z [ERROR] disk full on /data"
        result = self.opt._generic_conservative(text)
        # A time before a message is kept.
        assert result == text


# ---------------------------------------------------------------------------
# Retries: at least 30% shorter, and identifiers are kept
# ---------------------------------------------------------------------------


class TestRetryStormFixture:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_retry_storm_compresses_at_least_30_pct_with_identifiers_surviving(self):
        blob, critical_ids = build_retry_storm_fixture()

        # Like compress_tool_output: extract the tokens, apply the strategy, restore them.
        critical_tokens = extract_critical_identifiers(blob)
        result = self.opt.filter(blob, fallback_strategy="generic")
        assert result.command_detected == "unknown"
        assert result.strategy_applied == "_generic_conservative"

        compressed, _reinjected = apply_identifier_guard(result.filtered_text, critical_tokens)

        savings_pct = (1 - len(compressed) / len(blob)) * 100
        assert savings_pct >= 30.0, f"expected >=30% savings, got {savings_pct:.1f}%"

        for token in critical_ids:
            assert token in compressed, f"critical identifier lost: {token!r}"

    def test_retry_storm_middle_of_storm_is_elided(self):
        blob, _critical_ids = build_retry_storm_fixture()
        result = self.opt.filter(blob, fallback_strategy="generic")
        assert "similar lines elided" in result.filtered_text
        assert "(repeated 10 times)" in result.filtered_text
        assert "frames elided" in result.filtered_text


class TestUniqueProse:
    def setup_method(self):
        self.opt = CLIOutputOptimizer()

    def test_unique_prose_fixture_stays_below_5_pct_savings(self):
        result = self.opt.filter(UNIQUE_PROSE_FIXTURE, fallback_strategy="generic")
        assert result.command_detected == "unknown"
        savings_pct = (1 - len(result.filtered_text) / len(UNIQUE_PROSE_FIXTURE)) * 100
        assert savings_pct < 5.0, f"expected <5% savings on unique prose, got {savings_pct:.1f}%"
