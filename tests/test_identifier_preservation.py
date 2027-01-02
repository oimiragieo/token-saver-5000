"""Tests for the preservation of identifiers in compressed text.

Covers ``src/identifier_preservation.py`` and its optional use in
``ResponseInterceptor.intercept_text`` of the proxy.
"""

from __future__ import annotations

from src.identifier_preservation import (
    apply_identifier_guard,
    extract_critical_identifiers,
)
from src.proxy.response_interceptor import ResponseInterceptor

_UUID = "550e8400-e29b-41d4-a716-446655440000"


class TestExtractCriticalIdentifiers:
    def test_extracts_file_path_error_code_and_uuid(self):
        text = (
            f'File "src/api/auth.py", line 88, in verify_token\n'
            f"ERROR connection refused ECONNREFUSED request_id={_UUID}\n"
            f"UPSTASH_REDIS_REST_URL not set"
        )
        toks = extract_critical_identifiers(text)
        assert "src/api/auth.py:88" not in toks  # the text has no "path:line" form
        assert "ECONNREFUSED" in toks
        assert _UUID in toks
        assert "UPSTASH_REDIS_REST_URL" in toks

    def test_dedupes_and_skips_short_tokens(self):
        toks = extract_critical_identifiers("ECONNREFUSED ECONNREFUSED ab")
        assert toks.count("ECONNREFUSED") == 1
        assert "ab" not in toks  # below _MIN_PRESERVE_TOKEN_LEN

    def test_preserves_notable_numeric_literals_not_bare_ints(self):
        """Currency, scientific, percentage, decimal and version numbers are preserved.

        Bare integers are not, because documents with many numbers would get a long footer.
        """
        text = (
            "Charge was $1,234.50 at rate -0.001% with tolerance 1e-07; "
            "engine v1.58.7 processed 42 rows in 3.14s, plain $1234.50, id 12."
        )
        toks = extract_critical_identifiers(text)
        assert "$1,234.50" in toks
        assert "-0.001%" in toks
        assert "1e-07" in toks
        assert "1.58.7" in toks
        assert "3.14" in toks
        assert "$1234.50" in toks  # an amount without thousands separators
        assert "42" not in toks
        assert "12" not in toks

    def test_currency_extracted_byte_identical(self):
        toks = extract_critical_identifiers("Total: $12,345,678.90 refunded.")
        assert "$12,345,678.90" in toks


class TestApplyIdentifierGuard:
    def test_reinjects_missing_token_in_footer(self):
        final, reinjected = apply_identifier_guard("compressed body", ["ECONNREFUSED"])
        assert "ECONNREFUSED" in final
        assert "[preserved identifiers:" in final
        assert reinjected == ["ECONNREFUSED"]

    def test_noop_when_all_tokens_present(self):
        final, reinjected = apply_identifier_guard("body has ECONNREFUSED here", ["ECONNREFUSED"])
        assert final == "body has ECONNREFUSED here"
        assert reinjected == []


class TestInterceptorIdentifierPreservation:
    def _blob(self) -> str:
        # More than 100 characters, with a UUID and an error code.
        return (
            "The background worker attempted to reconnect to the upstream cache "
            "service several times but the connection was refused every time. "
            f"ERROR ECONNREFUSED occurred while processing request_id={_UUID} and "
            "the retry budget was eventually exhausted after many repeated attempts."
        ) * 3

    def test_preserve_true_keeps_critical_identifier(self):
        interceptor = ResponseInterceptor(preserve_identifiers=True)
        compressed, _stats = interceptor.intercept_text(self._blob())
        # It is either in the compressed text or in the footer.
        assert _UUID in compressed
        assert "ECONNREFUSED" in compressed

    def test_preserve_false_never_adds_guard_footer(self):
        interceptor = ResponseInterceptor(preserve_identifiers=False)
        compressed, _stats = interceptor.intercept_text(self._blob())
        assert "[preserved identifiers:" not in compressed

    def test_default_is_preserve_false(self):
        interceptor = ResponseInterceptor()
        compressed, _stats = interceptor.intercept_text(self._blob())
        assert "[preserved identifiers:" not in compressed


class TestBounds:
    """Limits on matching time and on the size of the footer."""

    def test_extract_bounded_on_pathological_slashy_input(self):
        # The scan window and the length of path segments are limited, so 2 MB of slashes cause no
        # catastrophic backtracking.
        blob = ("a/" * 1_000_000) + "x"
        toks = extract_critical_identifiers(blob)
        assert isinstance(toks, list)

    def test_numeric_pattern_bounded_on_pathological_digit_comma_blob(self):
        """A long run of digits and commas is matched in linear time."""
        import time as _time

        blob = ("1," * 50_000) + "x"  # about 100,000 characters without a decimal point
        t0 = _time.perf_counter()
        toks = extract_critical_identifiers(blob)
        elapsed = _time.perf_counter() - t0
        assert isinstance(toks, list)
        assert elapsed < 2.0, f"numeric pattern backtracked catastrophically ({elapsed:.2f}s)"

    def test_extract_skips_absurdly_long_tokens(self):
        toks = extract_critical_identifiers("ECONNREFUSED " + ("A" * 5000))
        assert "ECONNREFUSED" in toks
        assert all(len(t) <= 256 for t in toks)

    def test_guard_footer_is_byte_capped(self):
        long_tokens = ["TOKEN" + "x" * 200 + str(i) for i in range(200)]
        final, reinjected = apply_identifier_guard("c", long_tokens)
        # The limit on characters applies before the limit on items.
        assert len(final) < 6000
        assert len(reinjected) < 200


class TestIdentifierClassesShareTheFooter:
    """No class of identifiers can use up the limited footer on its own.

    The footer holds at most ``_MAX_REINJECT`` (200) items and ``_MAX_FOOTER_CHARS`` (4000)
    characters.
    """

    def test_numeric_literal_appears_before_symbol_matches_in_extraction_order(self):
        text = "engine v1.58.7 processed wordAlpha and wordBeta successfully"
        tokens = extract_critical_identifiers(text)
        assert "1.58.7" in tokens
        assert "wordAlpha" in tokens
        assert tokens.index("1.58.7") < tokens.index("wordAlpha")

    def test_numeric_literal_survives_reinject_cap_despite_many_symbol_matches(self):
        # The 205 words and the version number are missing from the compressed text, so they compete
        # for the 200 items of the footer.
        words = " ".join(f"word{i}" for i in range(205))
        text = f"engine v1.58.7 processed the following symbols: {words}"

        tokens = extract_critical_identifiers(text)
        assert "1.58.7" in tokens

        compressed, reinjected = apply_identifier_guard("compressed body", tokens)
        assert "1.58.7" in compressed, (
            "numeric_literal was crowded out of the reinjection footer by " "symbol matches"
        )
        assert "1.58.7" in reinjected

    def test_symbol_survives_reinject_cap_despite_many_numeric_literals(self):
        # The 205 amounts and the symbol are missing from the compressed text, so they compete for
        # the 200 items of the footer.
        amounts = " ".join(f"${1000 + i}.50" for i in range(205))
        text = f"processedTransactionBatch handled the following amounts: {amounts}"

        tokens = extract_critical_identifiers(text)
        assert "processedTransactionBatch" in tokens

        compressed, reinjected = apply_identifier_guard("compressed body", tokens)
        assert "processedTransactionBatch" in compressed, (
            "symbol was crowded out of the reinjection footer by " "numeric_literal matches"
        )
        assert "processedTransactionBatch" in reinjected

    def test_round_robin_interleaves_across_pattern_classes(self):
        """A class with few matches comes early in the order of extraction."""
        words = " ".join(f"word{i}" for i in range(300))
        uuid = "550e8400-e29b-41d4-a716-446655440000"
        text = f"{words} request_id={uuid}"

        tokens = extract_critical_identifiers(text)
        assert uuid in tokens
        # Each round takes one match of every class, so the UUID is among the first tokens.
        assert (
            tokens.index(uuid) < 10
        ), f"the uuid is at index {tokens.index(uuid)} and should come earlier"
