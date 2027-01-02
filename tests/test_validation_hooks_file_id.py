"""Identifiers such as ``src/auth.py`` and ``doc-auth-layer`` are valid document identifiers."""

from __future__ import annotations

from src.validation_hooks import validate_tool_input


class TestIngestFileIdCharacterClass:
    """A ``file_id`` can contain letters, digits, ``_``, ``-``, ``.`` and ``/``."""

    def test_simple_alphanumeric_accepted(self):
        assert validate_tool_input("ingest_context", {"text": "hi", "file_id": "abc123"}) == []

    def test_underscore_accepted(self):
        assert validate_tool_input("ingest_context", {"text": "hi", "file_id": "my_doc_1"}) == []

    def test_hyphen_accepted(self):
        assert (
            validate_tool_input("ingest_context", {"text": "hi", "file_id": "doc-auth-layer"}) == []
        )

    def test_dot_accepted(self):
        """Document identifiers are often file names, such as ``auth.py``."""
        assert validate_tool_input("ingest_context", {"text": "hi", "file_id": "auth.py"}) == []

    def test_forward_slash_accepted(self):
        """Document identifiers are often paths relative to a repository."""
        assert validate_tool_input("ingest_context", {"text": "hi", "file_id": "src/auth.py"}) == []

    def test_combined_punctuation_accepted(self):
        assert (
            validate_tool_input(
                "ingest_context", {"text": "hi", "file_id": "apps/web/src/Home-v2.tsx"}
            )
            == []
        )

    def test_space_rejected(self):
        """Identifiers with spaces would need quotation marks in a shell."""
        errors = validate_tool_input("ingest_context", {"text": "hi", "file_id": "my file"})
        assert errors, f"expected rejection, got: {errors}"

    def test_backslash_rejected(self):
        errors = validate_tool_input("ingest_context", {"text": "hi", "file_id": "a\\b"})
        assert errors, f"expected rejection, got: {errors}"

    def test_dotdot_parent_rejected(self):
        """A reference to the parent directory could lead outside the storage directory."""
        errors = validate_tool_input("ingest_context", {"text": "hi", "file_id": "../secret"})
        assert errors, f"expected rejection, got: {errors}"

    def test_shell_metacharacters_rejected(self):
        """Characters with a special meaning in a shell are rejected."""
        for bad in ("$abc", "a;b", "a|b", "a&b", "a`b`", "a$(b)"):
            assert validate_tool_input("ingest_context", {"text": "hi", "file_id": bad}), bad

    def test_empty_file_id_accepted(self):
        """The argument is optional, and an empty value counts as missing."""
        assert validate_tool_input("ingest_context", {"text": "hi", "file_id": ""}) == []
