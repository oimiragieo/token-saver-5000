"""Tests for the should_compress handler.

They cover the detection of binary files, the token estimate, the path validation (CWE-22) and
the recommendations SKIP, DIRECT_READ, COMPRESS and CONVERT_THEN_COMPRESS.
"""

import json
import os
import pytest
from unittest.mock import MagicMock


class TestShouldCompressExtensionDetection:
    @pytest.fixture
    def mock_context(self):
        ctx = {
            "path_validator": MagicMock(),
        }
        ctx["path_validator"].validate.side_effect = lambda p: os.path.abspath(p)
        return ctx

    @pytest.mark.asyncio
    async def test_binary_extension_detected(self, mock_context, tmp_path):
        """The extension alone decides, so the content is not read."""
        from src.handlers.resource_handlers import handle_should_compress

        # A PDF file with other content is enough for the check of the extension.
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"Fake PDF content")

        result_str = await handle_should_compress(mock_context, {"file_path": str(pdf_file)})
        result = json.loads(result_str)

        assert result["recommendation"] == "CONVERT_THEN_COMPRESS"
        assert result["needs_conversion"] is True
        assert result["is_text_readable"] is False
        assert result["content_type_detected"] == "document"
        assert "MarkItDown" in result["conversion_tool"]

    @pytest.mark.asyncio
    async def test_text_extension_detected(self, mock_context, tmp_path):
        from src.handlers.resource_handlers import handle_should_compress

        # This file is large enough for the recommendation COMPRESS.
        py_file = tmp_path / "large_file.py"
        py_file.write_text("x = 1\n" * 500)  # 3,000 characters, about 850 tokens

        result_str = await handle_should_compress(mock_context, {"file_path": str(py_file)})
        result = json.loads(result_str)

        assert result["recommendation"] == "COMPRESS"
        assert result["needs_conversion"] is False
        assert result["is_text_readable"] is True
        assert result["content_type_detected"] == "code"


class TestShouldCompressContentSniffing:
    @pytest.fixture
    def mock_context(self):
        ctx = {
            "path_validator": MagicMock(),
        }
        ctx["path_validator"].validate.side_effect = lambda p: os.path.abspath(p)
        return ctx

    @pytest.mark.asyncio
    async def test_binary_content_sniffing(self, mock_context, tmp_path):
        """Null bytes above 1 % mark a file with an unknown extension as binary."""
        from src.handlers.resource_handlers import handle_should_compress

        # The extension .data is not in the lists of known extensions.
        binary_file = tmp_path / "unknown.data"
        content = b"text" + (b"\x00" * 100) + b"more text"  # 100 of 113 bytes are null bytes.
        binary_file.write_bytes(content)

        result_str = await handle_should_compress(mock_context, {"file_path": str(binary_file)})
        result = json.loads(result_str)

        assert result["recommendation"] == "CONVERT_THEN_COMPRESS"
        assert result["needs_conversion"] is True

    @pytest.mark.asyncio
    async def test_text_content_sniffing(self, mock_context, tmp_path):
        from src.handlers.resource_handlers import handle_should_compress

        text_file = tmp_path / "readme.unknown"
        text_file.write_text("This is plain text content.\n" * 100)

        result_str = await handle_should_compress(mock_context, {"file_path": str(text_file)})
        result = json.loads(result_str)

        assert result["recommendation"] in ("DIRECT_READ", "COMPRESS")
        assert result["needs_conversion"] is False
        assert result["is_text_readable"] is True


class TestShouldCompressTokenEstimation:
    @pytest.fixture
    def mock_context(self):
        ctx = {
            "path_validator": MagicMock(),
        }
        ctx["path_validator"].validate.side_effect = lambda p: os.path.abspath(p)
        return ctx

    @pytest.mark.asyncio
    async def test_skip_threshold(self, mock_context, tmp_path):
        """A file with fewer than 100 tokens is not worth compressing."""
        from src.handlers.resource_handlers import handle_should_compress

        tiny_file = tmp_path / "tiny.txt"
        tiny_file.write_text("x" * 200)  # 200 characters / 4 characters per token = 50 tokens

        result_str = await handle_should_compress(mock_context, {"file_path": str(tiny_file)})
        result = json.loads(result_str)

        assert result["recommendation"] == "SKIP"
        assert result["estimated_tokens"] < 100

    @pytest.mark.asyncio
    async def test_direct_read_threshold(self, mock_context, tmp_path):
        """A file with 100 to 499 tokens is read directly."""
        from src.handlers.resource_handlers import handle_should_compress

        small_file = tmp_path / "small.txt"
        small_file.write_text("word " * 300)  # 1,500 characters / 4 = 375 tokens

        result_str = await handle_should_compress(mock_context, {"file_path": str(small_file)})
        result = json.loads(result_str)

        assert result["recommendation"] == "DIRECT_READ"
        assert 100 <= result["estimated_tokens"] < 500

    @pytest.mark.asyncio
    async def test_compress_threshold(self, mock_context, tmp_path):
        """A file with 500 tokens or more is compressed."""
        from src.handlers.resource_handlers import handle_should_compress

        medium_file = tmp_path / "medium.txt"
        medium_file.write_text(
            "longer sentence with more words " * 200
        )  # 6,400 characters, about 1,600 tokens

        result_str = await handle_should_compress(mock_context, {"file_path": str(medium_file)})
        result = json.loads(result_str)

        assert result["recommendation"] == "COMPRESS"
        assert result["estimated_tokens"] >= 500
        assert result["potential_token_savings"] > 0


class TestShouldCompressPathSecurity:
    @pytest.fixture
    def mock_context_with_validator(self):
        ctx = {
            "path_validator": MagicMock(),
        }
        return ctx

    @pytest.mark.asyncio
    async def test_path_traversal_blocked(self, mock_context_with_validator):
        from src.handlers.resource_handlers import handle_should_compress

        mock_context_with_validator["path_validator"].validate.side_effect = ValueError(
            "Path traversal detected"
        )

        result_str = await handle_should_compress(
            mock_context_with_validator, {"file_path": "../../etc/passwd"}
        )
        result = json.loads(result_str)

        assert result["recommendation"] == "UNKNOWN"
        assert "error" in result
        assert "Path validation failed" in result["error"]

    @pytest.mark.asyncio
    async def test_missing_path_validator(self):
        from src.handlers.resource_handlers import handle_should_compress

        ctx = {}

        result_str = await handle_should_compress(ctx, {"file_path": "/some/file.txt"})
        result = json.loads(result_str)

        assert result["recommendation"] == "UNKNOWN"
        assert "error" in result
        assert "Path validation unavailable" in result["error"]

    @pytest.mark.asyncio
    async def test_missing_file_path_argument(self, mock_context_with_validator):
        from src.handlers.resource_handlers import handle_should_compress

        result_str = await handle_should_compress(mock_context_with_validator, {})
        result = json.loads(result_str)

        assert result["recommendation"] == "UNKNOWN"
        assert "error" in result
        assert "file_path is required" in result["error"]


class TestShouldCompressEdgeCases:
    @pytest.fixture
    def mock_context(self):
        ctx = {
            "path_validator": MagicMock(),
        }
        ctx["path_validator"].validate.side_effect = lambda p: os.path.abspath(p)
        return ctx

    @pytest.mark.asyncio
    async def test_empty_file(self, mock_context, tmp_path):
        from src.handlers.resource_handlers import handle_should_compress

        empty_file = tmp_path / "empty.txt"
        empty_file.write_text("")

        result_str = await handle_should_compress(mock_context, {"file_path": str(empty_file)})
        result = json.loads(result_str)

        assert result["recommendation"] == "SKIP"
        assert result["estimated_tokens"] == 0

    @pytest.mark.asyncio
    async def test_file_not_found(self, mock_context, tmp_path):
        from src.handlers.resource_handlers import handle_should_compress

        result_str = await handle_should_compress(
            mock_context, {"file_path": str(tmp_path / "nonexistent.txt")}
        )
        result = json.loads(result_str)

        assert result["recommendation"] == "UNKNOWN"
        assert "error" in result
        assert "File not found" in result["error"]

    @pytest.mark.asyncio
    async def test_code_content_type_override(self, mock_context, tmp_path):
        """The argument ``content_type`` takes precedence over the extension."""
        from src.handlers.resource_handlers import handle_should_compress

        code_file = tmp_path / "script.txt"
        code_file.write_text("def foo():\n    pass\n" * 100)

        result_str = await handle_should_compress(
            mock_context, {"file_path": str(code_file), "content_type": "code"}
        )
        result = json.loads(result_str)

        assert result["content_type_detected"] == "code"
        # The estimate uses 3.5 characters per token for code and 4.0 for prose.
        assert result["estimated_tokens"] > 0
