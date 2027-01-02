"""Resource health, environment diagnostics, progress bars and the should_compress tool."""

import json
import os
import pytest
import tempfile
from unittest.mock import Mock, AsyncMock
from types import SimpleNamespace
from src.handlers.resource_handlers import (
    handle_check_resource_health,
    handle_check_environment,
    get_check_environment_output_fields,
    handle_should_compress,
    create_progress_bar,
    is_binary_content,
    CHARS_PER_TOKEN_PROSE,
    CHARS_PER_TOKEN_CODE,
    SKIP_THRESHOLD_TOKENS,
    DIRECT_READ_THRESHOLD_TOKENS,
    STRONG_COMPRESS_THRESHOLD,
    MUST_COMPRESS_THRESHOLD,
)
from src.path_validator import PathValidator


@pytest.fixture
def mock_context():
    """A context whose resource manager reports a healthy state."""
    context = {}

    mock_resource_manager = Mock()
    mock_resource_manager.check_health_async = AsyncMock(
        return_value={
            "healthy": True,
            "metrics": {
                "storage_mb": 45.2,
                "storage_limit_mb": 500.0,
                "storage_usage_pct": 9.04,
                "document_count": 5,
                "document_limit": 1000,
                "document_usage_pct": 0.5,
                "memory_mb": None,
                "memory_limit_mb": None,
            },
            "warnings": [],
            "recommendations": [],
        }
    )

    context["resource_manager"] = mock_resource_manager
    return context


@pytest.fixture
def mock_context_with_validator(tmp_path):
    """A HandlerContext whose PathValidator allows tmp_path."""
    context = {}
    context["path_validator"] = PathValidator(allowed_base_dirs=[str(tmp_path)])
    return context, tmp_path


def get_context_for_tempfile():
    """A context whose PathValidator allows the temporary directory of the system."""
    import tempfile as tf

    temp_dir = tf.gettempdir()
    return {"path_validator": PathValidator(allowed_base_dirs=[temp_dir])}


class TestCreateProgressBar:
    def test_progress_bar_healthy_low(self):
        result = create_progress_bar(25.0, width=40)

        assert "[" in result
        assert "]" in result
        assert "[OK]" in result
        assert "25%" in result
        assert "#" in result
        assert "-" in result

    def test_progress_bar_healthy_medium(self):
        result = create_progress_bar(50.0, width=40)

        assert "[OK]" in result
        assert "50%" in result
        filled_count = result.count("#")
        assert filled_count == 20  # half of 40

    def test_progress_bar_healthy_high(self):
        """Warnings start at 80%."""
        result = create_progress_bar(79.0, width=40)

        assert "[OK]" in result
        assert "79%" in result

    def test_progress_bar_warning_threshold(self):
        result = create_progress_bar(80.0, width=40)

        assert "[WARN]" in result
        assert "80%" in result
        assert "#" in result
        assert "-" in result

    def test_progress_bar_warning_high(self):
        result = create_progress_bar(95.0, width=40)

        assert "[WARN]" in result
        assert "95%" in result

    def test_progress_bar_full(self):
        result = create_progress_bar(100.0, width=40)

        assert "[CRIT]" in result
        assert "FULL" in result
        filled_count = result.count("#")
        assert filled_count == 40

    def test_progress_bar_over_100(self):
        result = create_progress_bar(150.0, width=40)

        assert "[CRIT]" in result
        assert "FULL" in result

    def test_progress_bar_zero(self):
        result = create_progress_bar(0.0, width=40)

        assert "[OK]" in result
        assert "0%" in result
        empty_count = result.count("-")
        assert empty_count == 40

    def test_progress_bar_custom_width_small(self):
        result = create_progress_bar(50.0, width=10)

        assert "[OK]" in result
        assert "50%" in result
        filled = result.count("#")
        empty = result.count("-")
        assert filled + empty == 10

    def test_progress_bar_custom_width_large(self):
        result = create_progress_bar(75.0, width=60)

        assert "[OK]" in result
        assert "75%" in result
        filled = result.count("#")
        empty = result.count("-")
        assert filled + empty == 60
        # 75% of 60
        assert filled == 45


@pytest.mark.asyncio
class TestHandleCheckResourceHealth:
    async def test_check_health_healthy_state(self, mock_context):
        result = await handle_check_resource_health(mock_context, {})
        assert "Resource Health" in result
        assert "Storage" in result
        assert "45.2 MB" in result
        assert "500.0 MB" in result
        assert "9.0%" in result or "9%" in result
        assert "Document" in result
        assert "5 /" in result
        assert "1000" in result
        assert "0.5%" in result or "0%" in result
        assert "[OK]" in result
        assert "Healthy" in result

    async def test_check_health_with_warnings(self, mock_context):
        mock_context["resource_manager"].check_health_async.return_value = {
            "healthy": True,
            "metrics": {
                "storage_mb": 420.0,
                "storage_limit_mb": 500.0,
                "storage_usage_pct": 84.0,
                "document_count": 850,
                "document_limit": 1000,
                "document_usage_pct": 85.0,
                "memory_mb": None,
                "memory_limit_mb": None,
            },
            "warnings": [
                "Storage usage at 84% - consider cleanup",
                "Document count at 85% - approaching limit",
            ],
            "recommendations": [
                "Delete old or unused documents",
                "Increase storage limit if needed",
            ],
        }
        result = await handle_check_resource_health(mock_context, {})
        assert "Resource Health" in result
        assert "[WARN]" in result
        assert "84" in result
        assert "85" in result
        assert "Warnings:" in result
        assert "Storage usage at 84%" in result
        assert "Document count at 85%" in result
        assert "Recommendations:" in result
        assert "Delete old or unused documents" in result

    async def test_check_health_critical_state(self, mock_context):
        mock_context["resource_manager"].check_health_async.return_value = {
            "healthy": False,
            "metrics": {
                "storage_mb": 500.0,
                "storage_limit_mb": 500.0,
                "storage_usage_pct": 100.0,
                "document_count": 1000,
                "document_limit": 1000,
                "document_usage_pct": 100.0,
                "memory_mb": None,
                "memory_limit_mb": None,
            },
            "warnings": [
                "Storage at 100% - CRITICAL",
                "Document limit reached - cannot ingest more",
            ],
            "recommendations": [
                "Immediate cleanup required",
                "Delete documents or increase limits",
            ],
        }
        result = await handle_check_resource_health(mock_context, {})
        assert "Resource Health" in result
        assert "[CRIT]" in result
        assert "100" in result
        assert "FULL" in result or "100%" in result
        assert "Warnings Detected" in result
        assert "CRITICAL" in result
        assert "cannot ingest more" in result
        assert "Immediate cleanup required" in result

    async def test_check_health_with_memory_metrics(self, mock_context):
        mock_context["resource_manager"].check_health_async.return_value = {
            "healthy": True,
            "metrics": {
                "storage_mb": 45.2,
                "storage_limit_mb": 500.0,
                "storage_usage_pct": 9.04,
                "document_count": 5,
                "document_limit": 1000,
                "document_usage_pct": 0.5,
                "memory_mb": 128.5,
                "memory_limit_mb": 512.0,
            },
            "warnings": [],
            "recommendations": [],
        }
        result = await handle_check_resource_health(mock_context, {})
        assert "Resource Health" in result
        assert "Memory" in result
        assert "128.5 MB" in result
        assert "512.0 MB" in result
        assert "25" in result  # 25% of the memory limit

    async def test_check_health_without_memory_metrics(self, mock_context):
        result = await handle_check_resource_health(mock_context, {})
        assert "Resource Health" in result
        assert "Memory" not in result

    async def test_check_health_no_warnings_or_recommendations(self, mock_context):
        result = await handle_check_resource_health(mock_context, {})
        assert "Resource Health" in result
        assert "Healthy" in result
        assert "Warnings:" not in result
        assert "Recommendations:" not in result

    async def test_check_health_only_warnings_no_recommendations(self, mock_context):
        mock_context["resource_manager"].check_health_async.return_value = {
            "healthy": True,
            "metrics": {
                "storage_mb": 400.0,
                "storage_limit_mb": 500.0,
                "storage_usage_pct": 80.0,
                "document_count": 100,
                "document_limit": 1000,
                "document_usage_pct": 10.0,
                "memory_mb": None,
                "memory_limit_mb": None,
            },
            "warnings": ["Storage at 80% threshold"],
            "recommendations": [],
        }
        result = await handle_check_resource_health(mock_context, {})
        assert "Warnings:" in result
        assert "Storage at 80% threshold" in result
        assert "Recommendations:" not in result

    async def test_check_health_formatting_consistency(self, mock_context):
        result = await handle_check_resource_health(mock_context, {})

        assert result.startswith("[STORAGE] Resource Health Check")
        assert "Resource Health" in result
        assert "=" * 70 in result
        assert "Status:" in result

        # Lines with a progress bar contain brackets.
        lines = result.split("\n")
        progress_lines = [line for line in lines if "[" in line and "]" in line]
        assert len(progress_lines) >= 2  # storage and documents

    async def test_check_health_resource_manager_called(self, mock_context):
        await handle_check_resource_health(mock_context, {})

        mock_context["resource_manager"].check_health_async.assert_called_once()

    async def test_check_health_handles_missing_optional_fields(self, mock_context):
        """The memory metrics can be None."""
        mock_context["resource_manager"].check_health_async.return_value = {
            "healthy": True,
            "metrics": {
                "storage_mb": 45.2,
                "storage_limit_mb": 500.0,
                "storage_usage_pct": 9.04,
                "document_count": 5,
                "document_limit": 1000,
                "document_usage_pct": 0.5,
                "memory_mb": None,
                "memory_limit_mb": None,
            },
            "warnings": [],
            "recommendations": [],
        }
        result = await handle_check_resource_health(mock_context, {})
        assert "Resource Health" in result
        assert "Healthy" in result


@pytest.mark.asyncio
class TestHandleCheckEnvironment:
    async def test_check_environment_includes_tool_profile_metadata(self):
        compressor = SimpleNamespace(graphs={}, chunks={})
        sync_manager = Mock()
        sync_manager.export_metadata.return_value = {}

        context = {
            "compressor": compressor,
            "sync_manager": sync_manager,
            "tool_profile": "core_stable",
            "enabled_tool_names": [
                "ingest_context",
                "read_skeleton",
                "search_semantic",
                "modulate_region",
                "get_stats",
                "list_documents",
                "delete_document",
            ],
        }

        result = await handle_check_environment(context, {})
        payload = json.loads(result)

        assert "tool_profile" in payload
        assert payload["tool_profile"]["profile"] == "core_stable"
        assert payload["tool_profile"]["enabled_tool_count"] == 7
        assert payload["tool_profile"]["enabled_tools"] == context["enabled_tool_names"]

    async def test_check_environment_defaults_tool_profile_metadata(self):
        compressor = SimpleNamespace(graphs={}, chunks={})
        sync_manager = Mock()
        sync_manager.export_metadata.return_value = {}

        context = {
            "compressor": compressor,
            "sync_manager": sync_manager,
        }

        result = await handle_check_environment(context, {})
        payload = json.loads(result)

        assert payload["tool_profile"]["profile"] == "full"
        assert payload["tool_profile"]["enabled_tool_count"] == 0
        assert payload["tool_profile"]["enabled_tools"] == []

    async def test_check_environment_output_fields_contains_profile_keys(self):
        output_fields = get_check_environment_output_fields()
        assert "tool_profile.profile" in output_fields
        assert "tool_profile.enabled_tool_count" in output_fields
        assert "tool_profile.enabled_tools" in output_fields


@pytest.mark.asyncio
class TestHandleShouldCompress:
    async def test_should_compress_no_path_validator_returns_error(self):
        result = await handle_should_compress({}, {"file_path": "/some/file.txt"})
        data = json.loads(result)

        assert "error" in data
        assert "Path validation unavailable" in data["error"]
        assert data["recommendation"] == "UNKNOWN"
        assert "suggestion" in data

    async def test_should_compress_missing_file_path(self):
        result = await handle_should_compress(get_context_for_tempfile(), {})
        data = json.loads(result)

        assert data["error"] == "file_path is required"
        assert data["recommendation"] == "UNKNOWN"

    async def test_should_compress_file_not_found(self):
        result = await handle_should_compress(
            get_context_for_tempfile(), {"file_path": "/nonexistent/file.txt"}
        )
        data = json.loads(result)

        assert "error" in data
        # The path is outside the allowed directories, so it is rejected before the file is opened.
        assert data["recommendation"] == "UNKNOWN"

    async def test_should_compress_small_file_direct_read(self):
        # 500 characters are about 131 tokens, between the limits of 100 and 500.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 500)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "DIRECT_READ"
            assert data["estimated_tokens"] < DIRECT_READ_THRESHOLD_TOKENS
            assert "small" in data["reason"].lower()
            assert data["file_size_bytes"] == 500
            assert data["needs_conversion"] is False
            assert data["is_text_readable"] is True
        finally:
            os.unlink(temp_path)

    async def test_should_compress_medium_file_compress(self):
        # 3,000 characters are about 789 tokens.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 3000)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "COMPRESS"
            assert (
                DIRECT_READ_THRESHOLD_TOKENS <= data["estimated_tokens"] < STRONG_COMPRESS_THRESHOLD
            )
            assert "medium" in data["reason"].lower()
            assert data["needs_conversion"] is False
            assert data["is_text_readable"] is True
        finally:
            os.unlink(temp_path)

    async def test_should_compress_large_file_compress(self):
        # 10,000 characters are about 2,631 tokens.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 10000)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "COMPRESS"
            assert STRONG_COMPRESS_THRESHOLD <= data["estimated_tokens"] < MUST_COMPRESS_THRESHOLD
            assert "large" in data["reason"].lower()
            assert data["needs_conversion"] is False
            assert data["is_text_readable"] is True
        finally:
            os.unlink(temp_path)

    async def test_should_compress_huge_file_compress(self):
        # 50,000 characters are about 13,157 tokens.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 50000)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "COMPRESS"
            assert data["estimated_tokens"] >= MUST_COMPRESS_THRESHOLD
            assert "very large" in data["reason"].lower()
            assert data["needs_conversion"] is False
            assert data["is_text_readable"] is True
        finally:
            os.unlink(temp_path)

    async def test_should_compress_code_file_auto_detect(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write("x" * 1000)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["content_type_detected"] == "code"
            expected_tokens = int(1000 / CHARS_PER_TOKEN_CODE)
            assert abs(data["estimated_tokens"] - expected_tokens) < 5
        finally:
            os.unlink(temp_path)

    async def test_should_compress_prose_file_auto_detect(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write("x" * 1000)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["content_type_detected"] == "prose/mixed"
        finally:
            os.unlink(temp_path)

    async def test_should_compress_explicit_code_type(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 1000)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path, "content_type": "code"}
            )
            data = json.loads(result)

            # The argument has priority over the file extension.
            expected_tokens = int(1000 / CHARS_PER_TOKEN_CODE)
            assert abs(data["estimated_tokens"] - expected_tokens) < 5
        finally:
            os.unlink(temp_path)

    async def test_should_compress_explicit_prose_type(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write("x" * 1000)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path, "content_type": "prose"}
            )
            data = json.loads(result)

            # The argument has priority over the file extension.
            expected_tokens = int(1000 / CHARS_PER_TOKEN_PROSE)
            assert abs(data["estimated_tokens"] - expected_tokens) < 5
        finally:
            os.unlink(temp_path)

    async def test_should_compress_potential_savings(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 20000)  # about 5,263 tokens
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert "potential_token_savings" in data
            assert data["potential_token_savings"] > 0
            ratio = float(data["estimated_compression_ratio"].removesuffix("x"))
            assert 2.0 <= ratio <= 6.0
            saved = data["estimated_tokens"] * (1 - 1 / ratio)
            assert data["potential_token_savings"] == pytest.approx(saved, abs=2)
        finally:
            os.unlink(temp_path)

    async def test_should_compress_json_format(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 5000)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert "file_path" in data
            assert "file_size_bytes" in data
            assert "estimated_tokens" in data
            assert "content_type_detected" in data
            assert "recommendation" in data
            assert "reason" in data
            assert "potential_token_savings" in data
            assert "estimated_compression_ratio" in data
        finally:
            os.unlink(temp_path)

    async def test_should_compress_various_code_extensions(self):
        code_extensions = [".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".go", ".rs"]

        for ext in code_extensions:
            with tempfile.NamedTemporaryFile(mode="w", suffix=ext, delete=False) as f:
                f.write("x" * 1000)
                temp_path = f.name

            try:
                result = await handle_should_compress(
                    get_context_for_tempfile(), {"file_path": temp_path}
                )
                data = json.loads(result)
                assert data["content_type_detected"] == "code", f"Failed for extension {ext}"
            finally:
                os.unlink(temp_path)


class TestIsBinaryContent:
    """The function returns a flag and an error message."""

    def test_binary_content_with_null_bytes(self):
        # 5% of the bytes are null bytes. The limit is 1%.
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".dat", delete=False) as f:
            f.write(b"\x00" * 5 + b"x" * 95)
            temp_path = f.name

        try:
            is_binary, error = is_binary_content(temp_path)
            assert is_binary is True
            assert error is None
        finally:
            os.unlink(temp_path)

    def test_text_content_no_null_bytes(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("This is plain text content with no null bytes.")
            temp_path = f.name

        try:
            is_binary, error = is_binary_content(temp_path)
            assert is_binary is False
            assert error is None
        finally:
            os.unlink(temp_path)

    def test_empty_file_not_binary(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            temp_path = f.name

        try:
            is_binary, error = is_binary_content(temp_path)
            assert is_binary is False
            assert error is None
        finally:
            os.unlink(temp_path)

    def test_nonexistent_file_returns_error(self):
        is_binary, error = is_binary_content("/nonexistent/path/file.xyz")
        assert is_binary is False
        assert error is not None
        assert "Cannot read file" in error


@pytest.mark.asyncio
class TestBinaryFileDetection:
    async def test_binary_pdf_extension(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".pdf", delete=False) as f:
            f.write(b"%PDF-1.4\x00" + b"binary content")
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "CONVERT_THEN_COMPRESS"
            assert data["needs_conversion"] is True
            assert data["is_text_readable"] is False
            assert data["conversion_tool"] == "MarkItDown"
            assert data["content_type_detected"] == "document"
            assert "detected_by" in data
        finally:
            os.unlink(temp_path)

    async def test_binary_docx_extension(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".docx", delete=False) as f:
            f.write(b"PK\x03\x04" + b"\x00" * 50)  # signature of a ZIP file, the container of DOCX
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "CONVERT_THEN_COMPRESS"
            assert data["needs_conversion"] is True
            assert data["is_text_readable"] is False
            assert data["content_type_detected"] == "document"
        finally:
            os.unlink(temp_path)

    async def test_binary_image_extension(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".png", delete=False) as f:
            # PNG signature
            f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "CONVERT_THEN_COMPRESS"
            assert data["needs_conversion"] is True
            assert data["content_type_detected"] == "image"
        finally:
            os.unlink(temp_path)

    async def test_unknown_extension_binary_content(self):
        # The extension is unknown, so the content is examined.
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".xyz", delete=False) as f:
            # 10% of the bytes are null bytes. The limit is 1%.
            f.write(b"\x00" * 100 + b"some data" * 100)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "CONVERT_THEN_COMPRESS"
            assert data["needs_conversion"] is True
            assert data["is_text_readable"] is False
            assert data["detected_by"] == "content"
        finally:
            os.unlink(temp_path)

    async def test_unknown_extension_text_content(self):
        # The extension is unknown, and the content has no null bytes.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            f.write("This is plain text in an unknown extension file.\n" * 50)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] != "CONVERT_THEN_COMPRESS"
            assert data["needs_conversion"] is False
            assert data["is_text_readable"] is True
        finally:
            os.unlink(temp_path)

    async def test_text_extension_skips_content_sniff(self):
        """A file with a known text extension is accepted without an examination of its content."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Normal text content")
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["needs_conversion"] is False
            assert data["is_text_readable"] is True
        finally:
            os.unlink(temp_path)

    async def test_threshold_boundary_skip(self):
        # 376 characters are about 98 tokens, below the limit of 100.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 376)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "SKIP"
            assert data["estimated_tokens"] < SKIP_THRESHOLD_TOKENS
        finally:
            os.unlink(temp_path)

    async def test_threshold_boundary_direct_read(self):
        # 400 characters are about 105 tokens, above the limit of 100.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 400)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "DIRECT_READ"
            assert SKIP_THRESHOLD_TOKENS <= data["estimated_tokens"] < DIRECT_READ_THRESHOLD_TOKENS
        finally:
            os.unlink(temp_path)

    async def test_threshold_boundary_compress(self):
        # 1,910 characters are about 502 tokens, above the limit of 500.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 1910)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "COMPRESS"
            assert data["estimated_tokens"] >= DIRECT_READ_THRESHOLD_TOKENS
        finally:
            os.unlink(temp_path)

    async def test_empty_file_skip(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "SKIP"
            assert data["file_size_bytes"] == 0
            assert "empty" in data["reason"].lower()
        finally:
            os.unlink(temp_path)

    async def test_existing_fields_unchanged(self):
        """The response contains the basic fields."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 1000)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert "file_path" in data
            assert "file_size_bytes" in data
            assert "estimated_tokens" in data
            assert "content_type_detected" in data
            assert "recommendation" in data
            assert "reason" in data
            assert "potential_token_savings" in data
            assert "estimated_compression_ratio" in data
        finally:
            os.unlink(temp_path)

    async def test_new_fields_added(self):
        """The response contains the fields that describe the content."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("x" * 1000)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert "needs_conversion" in data
            assert "is_text_readable" in data
            assert "conversion_tool" in data

            assert data["needs_conversion"] is False
            assert data["is_text_readable"] is True
            assert data["conversion_tool"] is None
        finally:
            os.unlink(temp_path)

    async def test_binary_new_fields(self):
        """The response for a binary file contains the fields that describe the content."""
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".pdf", delete=False) as f:
            f.write(b"%PDF-1.4\x00binary")
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["needs_conversion"] is True
            assert data["is_text_readable"] is False
            assert data["conversion_tool"] == "MarkItDown"
        finally:
            os.unlink(temp_path)

    async def test_media_file_detection(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".mp4", delete=False) as f:
            f.write(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 50)
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "CONVERT_THEN_COMPRESS"
            assert data["content_type_detected"] == "media"
        finally:
            os.unlink(temp_path)

    async def test_archive_file_detection(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".zip", delete=False) as f:
            f.write(b"PK\x03\x04" + b"\x00" * 50)  # ZIP signature
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "CONVERT_THEN_COMPRESS"
            assert data["content_type_detected"] == "archive"
        finally:
            os.unlink(temp_path)

    async def test_executable_file_detection(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".exe", delete=False) as f:
            f.write(b"MZ" + b"\x00" * 50)  # DOS header
            temp_path = f.name

        try:
            result = await handle_should_compress(
                get_context_for_tempfile(), {"file_path": temp_path}
            )
            data = json.loads(result)

            assert data["recommendation"] == "CONVERT_THEN_COMPRESS"
            assert data["content_type_detected"] == "executable"
        finally:
            os.unlink(temp_path)

    async def test_path_traversal_blocked(self):
        """A relative path cannot leave the allowed directories (CWE-22)."""
        from src.path_validator import PathValidator

        with tempfile.TemporaryDirectory() as tmpdir:
            validator = PathValidator(allowed_base_dirs=[tmpdir])
            context = {"path_validator": validator}

            result = await handle_should_compress(context, {"file_path": "../../etc/passwd"})
            data = json.loads(result)

            assert "error" in data
            assert "path" in data["error"].lower() or "validation" in data["error"].lower()
            assert data["recommendation"] == "UNKNOWN"
            assert "suggestion" in data

    async def test_path_traversal_with_absolute_path(self):
        """An absolute path outside the allowed directories is rejected."""
        from src.path_validator import PathValidator

        with tempfile.TemporaryDirectory() as tmpdir:
            validator = PathValidator(allowed_base_dirs=[tmpdir])
            context = {"path_validator": validator}

            result = await handle_should_compress(context, {"file_path": "/etc/passwd"})
            data = json.loads(result)

            assert "error" in data
            assert data["recommendation"] == "UNKNOWN"

    async def test_valid_path_with_validator(self):
        from src.path_validator import PathValidator

        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = os.path.join(tmpdir, "test.txt")
            with open(test_file, "w") as f:
                f.write("x" * 1000)

            validator = PathValidator(allowed_base_dirs=[tmpdir])
            context = {"path_validator": validator}

            result = await handle_should_compress(context, {"file_path": test_file})
            data = json.loads(result)

            assert "error" not in data
            assert data["recommendation"] in ["SKIP", "DIRECT_READ", "COMPRESS"]
            assert data["needs_conversion"] is False
