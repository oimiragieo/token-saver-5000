"""Handlers for the tools check_resource_health, check_environment and should_compress."""

from collections.abc import Mapping
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple
from ..account_registry import registry_account
from ..data_dir import data_disk_path
from ..identity_scope import display_file_id, scope_matches
from ..node_identity import extract_file_id_from_node
from ..types import HandlerContext  # TypedDict for handler context

logger = logging.getLogger("semantic-modulator")

# Average number of characters per token, used to estimate tokens from the file size.
CHARS_PER_TOKEN_PROSE = 4.0
CHARS_PER_TOKEN_CODE = 3.5
CHARS_PER_TOKEN_DEFAULT = 3.8  # For files that are neither known code nor declared prose

# Estimated token counts at which the recommendation or its reason changes.
SKIP_THRESHOLD_TOKENS = 100
DIRECT_READ_THRESHOLD_TOKENS = 500
STRONG_COMPRESS_THRESHOLD = 2000
MUST_COMPRESS_THRESHOLD = 10000

# A file counts as binary when its first bytes contain more null bytes than this ratio.
BINARY_SNIFF_SIZE = 8192
NULL_BYTE_THRESHOLD = 0.01


def _flatten_output_fields(schema: Dict[str, Any], prefix: str = "") -> List[str]:
    """Return the keys of a nested dictionary as dotted paths."""
    fields: List[str] = []
    for key, value in schema.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            fields.extend(_flatten_output_fields(value, prefix=full_key))
        else:
            fields.append(full_key)
    return fields


CHECK_ENVIRONMENT_RESPONSE_TEMPLATE: Dict[str, Any] = {
    "status": "",
    "embedding_tier": "",
    "models_loaded": [],
    "process_memory_mb": 0,
    "cache_hit_ratio": 0.0,
    "cache_stats": {},
    "total_documents": 0,
    "total_chunks": 0,
    "stale_documents": [],
    "stale_count": 0,
    "disk_space_mb": 0,
    "warnings": [],
    "recommendations": [],
    "message": "",
    "tool_profile": {
        "profile": "",
        "enabled_tool_count": 0,
        "enabled_tools": [],
    },
}


def get_check_environment_output_fields() -> List[str]:
    """Return the fields of a check_environment response for the help text."""
    return _flatten_output_fields(CHECK_ENVIRONMENT_RESPONSE_TEMPLATE)


# Files that need a conversion to text before they can be compressed.
BINARY_EXTENSIONS = {
    # Documents
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
    ".odt",
    ".ods",
    ".odp",
    ".rtf",
    # Images
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".tiff",
    ".webp",
    ".svg",
    ".ico",
    # Media
    ".mp3",
    ".mp4",
    ".wav",
    ".avi",
    ".mov",
    ".mkv",
    ".flac",
    ".ogg",
    ".webm",
    # Archives
    ".zip",
    ".tar",
    ".gz",
    ".rar",
    ".7z",
    ".bz2",
    ".xz",
    # Executables
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".bin",
    # Other binary
    ".dat",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".pickle",
    ".pkl",
}

# Files that can be read as text.
TEXT_EXTENSIONS = {
    # Prose/documentation
    ".md",
    ".txt",
    ".rst",
    ".adoc",
    ".tex",
    ".org",
    # Code
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".scala",
    ".r",
    ".m",
    ".mm",
    ".pl",
    ".pm",
    ".lua",
    ".dart",
    ".ex",
    ".exs",
    ".erl",
    ".hs",
    ".clj",
    ".cljs",
    ".jl",
    ".nim",
    ".v",
    ".zig",
    # Shell
    ".sh",
    ".bash",
    ".zsh",
    ".ps1",
    ".bat",
    ".cmd",
    ".fish",
    # Config/Data
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".xml",
    ".html",
    ".htm",
    ".css",
    ".scss",
    ".sass",
    ".less",
    ".csv",
    ".tsv",
    ".ini",
    ".cfg",
    ".conf",
    ".env",
    # Web
    ".vue",
    ".svelte",
    ".astro",
    ".mdx",
    # SQL
    ".sql",
    ".prisma",
    # Makefiles and build
    ".mk",
    ".cmake",
    ".gradle",
    ".sbt",
}

# Text files with fewer characters per token than prose.
CODE_LIKE_EXTENSIONS = {
    # Programming languages
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".scala",
    # Shell scripts
    ".sh",
    ".bash",
    ".zsh",
    ".ps1",
    # Data and configuration
    ".sql",
    ".html",
    ".css",
    ".scss",
    ".sass",
    ".less",
    ".json",
    ".xml",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    # Web frameworks
    ".vue",
    ".svelte",
}


def is_binary_content(
    file_path: str, sniff_size: int = BINARY_SNIFF_SIZE
) -> Tuple[bool, Optional[str]]:
    """
    Return whether the start of a file looks like binary content.

    A file counts as binary when more than 1% of the sampled bytes are null bytes.

    Args:
        file_path: Path to the file to check
        sniff_size: Number of bytes to sample (default: 8192)

    Returns:
        Tuple of (is_binary, error_message). The message is None unless the file could not
        be read.
    """
    try:
        with open(file_path, "rb") as f:
            chunk = f.read(sniff_size)
        if not chunk:
            return False, None
        null_count = chunk.count(b"\x00")
        is_binary = (null_count / len(chunk)) > NULL_BYTE_THRESHOLD
        return is_binary, None
    except (IOError, OSError) as e:
        return False, f"Cannot read file for binary detection: {e}"


async def handle_check_resource_health(context: HandlerContext, args: Dict[str, Any]) -> str:
    """
    Handle check_resource_health tool call.

    Args:
        context: Server context containing resource_manager
        args: Tool arguments (unused)

    Returns:
        Report with storage, document count and memory use, and with warnings and
        recommendations when a limit is close.
    """
    resource_manager = context["resource_manager"]
    # The manager uses a thread lock, which must not block the event loop.
    health = await resource_manager.check_health_async()

    metrics = health["metrics"]
    warnings = health["warnings"]
    recommendations = health["recommendations"]
    healthy = health["healthy"]

    lines = ["[STORAGE] Resource Health Check", "=" * 70, ""]

    storage_pct = metrics["storage_usage_pct"]
    storage_bar = create_progress_bar(storage_pct)
    lines.append("Storage Usage:")
    lines.append(
        f"   {metrics['storage_mb']:.1f} MB / {metrics['storage_limit_mb']:.1f} MB ({storage_pct:.1f}%)"
    )
    lines.append(f"   {storage_bar}")
    lines.append("")

    doc_pct = metrics["document_usage_pct"]
    doc_bar = create_progress_bar(doc_pct)
    lines.append("Document Count:")
    lines.append(
        f"   {metrics['document_count']} / {metrics['document_limit']} documents ({doc_pct:.1f}%)"
    )
    lines.append(f"   {doc_bar}")
    lines.append("")

    if metrics["memory_mb"] is not None:
        memory_pct = (metrics["memory_mb"] / metrics["memory_limit_mb"]) * 100
        memory_bar = create_progress_bar(memory_pct)
        lines.append("Memory Usage:")
        lines.append(
            f"   {metrics['memory_mb']:.1f} MB / {metrics['memory_limit_mb']:.1f} MB ({memory_pct:.1f}%)"
        )
        lines.append(f"   {memory_bar}")
        lines.append("")

    lines.append("=" * 70)
    if healthy:
        lines.append("Status: Healthy")
    else:
        lines.append("Status: Warnings Detected")

    if warnings:
        lines.append("")
        lines.append("Warnings:")
        for warning in warnings:
            lines.append(f"  - {warning}")

    if recommendations:
        lines.append("")
        lines.append("Recommendations:")
        for rec in recommendations:
            lines.append(f"  - {rec}")

    return "\n".join(lines)


def create_progress_bar(percentage: float, width: int = 40) -> str:
    """
    Return a progress bar in ASCII characters with a status label.

    Args:
        percentage: Usage percentage (0-100)
        width: Character width of the bar (default: 40)

    Returns:
        Formatted progress bar string with status indicator

    Examples:
        >>> create_progress_bar(25.0)
        '[##########------------------------------] [OK] 25%'

        >>> create_progress_bar(85.0)
        '[##################################------] [WARN]  85%'

        >>> create_progress_bar(100.0)
        '[########################################] [CRIT] FULL'
    """
    filled = int((percentage / 100) * width)
    empty = width - filled

    if percentage >= 100:
        bar = "#" * width
        return f"[{bar}] [CRIT] FULL"
    elif percentage >= 80:
        bar = "#" * filled + "-" * empty
        return f"[{bar}] [WARN]  {percentage:.0f}%"
    else:
        bar = "#" * filled + "-" * empty
        return f"[{bar}] [OK] {percentage:.0f}%"


async def handle_check_environment(context: HandlerContext, args: Dict[str, Any]) -> str:
    """
    Handle the check_environment tool.

    Args:
        context: Server context with the compressor, the sync manager and the tool profile
        args: Optional scope (workspace_id, user_id, agent_id, session_id)

    Returns:
        JSON with the loaded models, memory, disk space, document counts, changed source
        files, warnings and recommendations. Calls with a scope get no cache statistics.
    """
    import psutil

    compressor = context["compressor"]
    sync_manager = context["sync_manager"]

    status = "healthy"
    warnings = []
    recommendations = []

    # The code model is loaded on first use.
    text_compressor = getattr(compressor, "_text_compressor", compressor)
    models_loaded = []
    if getattr(text_compressor, "model", None) is not None:
        name = str(getattr(text_compressor, "model_name", "unknown"))
        models_loaded.append({"name": name, "type": "text", "status": "loaded"})
    if text_compressor is not compressor:
        loaded = getattr(compressor, "_code_compressor", None) is not None
        models_loaded.append(
            {
                "name": str(getattr(compressor, "_code_model_name", "unknown")),
                "type": "code",
                "status": "loaded" if loaded else "not_loaded",
            }
        )

    embedding_tier = "standard"
    if hasattr(compressor, "_text_compressor"):
        tc = compressor._text_compressor
        if hasattr(tc, "_current_tier"):
            embedding_tier = (
                tc._current_tier.value
                if hasattr(tc._current_tier, "value")
                else str(tc._current_tier)
            )

    scope_kw = {
        "workspace_id": args.get("workspace_id"),
        "user_id": args.get("user_id"),
        "agent_id": args.get("agent_id"),
        "session_id": args.get("session_id"),
    }
    active_account = (
        context.get("_registry_account")
        if "_registry_account" in context
        else registry_account.get()
    )
    is_scoped = bool(any(scope_kw.values()) or active_account is not None)

    # All callers share the cache, so its statistics would reveal the activity of other tenants
    # to a caller with a scope.
    cache_stats: Dict[str, Any] = {}
    cache_hit_ratio = 0.0
    if not is_scoped and hasattr(compressor, "_text_compressor"):
        tc = compressor._text_compressor
        if hasattr(tc, "embedding_cache") and tc.embedding_cache:
            cache = tc.embedding_cache
            if hasattr(cache, "get_stats"):
                cache_stats = cache.get_stats()
                hits = cache_stats.get("hits", 0)
                misses = cache_stats.get("misses", 0)
                if hits + misses > 0:
                    cache_hit_ratio = hits / (hits + misses)

    # A document is stale when its source file changed after the ingestion.
    stale_documents = []
    file_metadata = sync_manager.export_metadata()
    for doc_id, metadata in file_metadata.items():
        if not scope_matches(doc_id, **scope_kw):
            continue
        if metadata.get("file_path"):
            try:
                file_path = metadata["file_path"]
                if os.path.exists(file_path):
                    current_mtime = os.path.getmtime(file_path)
                    cached_mtime = metadata.get("mtime", 0)
                    if current_mtime > cached_mtime:
                        stale_documents.append(display_file_id(doc_id))
            except Exception:
                pass  # An unreadable file must not prevent the report.

    if stale_documents:
        status = "degraded"
        warnings.append(f"{len(stale_documents)} documents are stale and need refresh")

    disk_space_mb = None
    try:
        import shutil

        total, used, free = shutil.disk_usage(data_disk_path())
        disk_space_mb = free // (1024 * 1024)
        if disk_space_mb < 100:
            status = "degraded"
            warnings.append(f"Low disk space: {disk_space_mb}MB free")
            recommendations.append("Free up disk space or delete unused documents")
    except Exception:
        pass

    # Count only the documents that the caller may see.
    if hasattr(compressor, "graphs") and isinstance(compressor.graphs, Mapping):
        total_documents = sum(
            1 for doc_id in compressor.graphs if scope_matches(doc_id, **scope_kw)
        )
    elif hasattr(compressor, "graphs"):
        total_documents = len(compressor.graphs)
    else:
        total_documents = 0

    if hasattr(compressor, "chunks") and isinstance(compressor.chunks, Mapping):
        total_chunks = sum(
            1
            for node_id in compressor.chunks
            if scope_matches(extract_file_id_from_node(node_id), **scope_kw)
        )
    elif hasattr(compressor, "chunks"):
        total_chunks = len(compressor.chunks)
    else:
        total_chunks = 0

    if not is_scoped and cache_hit_ratio < 0.5 and total_chunks > 100:
        recommendations.append("Consider increasing cache size for better performance")

    if not any(model["type"] == "text" for model in models_loaded):
        status = "unhealthy"
        warnings.append("No embedding models loaded")

    response = {
        "status": status,
        "embedding_tier": embedding_tier,
        "models_loaded": models_loaded,
        "process_memory_mb": psutil.Process().memory_info().rss // (1024 * 1024),
        "total_documents": total_documents,
        "total_chunks": total_chunks,
        "stale_documents": stale_documents[:10],
        "stale_count": len(stale_documents),
    }
    if not is_scoped:
        response["cache_hit_ratio"] = round(cache_hit_ratio, 3)
        response["cache_stats"] = cache_stats

    if disk_space_mb is not None:
        response["disk_space_mb"] = disk_space_mb

    enabled_tool_names = list(context.get("enabled_tool_names", []))
    response["tool_profile"] = {
        "profile": str(context.get("tool_profile", "full")),
        "enabled_tool_count": len(enabled_tool_names),
        "enabled_tools": enabled_tool_names,
    }

    if warnings:
        response["warnings"] = warnings

    if recommendations:
        response["recommendations"] = recommendations

    if not warnings and not recommendations:
        response["message"] = "No problems found"

    return json.dumps(response, indent=2)


async def handle_should_compress(context: HandlerContext, args: Dict[str, Any]) -> str:
    """
    Handle the should_compress tool.

    The estimate uses the file size. Only the start of a file with an unknown extension is read,
    to detect binary content.

    Args:
        context: Server context containing path_validator
        args: Tool arguments:
            - file_path (str): Path of the file
            - content_type (str, optional): "prose", "code", or "auto" (default)

    Returns:
        JSON with the token estimate, the detected content type and a recommendation:
        - SKIP: empty file or fewer than 100 tokens
        - DIRECT_READ: 100 to 499 tokens, read the file directly
        - COMPRESS: 500 tokens or more, use ingest_context
        - CONVERT_THEN_COMPRESS: binary file, convert it to text first
    """
    file_path = args.get("file_path")
    content_type = args.get("content_type", "auto")

    if not file_path:
        return json.dumps(
            {
                "error": "file_path is required",
                "suggestion": "Provide a valid file path to assess",
                "recommendation": "UNKNOWN",
            }
        )

    # Validate the path before any file access, to prevent path traversal (CWE-22).
    path_validator = context.get("path_validator")
    if not path_validator:
        return json.dumps(
            {
                "error": "Path validation unavailable",
                "suggestion": "Configure PathValidator in server context",
                "recommendation": "UNKNOWN",
            }
        )

    try:
        file_path = path_validator.validate(file_path)
    except ValueError as e:
        return json.dumps(
            {
                "error": f"Path validation failed: {args.get('file_path')}",
                "suggestion": "File path must be within allowed directories",
                "details": str(e),
                "recommendation": "UNKNOWN",
            }
        )

    if not os.path.exists(file_path):
        return json.dumps(
            {
                "error": f"File not found: {file_path}",
                "suggestion": "Verify the file path exists and is accessible",
                "recommendation": "UNKNOWN",
            }
        )

    try:
        file_size_bytes = os.path.getsize(file_path)
    except OSError as e:
        return json.dumps(
            {
                "error": f"Cannot read file size: {e}",
                "suggestion": "Check file permissions and accessibility",
                "recommendation": "UNKNOWN",
            }
        )

    ext = os.path.splitext(file_path)[1].lower()

    # Read the content only when the extension is unknown.
    is_binary = False
    detected_by = None

    if ext in BINARY_EXTENSIONS:
        is_binary = True
        detected_by = "extension"
    elif ext in TEXT_EXTENSIONS:
        is_binary = False
        detected_by = "extension"
    elif file_size_bytes > 0:
        is_binary, read_error = is_binary_content(file_path)
        if read_error:
            return json.dumps(
                {
                    "error": read_error,
                    "suggestion": "Check file permissions and accessibility",
                    "recommendation": "UNKNOWN",
                }
            )
        detected_by = "content"
    else:
        is_binary = False
        detected_by = "empty_file"

    if is_binary:
        if ext in {
            ".pdf",
            ".doc",
            ".docx",
            ".xls",
            ".xlsx",
            ".ppt",
            ".pptx",
            ".odt",
            ".ods",
            ".odp",
            ".rtf",
        }:
            file_type = "document"
        elif ext in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp", ".svg", ".ico"}:
            file_type = "image"
        elif ext in {".mp3", ".mp4", ".wav", ".avi", ".mov", ".mkv", ".flac", ".ogg", ".webm"}:
            file_type = "media"
        elif ext in {".zip", ".tar", ".gz", ".rar", ".7z", ".bz2", ".xz"}:
            file_type = "archive"
        elif ext in {".exe", ".dll", ".so", ".dylib", ".bin"}:
            file_type = "executable"
        else:
            file_type = "binary"

        reason = (
            f"Binary file ({file_type}) detected. "
            "Use MarkItDown (or pandoc, pdftotext) to convert to text, "
            "then call ingest_context with the converted output."
        )

        return json.dumps(
            {
                "file_path": file_path,
                "file_size_bytes": file_size_bytes,
                "estimated_tokens": 0,  # The size of a binary file says nothing about its text.
                "content_type_detected": file_type,
                "recommendation": "CONVERT_THEN_COMPRESS",
                "reason": reason,
                "potential_token_savings": 0,
                "estimated_compression_ratio": "N/A",
                "needs_conversion": True,
                "is_text_readable": False,
                "conversion_tool": "MarkItDown",
                "detected_by": detected_by,
            },
            indent=2,
        )

    # One byte per character, which overestimates text with multi-byte characters.
    estimated_chars = file_size_bytes

    if content_type == "code":
        chars_per_token = CHARS_PER_TOKEN_CODE
        detected_type = "code"
    elif content_type == "prose":
        chars_per_token = CHARS_PER_TOKEN_PROSE
        detected_type = "prose"
    elif content_type == "auto":
        if ext in CODE_LIKE_EXTENSIONS:
            chars_per_token = CHARS_PER_TOKEN_CODE
            detected_type = "code"
        else:
            chars_per_token = CHARS_PER_TOKEN_DEFAULT
            detected_type = "prose/mixed"
    else:
        chars_per_token = CHARS_PER_TOKEN_DEFAULT
        detected_type = "unknown"

    estimated_tokens = int(estimated_chars / chars_per_token)

    if file_size_bytes == 0:
        recommendation = "SKIP"
        reason = "File is empty. No content to process."
    elif estimated_tokens < SKIP_THRESHOLD_TOKENS:
        recommendation = "SKIP"
        reason = f"File is tiny (~{estimated_tokens} tokens). Compression would not save tokens."
    elif estimated_tokens < DIRECT_READ_THRESHOLD_TOKENS:
        recommendation = "DIRECT_READ"
        reason = f"File is small (~{estimated_tokens} tokens). Read directly without compression."
    elif estimated_tokens < STRONG_COMPRESS_THRESHOLD:
        recommendation = "COMPRESS"
        reason = f"File is medium (~{estimated_tokens} tokens). Compression recommended."
    elif estimated_tokens < MUST_COMPRESS_THRESHOLD:
        recommendation = "COMPRESS"
        reason = f"File is large (~{estimated_tokens} tokens). Compression strongly recommended."
    else:
        recommendation = "COMPRESS"
        reason = f"File is very large (~{estimated_tokens} tokens). Compress it, because it can exceed the context window."

    # Assumed ratios. The actual ratio depends on the content.
    if estimated_tokens < 500:
        compression_ratio = 2.0
    elif estimated_tokens < 2000:
        compression_ratio = 5.0
    elif estimated_tokens < 10000:
        compression_ratio = 10.0
    else:
        compression_ratio = 15.0

    potential_savings = int(estimated_tokens * (1 - 1 / compression_ratio))

    return json.dumps(
        {
            "file_path": file_path,
            "file_size_bytes": file_size_bytes,
            "estimated_tokens": estimated_tokens,
            "content_type_detected": detected_type,
            "recommendation": recommendation,
            "reason": reason,
            "potential_token_savings": potential_savings,
            "estimated_compression_ratio": f"{compression_ratio}x",
            "needs_conversion": False,
            "is_text_readable": True,
            "conversion_tool": None,
        },
        indent=2,
    )
