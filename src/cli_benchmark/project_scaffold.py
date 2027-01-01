"""Create temporary project directories for the MCP mode of the CLI benchmark."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLAUDE_MD_TOKENSAVER = """\
# Token Saver Benchmark Project

The Token Saver 5000 MCP server is available in this project.

## Required workflow

Follow these steps before you answer a question about the document:

1. Read corpus.txt
2. Call `ingest_context` with the file content and file_id="corpus"
3. Call `read_skeleton` with file_id="corpus" to get the compressed document
4. Answer the questions from the compressed document

Do not answer from the original file.
"""

GEMINI_MD_TOKENSAVER = """\
# Token Saver Benchmark Project

The Token Saver 5000 MCP server is available in this project.

## Required workflow

Follow these steps before you answer a question about the document:

1. Read corpus.txt
2. Call `ingest_context` with the file content and file_id="corpus"
3. Call `read_skeleton` with file_id="corpus" to get the compressed document
4. Answer the questions from the compressed document

Do not answer from the original file.
"""


def _mcp_settings_claude() -> dict:
    """Return the content of .claude/settings.json with the MCP server."""
    return {
        "mcpServers": {
            "token-saver": {
                "command": "token-saver-mcp",
                "args": [],
                "cwd": str(PROJECT_ROOT),
                "env": {"PYTHONPATH": str(PROJECT_ROOT)},
            }
        }
    }


def _mcp_settings_gemini() -> dict:
    """Return the content of .gemini/settings.json with the MCP server."""
    return {
        "mcpServers": {
            "token-saver": {
                "command": "token-saver-mcp",
                "args": [],
                "cwd": str(PROJECT_ROOT),
                "env": {"PYTHONPATH": str(PROJECT_ROOT)},
            }
        }
    }


def create_vanilla(corpus_path: Path, provider: str) -> Path:
    """Create a project directory that contains only the document."""
    tmp = Path(tempfile.mkdtemp(prefix=f"bench_vanilla_{provider}_"))
    shutil.copy2(corpus_path, tmp / "corpus.txt")
    return tmp


def create_with_mcp(corpus_path: Path, provider: str) -> Path:
    """Create a project directory with the document and the MCP server.

    The server is configured for Claude and Gemini. Other providers get only the document.
    """
    tmp = Path(tempfile.mkdtemp(prefix=f"bench_mcp_{provider}_"))
    shutil.copy2(corpus_path, tmp / "corpus.txt")

    if provider == "claude":
        config_dir = tmp / ".claude"
        config_dir.mkdir()
        with open(config_dir / "settings.json", "w") as f:
            json.dump(_mcp_settings_claude(), f, indent=2)
        (tmp / "CLAUDE.md").write_text(CLAUDE_MD_TOKENSAVER, encoding="utf-8")
    elif provider == "gemini":
        config_dir = tmp / ".gemini"
        config_dir.mkdir()
        with open(config_dir / "settings.json", "w") as f:
            json.dump(_mcp_settings_gemini(), f, indent=2)
        (tmp / "GEMINI.md").write_text(GEMINI_MD_TOKENSAVER, encoding="utf-8")

    return tmp


def cleanup(path: Path) -> None:
    """Delete a project directory."""
    if path.exists() and path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
