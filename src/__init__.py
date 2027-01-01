"""Compression engine and MCP server of the gotcontext-server distribution."""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("gotcontext-server")
except PackageNotFoundError:
    __version__ = "0.12.0"  # source-only and container installs
