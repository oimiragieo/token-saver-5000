"""
Semantic Modulator - Adaptive Semantic Fidelity MCP Server

Combining Semantic Communication with Fidelity-Preserving Encoding
to achieve context-aware compression for AI interactions.
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("gotcontext-server")
except PackageNotFoundError:
    __version__ = "0.11.0"  # source-only and container installs
