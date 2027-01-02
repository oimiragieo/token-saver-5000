"""The MCP handlers work without torch.

The Docker image does not contain torch. A module-level ``import torch`` anywhere in the import
chain of the handlers would make every tool call fail. The checks run in a new interpreter in
which importing torch is blocked, because other tests may already have imported it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# This code blocks the import of torch, as in an environment without torch.
_BLOCK_TORCH = """
import sys

class _BlockTorch:
    def find_module(self, name, path=None):
        return self if name == "torch" or name.startswith("torch.") else None
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"No module named {name!r} (blocked by the test)")
        return None

sys.meta_path.insert(0, _BlockTorch())
assert "torch" not in sys.modules, "torch was already imported - the block is too late"
"""


def _run(body: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _BLOCK_TORCH + body],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=600,
        check=False,
    )


def test_the_block_itself_works() -> None:
    """Importing torch fails in the subprocess. The other tests depend on this."""
    proc = _run("\nimport torch\nprint('IMPORTED')\n")
    assert "IMPORTED" not in proc.stdout, "torch was imported in the subprocess"


def test_adaptive_rate_allocator_imports_without_torch() -> None:
    """The two classes that do not need torch can be imported."""
    proc = _run(
        "\nfrom src.adaptive_rate_allocator import ContextWindowAdapter, "
        "MultiLevelSemanticEncoder\nprint('OK', bool(ContextWindowAdapter), "
        "bool(MultiLevelSemanticEncoder))\n"
    )
    assert (
        "OK True True" in proc.stdout
    ), f"import failed without torch.\nstderr tail: {proc.stderr.strip()[-600:]}"


def test_the_mcp_handler_chain_imports_without_torch() -> None:
    """The tool schemas and all handlers can be imported."""
    proc = _run(
        "\nfrom src.handlers.mcp_core import setup_mcp_tools\n"
        "tools = setup_mcp_tools(profile='full')\n"
        "print('TOOLS', len(tools))\n"
    )
    line = next((x for x in proc.stdout.splitlines() if x.startswith("TOOLS")), None)
    assert line, (
        "the MCP handler chain could not import without torch -- this is the "
        f"defect that returned 500 on every gateway request.\nstderr tail: "
        f"{proc.stderr.strip()[-800:]}"
    )
    count = int(line.split()[1])
    assert count > 15, f"tool catalogue collapsed to {count} tools without torch"


def test_the_server_context_builds_without_torch() -> None:
    """ContextWindowAdapter, which the server context contains, can be created without torch."""
    proc = _run(
        "\nfrom src.adaptive_rate_allocator import ContextWindowAdapter\n"
        "a = ContextWindowAdapter(None)\n"
        "print('BUILT', type(a).__name__)\n"
    )
    assert "BUILT ContextWindowAdapter" in proc.stdout, (
        "ContextWindowAdapter cannot be constructed without torch -- "
        "SemanticModulatorServer() will fail and the MCP gateway will serve an "
        f"empty context.\nstderr tail: {proc.stderr.strip()[-600:]}"
    )


def test_the_allocator_works_without_torch() -> None:
    """Without torch, adapt_to_context_window uses a deterministic numpy allocator.

    Its ratios lie between 0.10 and 0.30, like those of the version with torch.
    """
    proc = _run(
        "\nimport networkx as nx\n"
        "from src.adaptive_rate_allocator import _build_adaptive_rate_allocator_cls\n"
        "alloc = _build_adaptive_rate_allocator_cls()()\n"
        "g = nx.Graph(); g.add_edges_from([(1,2),(2,3),(3,1),(3,4)])\n"
        "kw = dict(graph=g, available_context_tokens=50000, "
        "max_context_tokens=100000, query_priority=0.5)\n"
        "r1, d = alloc(**kw)\n"
        "r2, _ = alloc(**kw)\n"
        "print('ALLOC', r1, 0.10 <= r1 <= 0.30, r1 == r2, d['allocator'])\n"
    )
    line = next((x for x in proc.stdout.splitlines() if x.startswith("ALLOC")), None)
    assert line, (
        "the allocator raised instead of degrading - a torch-free image would "
        f"500 adapt_to_context_window.\nstderr tail: {proc.stderr.strip()[-600:]}"
    )

    _, ratio, in_band, deterministic, which = line.split()
    assert in_band == "True", f"ratio {ratio} is outside the documented [0.10, 0.30] band"
    assert deterministic == "True", "identical inputs gave different ratios"
    assert which == "numpy_deterministic", (
        f"diagnostics must name the path that produced the number, got {which!r} - "
        f"a caller cannot otherwise tell a deterministic ratio from a sampled one"
    )


def test_the_symbol_still_resolves_without_torch_and_says_which_path() -> None:
    """The name can be imported, and the class name shows which allocator is used."""
    proc = _run(
        "\nimport src.adaptive_rate_allocator as m\n"
        "cls = m.AdaptiveRateAllocator\n"
        "print('CLASS', cls.__name__)\n"
    )
    line = next((x for x in proc.stdout.splitlines() if x.startswith("CLASS")), None)
    assert line, (
        "the AdaptiveRateAllocator attribute did not resolve without torch.\n"
        f"stderr tail: {proc.stderr.strip()[-500:]}"
    )
    name = line.split()[1]
    assert name == "_NumpyRateAllocator", f"expected the allocator without torch, got {name!r}"
