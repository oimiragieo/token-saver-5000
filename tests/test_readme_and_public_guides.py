"""The README and the guides describe the current interface."""

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _read(relative_path: str) -> str:
    return (REPO_ROOT / relative_path).read_text(encoding="utf-8")


def test_github_displays_the_product_readme():
    # GitHub gives a README directly under .github precedence over the root one.
    shadows = [
        path.name
        for path in (REPO_ROOT / ".github").iterdir()
        if path.is_file() and path.stem.casefold() == "readme"
    ]
    assert not shadows, f"These files hide the product README on GitHub: {shadows}"
    assert (REPO_ROOT / "README.md").is_file()


def test_readme_and_docs_index_link_to_existing_files():
    # The package description needs absolute GitHub links. The docs index uses relative ones.
    targets = re.findall(
        r"^\[[\w-]+\]: https://\S+/token-saver-5000/(?:(?:blob|tree)/)?main/([^#\s]+)",
        _read("README.md"),
        re.MULTILINE,
    )
    assert "docs/README.md" in targets
    for target in targets:
        assert (REPO_ROOT / target).exists(), target

    for target in re.findall(r"\]\(([^)#]+)", _read("docs/README.md")):
        if not target.startswith("https://"):
            assert (REPO_ROOT / "docs" / target).exists(), target


def test_readme_mentions_multi_tenant_and_web_api_positioning():
    readme = _read("README.md").lower()

    assert "multi-tenant" in readme
    assert "workspace_id" in readme
    assert "user_id" in readme
    assert "http server" in readme or "web api" in readme


def test_saas_multi_tenant_guide_exists_and_covers_scope_fields():
    guide = _read("docs/deployment/SAAS_MULTI_TENANT.md").lower()

    for term in ("workspace_id", "user_id", "agent_id", "session_id", "isolation"):
        assert term in guide


def test_workflow_orchestration_guide_exists_and_covers_core_sequences():
    guide = _read("docs/guides/WORKFLOW_ORCHESTRATION.md").lower()

    for term in (
        "should_compress",
        "ingest_context",
        "read_skeleton",
        "search_semantic",
        "modulate_region",
        "advise_context",
    ):
        assert term in guide


def test_gitignore_separates_workspaces_from_public_inputs(tmp_path):
    # Exercise Git's path and negation rules in a clean repo, including on Linux.
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text(_read(".gitignore"), encoding="utf-8")
    local = {
        "backlog.md",
        "docs/BACKLOG.md",
        "workflow-ledger.md",
        ".orchestrator/state.json",
        ".wayfinder/task/MAP.md",
        ".claude/CLAUDE.md",
        ".mcp.json",
        ".env.production",
        "artifacts/ceo-update-2026-08-28.md",
        "artifacts/benchmarks/latest_baseline.json",
        "artifacts/competitor-analysis/checkout/source.py",
        "docs/plans/internal.md",
        "skills/example-workspace/iteration-1/outputs/result.json",
    }
    public = {
        ".env.example",
        ".github/workflows/ci.yml",
        "CLAUDE.md",
        "docs/README.md",
        "docs/reference/MCP_ROUTING.md",
        "artifacts/benchmarks/golden_thresholds.json",
        "benchmarks/corpus/medium.txt",
        "skills/token-saver-context-compression/evals/evals.json",
        "config/claude_desktop_config.example.json",
    }
    result = subprocess.run(
        ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "-z", "--stdin"],
        cwd=tmp_path,
        input="\0".join(sorted(local | public)) + "\0",
        text=True,
        capture_output=True,
        check=True,
    )
    assert set(result.stdout.rstrip("\0").split("\0")) == local


def test_public_checkout_has_no_tracked_ignored_files():
    # Ignore rules alone cannot protect a file already in Git's index.
    tracked = subprocess.check_output(
        ["git", "ls-files", "--cached", "--ignored", "--exclude-per-directory=.gitignore"],
        cwd=REPO_ROOT,
        text=True,
    )
    assert not tracked, f"Local-only paths are still tracked:\n{tracked}"
