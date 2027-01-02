"""Tests for the GitHub Actions workflows and the shell entry points."""

import fnmatch
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
LEGACY_TEST_WORKFLOW = ROOT / ".github" / "workflows" / "test.yml"
LEGACY_LINT_WORKFLOW = ROOT / ".github" / "workflows" / "lint.yml"
SKILL_CI = ROOT / ".github" / "workflows" / "skill-ci.yml"
BENCHMARK_GUARD = ROOT / ".github" / "workflows" / "benchmark-guard.yml"
MCP_PROFILE_GUARD = ROOT / ".github" / "workflows" / "mcp-profile-guard.yml"


def _bash():
    bash = shutil.which("bash")
    if os.name == "nt" and (git := shutil.which("git")):
        # The WSL launcher in System32 does not pass on the Windows file paths in the environment.
        git_bash = Path(git).parents[1] / "bin" / "bash.exe"
        if git_bash.is_file():
            bash = str(git_bash)
    assert bash, "Install Bash to exercise the shell entry points"
    return bash


def test_bash_installer_forwards_print_config_without_writing(tmp_path):
    home = str(tmp_path)
    result = subprocess.run(
        [_bash(), "scripts/install_mcp.sh", "--print-config"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
        env={
            **os.environ,
            "HOME": home,
            "USERPROFILE": home,
            "APPDATA": home,
            "XDG_CONFIG_HOME": home,
        },
    )
    assert "token-saver" in json.loads(result.stdout)["mcpServers"]
    assert not list(tmp_path.rglob("claude_desktop_config.json"))


def test_bash_entrypoints_use_lf_on_every_checkout():
    assert "*.sh text eol=lf" in (ROOT / ".gitattributes").read_text(encoding="utf-8")
    for directory in [ROOT / "scripts", ROOT / "deployment/kubernetes"]:
        for script in directory.glob("*.sh"):
            assert b"\r" not in script.read_bytes(), script


def test_docker_runtime_install_cannot_ignore_a_failed_dependency():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8").replace("\\\n", " ")
    install = next(
        line
        for line in dockerfile.splitlines()
        if line.startswith("RUN ") and "-r /tmp/requirements-docker-runtime.txt" in line
    )
    assert "|| true" not in install


def test_ci_workflow_exists_and_runs_canonical_validation():
    assert CI_WORKFLOW.exists()
    content = CI_WORKFLOW.read_text(encoding="utf-8")

    assert "name: CI" in content
    assert "workflow_dispatch:" in content
    assert 'python-version: ["3.10", "3.11", "3.12"]' in content
    assert "python -m black --check src tests scripts" in content
    assert "python -m ruff check src tests scripts" in content
    assert "python -m mypy" in content
    assert "python scripts/check_claude_folder_guides_sync.py" in content
    assert (
        'pytest -q -o addopts="" tests/test_ci_workflows.py tests/test_claude_folder_guides.py '
        "tests/test_mcp_packaging.py" in content
    )
    assert (
        "python -m pytest tests/ -q --cov=src --cov-report=term --cov-fail-under=70"
        " --ignore=tests/test_performance.py" in content
    )
    assert "python -m build" in content
    assert "python -m twine check dist/*" in content
    assert "token-saver-install-mcp" in content
    assert "--print-config" in content


def test_legacy_test_workflow_is_manual_deprecated_shim():
    assert LEGACY_TEST_WORKFLOW.exists()
    content = LEGACY_TEST_WORKFLOW.read_text(encoding="utf-8")

    assert "name: Legacy Test (Deprecated)" in content
    assert "workflow_dispatch:" in content
    assert "pull_request:" not in content
    assert "push:" not in content
    assert "ci.yml" in content
    assert "deprecated compatibility workflow" in content


def test_legacy_lint_workflow_is_manual_deprecated_shim():
    assert LEGACY_LINT_WORKFLOW.exists()
    content = LEGACY_LINT_WORKFLOW.read_text(encoding="utf-8")

    assert "name: Legacy Lint (Deprecated)" in content
    assert "workflow_dispatch:" in content
    assert "pull_request:" not in content
    assert "push:" not in content
    assert "ci.yml" in content
    assert "deprecated compatibility workflow" in content


def test_skill_ci_workflow_exists():
    assert SKILL_CI.exists()


def test_skill_ci_workflow_has_path_filters_and_commands():
    content = SKILL_CI.read_text(encoding="utf-8")
    assert "name: Skill CI" in content
    assert "pull_request:" in content
    assert "paths:" in content
    assert "scripts/skills/**" in content
    assert "skills/**" in content
    assert "tests/test_skill_scripts.py" in content
    assert "python -m black --check" in content
    assert "python -m ruff check" in content
    assert (
        'pytest -q -o addopts="" tests/test_skill_scripts.py tests/test_help_handlers.py' in content
    )


def test_benchmark_guard_workflow_exists_and_has_regression_gate():
    assert BENCHMARK_GUARD.exists()
    content = BENCHMARK_GUARD.read_text(encoding="utf-8")

    assert "name: Benchmark Guard" in content
    assert "pull_request:" in content
    assert "paths:" in content
    assert "src/benchmark_harness.py" in content
    assert "scripts/benchmarks/**" in content
    assert "tests/fixtures/benchmark_corpus.json" in content
    assert (
        "python scripts/benchmarks/run_benchmarks.py --compare baseline,query_guided,evidence_aware"
        in content
    )
    assert "python scripts/benchmarks/check_benchmark_guard.py" in content
    assert "--strict-case-set" in content
    assert "GITHUB_STEP_SUMMARY" in content


def test_mcp_profile_guard_workflow_exists_and_checks_core_contract():
    assert MCP_PROFILE_GUARD.exists()
    content = MCP_PROFILE_GUARD.read_text(encoding="utf-8")

    assert "name: MCP Profile Guard" in content
    assert "pull_request:" in content
    assert "src/handlers/mcp_core/**" in content
    assert "src/server.py" in content
    assert "tests/test_tool_profiles.py" in content
    assert "tests/test_server_unit.py" in content
    assert (
        'pytest -q -o addopts="" tests/test_tool_profiles.py tests/test_server_unit.py' in content
    )


WORKFLOW_DIR = ROOT / ".github" / "workflows"


def test_every_repo_path_named_in_a_workflow_exists():
    """After a rename a path filter would never match and a command would fail."""
    named = {
        (workflow.name, path)
        for workflow in WORKFLOW_DIR.glob("*.yml")
        for path in re.findall(
            r"(?<![\w/.$-])((?:src|tests|scripts)/[\w./*-]+)", workflow.read_text(encoding="utf-8")
        )
    }

    missing = [(name, path) for name, path in sorted(named) if not list(ROOT.glob(path))]
    assert len(named) > 20
    assert not missing


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOW_DIR / name).read_text(encoding="utf-8"))


def _needs(job: dict) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs)


def test_external_actions_are_pinned_to_commit_shas():
    """Tags and branches can be moved to other commits. A full commit SHA cannot."""
    unpinned = []
    found = 0
    for path in sorted(WORKFLOW_DIR.glob("*.yml")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = re.match(r"\s*(?:-\s*)?uses:\s*(\S+)(.*)$", line)
            if not match or match.group(1).startswith("./"):
                continue
            found += 1
            if not re.search(r"@[0-9a-f]{40}$", match.group(1)) or "# v" not in match.group(2):
                unpinned.append(f"{path.name}:{number}: {line.strip()}")
    assert found, "no actions found"
    assert not unpinned, "pin to a full commit SHA with a '# vX.Y.Z' comment:\n" + "\n".join(
        unpinned
    )


def test_workflows_never_pipe_downloads_into_a_shell():
    offenders = [
        f"{path.name}:{number}"
        for path in sorted(WORKFLOW_DIR.glob("*.yml"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"\b(curl|wget)\b.*\|\s*(sudo\s+)?(ba|z)?sh\b", line)
    ]
    assert not offenders, f"download, verify a checksum, then run: {offenders}"


def test_doc_sync_failures_cannot_skip_the_test_suite():
    """A failed check of the generated documentation must not skip the test jobs."""
    jobs = _workflow("ci.yml")["jobs"]
    doc_commands = ("check_claude_folder_guides_sync.py", "audit_env_example.py")
    doc_jobs = {
        name
        for name, job in jobs.items()
        if any(cmd in step.get("run", "") for step in job["steps"] for cmd in doc_commands)
    }
    assert doc_jobs == {"doc-sync"}
    assert not {name for name, job in jobs.items() if doc_jobs & set(_needs(job))}


def test_images_and_packages_are_published_only_after_ci_passes():
    # PyYAML reads the bare key ``on`` as boolean True.
    assert "workflow_call" in _workflow("ci.yml")[True]
    for workflow, publishing_job in (
        ("build.yml", "build"),
        ("publish.yml", "build-and-publish"),
    ):
        jobs = _workflow(workflow)["jobs"]
        assert jobs["ci"]["uses"] == "./.github/workflows/ci.yml"
        assert "ci" in _needs(jobs[publishing_job]), f"{workflow} can publish untested code"
        assert "if" not in jobs[publishing_job], "a condition such as always() would skip the gate"


def test_pypi_uploads_the_license_checked_distributions_from_ci():
    ci = _workflow("ci.yml")["jobs"]["package-validation"]["steps"]
    check = next(i for i, step in enumerate(ci) if "check_distribution.py" in step.get("run", ""))
    upload = next(i for i, step in enumerate(ci) if "upload-artifact@" in step.get("uses", ""))
    assert check < upload
    assert not {"if", "continue-on-error"} & set(ci[check])
    assert ci[check]["env"]["RELEASE_TAG"] == "${{ inputs.release_tag }}"

    jobs = _workflow("publish.yml")["jobs"]
    assert jobs["ci"]["with"]["release_tag"]
    steps = jobs["build-and-publish"]["steps"]
    download, publish = steps
    assert "actions/download-artifact@" in download["uses"]
    assert download["with"]["name"] == ci[upload]["with"]["name"]
    assert "dist/*" in ci[upload]["with"]["path"]
    assert "pypa/gh-action-pypi-publish@" in publish["uses"]
    assert publish["with"]["packages-dir"] == "dist/"


def test_image_licenses_are_checked_before_push():
    build = _workflow("build.yml")
    paths = set(build[True]["pull_request"]["paths"])
    assert {"LICENSE", "NOTICE", "COMMERCIAL.md", ".dockerignore", "pyproject.toml"} <= paths
    steps = build["jobs"]["build"]["steps"]
    labels = next(s["with"]["labels"] for s in steps if s.get("id") == "meta")
    assert "org.opencontainers.image.licenses=BUSL-1.1" in labels
    check = next(i for i, s in enumerate(steps) if "COMMERCIAL.md" in s.get("run", ""))
    load = next(i for i, s in enumerate(steps) if "docker load" in s.get("run", ""))
    push = next(i for i, s in enumerate(steps) if s.get("id") == "publish_image")
    assert load < check < push
    assert not {"if", "continue-on-error"} & set(steps[check])
    assert all(name in steps[check]["run"] for name in ("LICENSE", "NOTICE", "docker run", "cmp"))


def test_image_completes_a_real_mcp_session_before_it_is_pushed():
    """An image is pushed only after it has completed an MCP session over stdio and HTTP."""
    steps = _workflow("build.yml")["jobs"]["build"]["steps"]
    builds = [
        (number, step["with"])
        for number, step in enumerate(steps)
        if "docker/build-push-action@" in step.get("uses", "")
    ]
    [(build_at, build)] = builds
    test_at, load = next((i, s) for i, s in enumerate(steps) if "docker load" in s.get("run", ""))
    push_at, publish = next((i, s) for i, s in enumerate(steps) if s.get("id") == "publish_image")
    stdio, http = (
        (number, step)
        for number, step in enumerate(steps)
        if "scripts/smoke_mcp_server.py" in step.get("run", "")
    )

    assert build_at < test_at and "push" not in build
    assert build["provenance"] == "mode=max"
    assert build["outputs"] == "type=oci,tar=false,dest=${{ runner.temp }}/image"
    assert "docker-archive:$RUNNER_TEMP/runtime.tar:token-saver-5000:test" in load["run"]
    assert 'docker load --input "$RUNNER_TEMP/runtime.tar"' in load["run"]
    for step in load, publish:
        assert "oci:$RUNNER_TEMP/image" in step["run"]
    assert "skopeo copy --all --preserve-digests" in publish["run"]
    for smoke_at, smoke in (stdio, http):
        assert test_at < smoke_at < push_at
        assert "token-saver-5000:test" in smoke["run"]
        for option in ("--read-only", ":/data"):
            assert option in smoke["run"], "test the image the way it is documented to run"
        assert not {"if", "continue-on-error"} & set(smoke), "the test must stop the push"
    assert "docker run --rm -i " in stdio[1]["run"] and "--network none" in stdio[1]["run"]
    assert "MCP_TRANSPORT=http" in http[1]["run"]
    assert "docker run --rm --read-only" in http[1]["run"], "Kubernetes gives pods no stdin"


def test_docker_validation_checks_tags_and_manual_builds_default_to_local():
    workflow = _workflow("build.yml")
    manual = workflow[True]["workflow_dispatch"]["inputs"]["push_to_registry"]
    assert manual["type"] == "boolean" and manual["default"] is False
    ci = workflow["jobs"]["ci"]["with"]
    assert ci["release_tag"] == "${{ github.ref_type == 'tag' && github.ref_name || '' }}"
    job = workflow["jobs"]["build"]
    assert job["env"]["PUBLISH_IMAGE"] == (
        "${{ github.event_name == 'push' || "
        "(github.event_name == 'workflow_dispatch' && inputs.push_to_registry) }}"
    )
    gated = [
        s
        for s in job["steps"]
        if "docker/login-action" in s.get("uses", "") or "docker://" in s.get("run", "")
    ]
    assert len(gated) == 2
    assert all(s["if"] == "env.PUBLISH_IMAGE == 'true'" for s in gated)


def test_image_tags_are_valid_on_version_tags_and_pull_requests():
    """An empty ``{{branch}}``, as for tags and pull requests, gives the invalid tag ``-<sha>``."""
    steps = _workflow("build.yml")["jobs"]["build"]["steps"]
    rules = next(step for step in steps if step.get("id") == "meta")["with"]["tags"].splitlines()
    uses_branch = [rule for rule in rules if "{{branch}}" in rule]

    assert uses_branch
    for rule in uses_branch:
        assert "enable=${{ startsWith(github.ref, 'refs/heads/') }}" in rule


@pytest.mark.parametrize("job", ["deploy-staging", "deploy-production"])
def test_deploy_uses_the_same_published_digest_for_manual_and_tag_releases(job):
    build = _workflow("build.yml")["jobs"]
    assert build["build"]["outputs"]["digest"] == "${{ steps.docker_build.outputs.digest }}"
    release = build["deploy"]
    assert release["needs"] == "build"
    assert release["uses"] == "./.github/workflows/deploy.yml"
    assert release["with"]["image_digest"] == "${{ needs.build.outputs.digest }}"
    assert release["with"]["environment"] == "production"
    assert "github.event_name == 'push'" in release["if"] and "refs/tags/v" in release["if"]

    deploy = _workflow("deploy.yml")
    assert set(deploy[True]) == {"workflow_call", "workflow_dispatch"}
    for trigger in deploy[True].values():
        assert trigger["inputs"]["image_digest"]["required"] is True
    assert deploy["env"]["IMAGE_DIGEST"] == "${{ inputs.image_digest }}"
    assert "if" not in deploy["jobs"]["deploy-staging"]
    assert deploy["jobs"]["deploy-production"]["needs"] == "deploy-staging"
    assert deploy["jobs"]["deploy-production"]["if"] == "inputs.environment == 'production'"
    steps = deploy["jobs"][job]["steps"]
    render = next(step for step in steps if step.get("id") == "image")["run"]
    assert "${{" not in render, "workflow inputs must be passed via the environment"
    assert "pipefail" in render and "kustomize build deployment/kubernetes" in render
    assert "| python scripts/render_release.py" in render
    output = render.split(">")[-1].strip()
    assert output.endswith(".yaml")
    apply = next(step["run"] for step in steps if "kubectl apply" in step.get("run", ""))
    assert "kubectl apply -f " + output in apply
    assert not any("kustomize edit set image" in step.get("run", "") for step in steps)


@pytest.mark.parametrize("job", ["deploy-staging", "deploy-production"])
def test_deploy_checks_can_fail(job):
    steps = _workflow("deploy.yml")["jobs"][job]["steps"]
    script = {step.get("name"): step.get("run", "") for step in steps}

    assert "get secret token-saver-5000-secrets" in script["Check the MCP token"]
    health = script["Run health checks"]
    assert "/health/readiness" in health and "/mcp" in health
    assert "||" not in health
    assert "$1 < 2" not in "".join(script.values()), "there is exactly one replica"


def test_ci_concurrency_group_is_unique_per_calling_workflow():
    """CI also runs inside Build and Publish. With a shared group one run would cancel the other."""
    assert "${{ github.workflow }}" in _workflow("ci.yml")["concurrency"]["group"]


def test_built_wheel_is_exercised_through_a_real_mcp_session():
    steps = _workflow("ci.yml")["jobs"]["package-validation"]["steps"]
    script = "\n".join(step.get("run", "") for step in steps)
    assert "scripts/smoke_mcp_server.py --command" in script
    assert "python -m venv" in script, "a clean environment catches undeclared dependencies"


def test_ci_checks_the_writing_standard():
    steps = _workflow("ci.yml")["jobs"]["quality-gate"]["steps"]
    assert any("scripts/check_language.py" in step.get("run", "") for step in steps)


@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_benchmark_guard_runs_for_every_module_of_the_compressor(event):
    workflow = _workflow("benchmark-guard.yml")
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads the key "on" as true
    modules = [f"src/{path.name}" for path in (ROOT / "src").glob("semantic_compressor*.py")]
    for module in modules:
        assert any(fnmatch.fnmatch(module, pattern) for pattern in triggers[event]["paths"]), module
