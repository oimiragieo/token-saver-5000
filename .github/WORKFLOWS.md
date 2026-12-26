# GitHub Actions

[Token Saver 5000](../README.md) · [Documentation](../docs/README.md) · [Run history](https://github.com/oimiragieo/token-saver-5000/actions)

Use the workflow definitions below to check the current triggers, job dependencies and release conditions.

## Validation

| Workflow | What it checks |
| --- | --- |
| [CI](workflows/ci.yml) | Product formatting, linting, tests and coverage. Build and publish also call this workflow. |
| [MCP Profile Guard](workflows/mcp-profile-guard.yml) | Tool registration and routing contracts for the MCP profiles. |
| [Benchmark Guard](workflows/benchmark-guard.yml) | Benchmark harness tests and regression limits. |
| [Skill CI](workflows/skill-ci.yml) | Formatting, linting and tests for the context compression skill. |

The three focused checks use path filters. The legacy [lint](workflows/lint.yml) and [test](workflows/test.yml) workflows are manual compatibility entry points. Use CI for product validation.

## Build and release

| Workflow | When to use it |
| --- | --- |
| [Build](workflows/build.yml) | Build and test the container. The event and workflow inputs determine whether the image is pushed. |
| [Deploy](workflows/deploy.yml) | Deploy to Kubernetes from a version tag or a manual dispatch. |
| [Publish](workflows/publish.yml) | Build and publish the `gotcontext-server` Python distribution using the PyPI environment. |

A `v*` tag can start all three workflows. Check the target revision and environment approvals before tagging a release.

## Maintainer guides

- [Workflow reference](workflows/README.md) and [quick reference](WORKFLOWS_QUICK_REFERENCE.md)
- [Setup checklist](WORKFLOWS_SETUP_CHECKLIST.md)
- [Workflow design](WORKFLOWS_ARCHITECTURE.md) and [overview](WORKFLOWS_SUMMARY.md)
- [Container deployment](../docs/deployment/DOCKER.md) and [Kubernetes manifests](../deployment/kubernetes/README.md)
