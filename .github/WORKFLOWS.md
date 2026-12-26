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
| [Build](workflows/build.yml) | Build once and check the image's licenses, stdio and HTTP before pushing the tested image and its provenance. Pushes to `main`, `develop` and matching version tags publish automatically. Manual runs require `push_to_registry` to publish. Pull requests only test. |
| [Deploy](workflows/deploy.yml) | Deploy to Kubernetes from a version tag or a manual dispatch. |
| [Publish](workflows/publish.yml) | Publish the exact wheel and source archive validated by CI through the PyPI environment. |

A `v*` tag can start all three workflows. Check the target revision and environment approvals before tagging a release.

For a Python-only release, create a `pypi-X.Y.Z` tag on the approved commit and select that existing tag in the Publish workflow's input. Run the workflow from `main`. This tag does not trigger Build or Deploy. CI resolves the tag once, checks the package version and compares the license documents in both archives with the tagged files. It installs the wheel in a clean environment before the publish job can upload either file.

Use a new version for each publication. Preserve existing tags, copyright notices and prior grants. For release review, compare the package and source-only versions, the production grant, the version's change date and the public [licensing examples](../COMMERCIAL.md).

## Maintainer guides

- [Development and local checks](../docs/getting-started/CONTRIBUTING.md)
- [Benchmark regression checks](../docs/guides/BENCHMARK_HARNESS.md)
- [Container deployment](../docs/deployment/DOCKER.md) and [Kubernetes manifests](../deployment/kubernetes/README.md)
- [Backup, upgrade and rollback](../docs/deployment/DEPLOYMENT.md#upgrading)
