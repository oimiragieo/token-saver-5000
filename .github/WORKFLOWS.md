# GitHub Actions

[Token Saver 5000](../README.md) · [Documentation](../docs/README.md) · [Run history](https://github.com/oimiragieo/token-saver-5000/actions)

This page describes the purpose of each workflow. The workflow files define the triggers, the order of the jobs and the conditions for a release.

## Validation

| Workflow | What it checks |
| --- | --- |
| [CI](workflows/ci.yml) | Formatting, linting, types, the [writing standard](../docs/getting-started/CONTRIBUTING.md#writing-standard), tests and coverage. Build and Publish also call this workflow |
| [MCP Profile Guard](workflows/mcp-profile-guard.yml) | The tools of each MCP profile and their routing |
| [Benchmark Guard](workflows/benchmark-guard.yml) | The benchmark and its minimum values |
| [Skill CI](workflows/skill-ci.yml) | Formatting, linting and tests of the context compression skill |
| [Dependency Audit](workflows/dependency-audit.yml) | Known vulnerabilities in the packages of the container image, every week and after a change of their versions |

The last four workflows run only when related files change or, for the audit, every week. The workflows [lint](workflows/lint.yml) and [test](workflows/test.yml) run only when they are started manually. CI contains all their checks.

## Build and release

| Workflow | What it does |
| --- | --- |
| [Build](workflows/build.yml) | Builds the container image, tests it over stdio and HTTP, checks its license files and publishes it with a provenance statement. A push to `main` or `develop` and a version tag publish the image. A manual run publishes it only with `push_to_registry`. A pull request does not publish it |
| [Deploy](workflows/deploy.yml) | Deploys to Kubernetes after a version tag or a manual start |
| [Publish](workflows/publish.yml) | Publishes the wheel and the source archive that CI has tested to PyPI |

A `v*` tag starts all three workflows. Check the commit and the approvals of the environments before you create the tag.

To release only the Python package, create the tag `pypi-X.Y.Z` on the approved commit, start the Publish workflow from `main` and enter this tag. The tag does not start Build or Deploy. CI compares the version and the license files in both archives with the tagged commit and installs the wheel in a clean environment. The files are uploaded only after these checks pass.

Use a new version for each release. Do not change existing tags, copyright notices or earlier license grants. Before a release, check the version, the production grant and the change date in the [license](../LICENSE), and the [licensing examples](../COMMERCIAL.md).

## Maintainer guides

- [Development and local checks](../docs/getting-started/CONTRIBUTING.md)
- [Benchmark regression checks](../docs/guides/BENCHMARK_HARNESS.md)
- [Container deployment](../docs/deployment/DOCKER.md) and [Kubernetes manifests](../deployment/kubernetes/README.md)
- [Backup, upgrade and rollback](../docs/deployment/DEPLOYMENT.md#upgrading)
