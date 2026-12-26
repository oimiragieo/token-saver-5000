# Container Storage Plan (OPS-001, part 1)

**Goal:** the Docker image keeps documents in its `/data` volume, and starts on a read-only
root filesystem without internet access.

**Cause:** nine modules hard-code `.semantic_modulator_data`, relative to the working directory.
The documented `DATA_DIR` is never read, so containers write below `/app`.

| Change | Files | Test |
|---|---|---|
| One `GOTCONTEXT_DATA_DIR` setting used by every store; the default stays the same | `src/data_dir.py` and the nine modules | `tests/test_data_dir.py` |
| Set it to `/data`; include the tiktoken vocabulary in the image | `Dockerfile` | image test in `build.yml` |
| Test the image read-only, offline, with the documented volume | `build.yml` | `tests/test_ci_workflows.py` |
| Correct settings and commands that never worked | `docker-compose.yml`, `docs/deployment/DOCKER.md`, `deployment/kubernetes/configmap.yaml` | |

**Why not `DATA_DIR`:** the server also runs from users' shells, where another project may set
that name. Documents would silently move.

**Out of scope:** the Kubernetes deployment. Its pods have no stdin, so the stdio server exits,
and the HTTP server has no MCP route. It needs either an HTTP MCP endpoint or to be withdrawn;
that is the maintainer's decision.
