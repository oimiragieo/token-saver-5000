# Contributing to Token Saver 5000

Use the [repository guide](../CLAUDE.md) for the source map and the [contribution guide](../docs/getting-started/CONTRIBUTING.md) for setup. [Package metadata](../pyproject.toml) and the [CI workflow](workflows/ci.yml) define the supported Python versions, commands and checks.

- Keep MCP tool schemas, registration and handlers aligned. [Routing](../docs/reference/MCP_ROUTING.md) explains how registration and dispatch work.
- Keep stdout available for the stdio transport. Send diagnostics to the logger.
- Add a regression test for changed behavior. For a protocol change, also test the client-visible response and run the [MCP smoke test](../scripts/smoke_mcp_server.py) with temporary storage.
- Keep local client configuration, generated results, internal work logs and evaluation workspaces out of commits.
- Run `python scripts/generate_claude_folder_guides.py` when the source map changes. Review the generated diff before staging.
