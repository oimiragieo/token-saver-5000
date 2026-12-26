# Token Saver 5000 documentation

[Project overview](../README.md) · [Getting started](getting-started/GETTING_STARTED.md) · [Changelog](../CHANGELOG.md)

Token Saver 5000 is the self-hosted MCP server for gotcontext.ai. Start with the [installation guide](getting-started/GETTING_STARTED.md) to connect a client and retrieve a passage from a sample document.

## Use the server

| Task | Guide |
| --- | --- |
| Choose a tool profile and inspect the available tools | [Profiles and tool inventory](reference/MCP_TOOL_COUNTS.md) |
| Ingest, search and expand a document | [First request](getting-started/GETTING_STARTED.md#retrieve-a-source-passage) · [MCP tool guide](guides/MCP_TOOLS_GUIDE.md) |
| Set up an editor or use a script | [Claude Code](guides/CLAUDE_CODE_SETUP.md) · [Standalone skill](../skills/token-saver-context-compression/SKILL.md) · [Python examples](../examples/) |
| Work with changing files or other formats | [File synchronization](guides/FILE_SYNC.md) · [Code and images](guides/CODE_AND_IMAGES.md) |
| Coordinate agents and sessions | [Workflow orchestration](guides/WORKFLOW_ORCHESTRATION.md) · [Hook recipes](guides/HOOK_RECIPES.md) |
| Control how much context reaches a model | [MCP proxy](reference/PROXY.md) · [CLI output filters](guides/FILTER_RULES_DSL.md) · [Token budgets](getting-started/GETTING_STARTED.md#track-usage-and-budgets) |
| Reuse prompt prefixes | [Prompt caching](guides/PROMPT_CACHING.md) · [Provider compatibility](guides/PROVIDER_CACHE_COMPATIBILITY.md) |

## Usage tools in the full profile

The [tool schemas](../src/handlers/mcp_core/schemas_token_optimization.py) define the arguments for these tools. Use [`tools/list`](reference/MCP_TOOL_COUNTS.md) to check your installed version.

| Goal | Tools |
| --- | --- |
| Choose how much text to keep | `estimate_tokens`, `recommend_compression`, `configure_for_client`, `set_compression_profile` |
| Resume work and plan cache use | `recover_session`, `advise_cache_strategy` |
| Recover stored command output | `list_tee_entries`, `get_original_output`, `tee_store_stats` |
| Review savings and usage | `get_savings_report`, `discover_savings`, `check_budget`, `export_team_data` |

Run `gotcontext-stats --help` for local dashboard and export options. Use your provider’s own usage reports to reconcile costs.

## Deploy and operate

| Task | Guide |
| --- | --- |
| Choose a transport and plan storage | [Server configuration](getting-started/GETTING_STARTED.md#configure-the-server) · [Docker](deployment/DOCKER.md) · [Kubernetes](../deployment/kubernetes/README.md) |
| Connect a remote client | [MCP over HTTP](deployment/SECURITY.md#mcp-over-http) · [Multi-tenant deployment](deployment/SAAS_MULTI_TENANT.md) |
| Maintain an installation | [Deployment and upgrades](deployment/DEPLOYMENT.md#upgrading) · [Troubleshooting](guides/TROUBLESHOOTING.md) |
| Report a problem | [Bug reports](https://github.com/oimiragieo/token-saver-5000/issues) · [Private security reports](deployment/SECURITY.md#reporting-a-vulnerability) |

## Understand and extend

- **How it works** · [Compression and retrieval](guides/HOW_IT_WORKS.md) · [Architecture](reference/ARCHITECTURE.md) · [Research background](research/RESEARCH_SYNTHESIS.md)
- **Interfaces** · [Python API](reference/API_REFERENCE.md) · [MCP routing](reference/MCP_ROUTING.md) · [Tool definitions](../src/handlers/mcp_core/)
- **Measurement** · [Reproduce the public benchmark](../BENCHMARK.md) · [Regression harness](guides/BENCHMARK_HARNESS.md) · [Token economy](reference/TOKEN_ECONOMY.md)
- **Development** · [Contributing](getting-started/CONTRIBUTING.md) · [GitHub Actions](../.github/WORKFLOWS.md) · [Release history](../CHANGELOG.md)
- **Licensing** · [Business Source License 1.1](../LICENSE) · [Commercial use](../COMMERCIAL.md)
