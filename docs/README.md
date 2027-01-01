# Token Saver 5000 documentation

Token Saver 5000 is the self-hosted MCP server of gotcontext.ai. It shortens documents and tool output for language models and keeps the original text available. Start with the [installation guide](getting-started/GETTING_STARTED.md), which connects a client and retrieves a passage from a sample document.

## Use the server

| Task | Guide |
| --- | --- |
| Install the server, connect a client and configure it | [Getting started](getting-started/GETTING_STARTED.md) |
| Understand how compression and retrieval work | [How it works](guides/HOW_IT_WORKS.md) |
| Find a tool and its parameters | [Tools reference](guides/MCP_TOOLS_GUIDE.md) · [Tool profiles](reference/MCP_TOOL_COUNTS.md) |
| Combine tools for a task | [Workflows](guides/WORKFLOW_ORCHESTRATION.md) |
| Use the server with Claude Code | [Claude Code](guides/CLAUDE_CODE_SETUP.md) · [Hooks](guides/HOOK_RECIPES.md) |
| Work with changing files, code and images | [File synchronization](guides/FILE_SYNC.md) · [Code and images](guides/CODE_AND_IMAGES.md) |
| Shorten command output or the results of another MCP server | [Filter rules](guides/FILTER_RULES_DSL.md) · [MCP proxy](reference/PROXY.md) |
| Reuse prompts that the provider has processed before | [Prompt caching](guides/PROMPT_CACHING.md) · [Provider and client compatibility](guides/PROVIDER_CACHE_COMPATIBILITY.md) |
| Observe token use, savings and budgets | [Token use](reference/TOKEN_ECONOMY.md) · [Example](getting-started/GETTING_STARTED.md#track-usage-and-budgets) |
| Use the library or scripts without an MCP client | [Python API](reference/API_REFERENCE.md) · [Python examples](../examples/) · [Scripts and skill](guides/CLAUDE_SKILL_PACKAGING.md) |
| Solve a problem | [Troubleshooting](guides/TROUBLESHOOTING.md) |

### Usage tools in the full profile

These tools help to measure and control token use. The [tools reference](guides/MCP_TOOLS_GUIDE.md) describes their parameters.

| Goal | Tools |
| --- | --- |
| Choose how much text to keep | `estimate_tokens`, `recommend_compression`, `configure_for_client`, `set_compression_profile` |
| Resume work and plan cache use | `recover_session`, `advise_cache_strategy` |
| Recover stored output | `list_tee_entries`, `get_original_output`, `tee_store_stats` |
| Review savings and usage | `get_savings_report`, `discover_savings`, `check_budget`, `export_team_data` |

## Deploy and operate

| Task | Guide |
| --- | --- |
| Deploy, configure, monitor, back up and upgrade | [Deployment](deployment/DEPLOYMENT.md) |
| Run the container image | [Docker](deployment/DOCKER.md) · [Kubernetes](../deployment/kubernetes/README.md) |
| Connect remote clients | [MCP over HTTP](deployment/SECURITY.md#mcp-over-http) |
| Separate customers or teams | [Multi-tenant deployment](deployment/SAAS_MULTI_TENANT.md) |
| Review the security controls | [Security](deployment/SECURITY.md) |
| Report a problem | [Bug reports](https://github.com/oimiragieo/token-saver-5000/issues) · [Private security reports](deployment/SECURITY.md#reporting-a-vulnerability) |

## Develop

| Task | Guide |
| --- | --- |
| Contribute a change | [Contributing](getting-started/CONTRIBUTING.md) · [GitHub Actions](../.github/WORKFLOWS.md) |
| Understand the structure of the code | [Architecture](reference/ARCHITECTURE.md) · [Request routing](reference/MCP_ROUTING.md) |
| Measure compression | [Public benchmark](../BENCHMARK.md) · [Regression benchmark](guides/BENCHMARK_HARNESS.md) |
| Read about the underlying research | [Research background](research/RESEARCH_SYNTHESIS.md) |

## Releases and license

- [Changelog](../CHANGELOG.md)
- [Business Source License 1.1](../LICENSE)
- [Commercial use](../COMMERCIAL.md)
