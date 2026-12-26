# Token Saver 5000

[![CI][ci-badge]][ci] [![Build][build-badge]][build]

**Self-hosted context compression for AI agents.**

Token Saver 5000 turns long documents and code into a searchable outline called a *skeleton*. Through the Model Context Protocol (MCP), an agent can [retrieve the original passages][example] it needs without sending the entire source to the model.

[Quickstart](#quickstart) · [Documentation][docs] · [Deployment][deploy] · [Benchmarks][benchmark] · [Changelog][changes]

![A document becomes a searchable outline. The agent selects the scheduler section and retrieves the original passage.][flow]

## Quickstart

Use Git and [uv][uv] to install `gotcontext-server` from source in an isolated Python 3.12 environment.

```bash
git clone https://github.com/oimiragieo/token-saver-5000.git
cd token-saver-5000
uv tool install --python 3.12 .
token-saver-install-mcp --print-config
```

Merge the printed `token-saver` entry into your MCP client’s `mcpServers` configuration, then restart the client. The default embedding model downloads from Hugging Face on first use.

The generated configuration uses `token-saver-mcp`, an alias for `gotcontext-mcp`. Both run over standard input and output. For other setups, see [Python and client configuration][start], [Claude Code][claude] or [Docker][docker].

## Retrieve a source passage

Open the [sample task queue specification][sample] in your client and try this prompt.

> Use Token Saver to ingest `benchmarks/corpus/medium.txt` as `queue`. Read its skeleton, then search for “How often does the scheduler persist state?” Expand the matching section at `RAW` fidelity and quote the answer.

The [source passage][passage] says the scheduler persists its state **every 60 seconds**. The [walkthrough][example] shows the four tool calls and how to verify the answer.

For short inputs, the outline can cost more tokens than the original. The [public benchmark][benchmark] measures the change in word count across four samples. Use your model’s tokenizer to estimate billing impact.

## Documentation

| Task | Guides |
| --- | --- |
| Connect a client or diagnose setup | [Getting started][start] · [Troubleshooting][troubleshoot] |
| Select tools and design a workflow | [Tool profiles][profiles] · [MCP tools][tools] · [Workflows][workflows] |
| Reduce context across calls | [MCP proxy][proxy] · [Prompt caching][cache] · [Token budgets][budgets] |
| Run without an MCP client | [Standalone scripts][skill] · [Python examples][examples] |
| Extend the server | [Architecture][architecture] · [Python API][api] · [MCP routing][routing] |

[Browse all documentation →][docs]

## Deployment

Run one writer per data directory. Set `GOTCONTEXT_DATA_DIR` to a persistent location and [back it up before upgrading][upgrade]. The [Docker image][docker] uses `/data`. [Kubernetes manifests][k8s] are available for cluster deployments.

For remote clients, [MCP over HTTP][http] serves `/mcp`. The separate health and metrics HTTP server is optional. Keep it private.

For [multi-tenant deployments][tenants], isolate each trust group with its own server and data store. Anyone with the bearer token can access all documents on that server. The `workspace_id` and `user_id` fields organize requests within a group.

## Contributing and licensing

Read the [contribution guide][contributing] and [CI workflows][actions] before submitting a change. Use [GitHub Issues][issues] for bugs and follow the [security policy][security] for private reports.

Token Saver 5000 is source-available under the [Business Source License 1.1][license]. Personal use, internal production use, and apps that use compression behind the scenes are free. You can connect an independent MCP client to your own server.

Offering third parties all or a substantial part of the engine’s context compression or selective retrieval as a feature requires a separate agreement for production use, even in a free product. See the [licensing examples][commercial] for hosted services, embedded tools, and independent integrations.

Keep the license and [notices][notices] with redistributed copies. For an installed release, run `python -m pip show -f gotcontext-server` to find the license files that shipped with your version.

[ci-badge]: https://github.com/oimiragieo/token-saver-5000/actions/workflows/ci.yml/badge.svg?branch=main
[ci]: https://github.com/oimiragieo/token-saver-5000/actions/workflows/ci.yml
[build-badge]: https://github.com/oimiragieo/token-saver-5000/actions/workflows/build.yml/badge.svg?branch=main
[build]: https://github.com/oimiragieo/token-saver-5000/actions/workflows/build.yml
[flow]: https://raw.githubusercontent.com/oimiragieo/token-saver-5000/main/docs/assets/context-flow.svg
[uv]: https://docs.astral.sh/uv/getting-started/installation/
[docs]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/README.md
[start]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/getting-started/GETTING_STARTED.md
[example]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/getting-started/GETTING_STARTED.md#retrieve-a-source-passage
[deploy]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/getting-started/GETTING_STARTED.md#configure-the-server
[budgets]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/getting-started/GETTING_STARTED.md#track-usage-and-budgets
[claude]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/guides/CLAUDE_CODE_SETUP.md
[sample]: https://github.com/oimiragieo/token-saver-5000/blob/main/benchmarks/corpus/medium.txt
[passage]: https://github.com/oimiragieo/token-saver-5000/blob/main/benchmarks/corpus/medium.txt#L135-L137
[benchmark]: https://github.com/oimiragieo/token-saver-5000/blob/main/BENCHMARK.md
[troubleshoot]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/guides/TROUBLESHOOTING.md
[profiles]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/reference/MCP_TOOL_COUNTS.md
[tools]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/guides/MCP_TOOLS_GUIDE.md
[workflows]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/guides/WORKFLOW_ORCHESTRATION.md
[proxy]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/reference/PROXY.md
[cache]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/guides/PROMPT_CACHING.md
[skill]: https://github.com/oimiragieo/token-saver-5000/blob/main/skills/token-saver-context-compression/SKILL.md
[examples]: https://github.com/oimiragieo/token-saver-5000/tree/main/examples
[architecture]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/reference/ARCHITECTURE.md
[api]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/reference/API_REFERENCE.md
[routing]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/reference/MCP_ROUTING.md
[upgrade]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/deployment/DEPLOYMENT.md#upgrading
[docker]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/deployment/DOCKER.md
[k8s]: https://github.com/oimiragieo/token-saver-5000/blob/main/deployment/kubernetes/README.md
[http]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/deployment/SECURITY.md#mcp-over-http
[tenants]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/deployment/SAAS_MULTI_TENANT.md
[contributing]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/getting-started/CONTRIBUTING.md
[actions]: https://github.com/oimiragieo/token-saver-5000/blob/main/.github/WORKFLOWS.md
[issues]: https://github.com/oimiragieo/token-saver-5000/issues
[security]: https://github.com/oimiragieo/token-saver-5000/blob/main/docs/deployment/SECURITY.md#reporting-a-vulnerability
[changes]: https://github.com/oimiragieo/token-saver-5000/blob/main/CHANGELOG.md
[license]: https://github.com/oimiragieo/token-saver-5000/blob/main/LICENSE
[notices]: https://github.com/oimiragieo/token-saver-5000/blob/main/NOTICE
[commercial]: https://github.com/oimiragieo/token-saver-5000/blob/main/COMMERCIAL.md
