# MCP proxy

The proxy runs between an MCP client and another MCP server. It shortens the results of that server and can reduce the size of its tool list. Use it when you cannot change the other server and its results or tool schemas use too much of the context window.

The proxy supports servers that use standard input and output. It forwards tools only. Prompts, resources and other functions of the upstream server are not available through the proxy.

## Use the proxy

[Install the server](../getting-started/GETTING_STARTED.md#install-from-source), which also installs the proxy. Put the command of the upstream server after the command of the proxy:

```json
{
  "mcpServers": {
    "github": {
      "command": "gotcontext-proxy",
      "args": ["--env", "GITHUB_TOKEN", "--", "github-mcp-server", "stdio"],
      "env": {"GITHUB_TOKEN": "<token>"}
    }
  }
}
```

The separator `--` makes clear which options belong to the proxy. A `--` after arguments of the upstream command, as in `npm exec my-server -- --stdio`, is passed on to that command. `token-saver-proxy` is another name for the same command.

To check a configuration without starting the upstream server, add `--dry-run`:

```bash
gotcontext-proxy --dry-run -- gotcontext-mcp
```

## Options

| Option | Default | Description |
| --- | --- | --- |
| `--upstream-cwd <directory>` | Directory of the proxy | Working directory of the upstream server |
| `--env <NAME>` or `--env <NAME>=<value>` |  | Environment variable for the upstream server. Can be repeated. With the name only, the proxy copies the value from its own environment, which keeps a secret out of the process list |
| `--timeout <seconds>` | `300` | Maximum time to wait for an upstream response. `0` removes the limit |
| `--blocklist <names>` |  | Comma-separated tools to refuse. Has precedence over all other options |
| `--allowlist <names>` |  | Comma-separated tools to allow. Every other tool is refused |
| `--refiner-ratio <number>` | `1.0` | Share of words to keep in prose, above 0 and at most 1. See [results](#results) |
| `--no-meta-tokens` |  | Disables the phrase dictionary |
| `--schema-level <level>` |  | See [tool list](#tool-list) |
| `--schema-compression` |  | The same as `--schema-level L2_LAZY` |
| `--max-schema-tokens <number>` | `4000` | Maximum size of the complete tool schemas in the modes that select tools |
| `--pin-tools <names>` |  | Comma-separated tools whose complete schema always stays in the list |
| `--provider <name>` | `unknown` | Label for the savings summary. It does not change the results |
| `--verbose` |  | Writes the savings of each call to standard error |
| `--dry-run` |  | Prints the configuration and exits |

The upstream server receives only basic variables such as `PATH`, `HOME` and `USER`, and the variables that you name with `--env`.

## Results

By default, the proxy changes only the representation of a result. No information is lost:

- In JSON, whitespace without meaning is removed. Numbers and strings keep their spelling.
- In other text, repeated phrases are replaced by markers such as `§1`. A list at the beginning of the result explains the markers. Use `--no-meta-tokens` if the model or a program has problems with this form.

A result that would not need fewer tokens stays as it is. The proxy counts the tokens with `tiktoken`, which downloads its encoding at the first use and stores it. If this is not possible, the proxy estimates the count from the number of characters.

With a `--refiner-ratio` below `1.0`, the proxy also removes filler words such as "the" and "was" from prose. **This can change the meaning of a text.** Code, tables and indented lines are not changed, and file paths, error codes and symbols are kept.

These results are never changed:

- errors
- results with `structuredContent`
- images and other content that is not text
- text of fewer than 100 characters
- results of tools that read files: `read`, `read_file`, `view`, `open`, `cat`, `show` and `contents`
- results that would not become shorter

## Tool list

Without `--schema-level`, the client receives the complete schemas of all tools.

| Level | Content of the tool list |
| --- | --- |
| `L0_LOSSLESS` | All tools, with a compact form of the schemas |
| `L1_SUMMARY` | All tools, with shortened descriptions and schemas |
| `L2_LAZY` | Three tools: `search_tools`, `get_tool_schema` and `invoke_tool`. The model searches for a tool and then calls it |
| `L3_ADAPTIVE_PINNED` | Complete schemas of pinned and selected tools within `--max-schema-tokens`, and the three tools of `L2_LAZY` for the others |
| `DUAL_PATH_ROUTER` | Pinned tools, and the tool `internal_router` for the others |

Tools for shell, file and search operations, for example `bash`, `read_file`, `edit_file` and `grep`, are always pinned.

Modes that select tools save the most tokens when a server has many tools. They add a step before the first use of a tool.

## Restrict tools

`--blocklist` and `--allowlist` apply to every tool, including pinned tools, and to calls through `invoke_tool` and `internal_router`. Names are compared without case. A prefix before `:`, `.` or `/` is ignored, so `bash` also matches `local:bash`.

The proxy checks the arguments of a call against the schema of the tool before it forwards the call. It does not evaluate the regular expressions in `pattern` and `patternProperties`. The upstream server checks them.

The former names `--blacklist` and `--whitelist` still work.

These lists reduce what a model can call. They do not replace the access control of the upstream server.

## Savings

When the client disconnects, the proxy writes a summary to standard error with the number of calls, the estimated tokens saved and the values for each tool. The summary covers only this session. Tokens are counted with the encoding `cl100k_base`, so the numbers are estimates for models that use another one. For the values of all sessions, use [`gotcontext-stats`](TOKEN_ECONOMY.md#reports-for-several-sessions).

## Problems

If the upstream server stops, every call returns an error that says so. Reconnect the proxy in the client to start the upstream server again.

## Use the proxy in Python

[`ProxyServer` and `ProxyConfig`](../../src/proxy/proxy_server.py) contain the processing without input and output, so you can test a configuration without an upstream server. The defaults are the same as those of the command, except `preserve_identifiers`: set it to `True` when you set `refiner_ratio` below `1.0`.

## Related pages

- [Filter rules for command output](../guides/FILTER_RULES_DSL.md)
- [Token use and budgets](TOKEN_ECONOMY.md)
