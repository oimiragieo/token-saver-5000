# Token use, savings and budgets

This page explains how the server counts tokens, estimates savings and compares usage with budgets. It is for people who evaluate the benefit of compression or who want to observe the token use of agents. The tools need the `full` profile.

All values are estimates from the local token counter and from prices that are stored in the release. Do not use them for invoices.

## What is counted

| Operation | Effect on the savings |
| --- | --- |
| `ingest_context`, `batch_ingest_documents`, `ingest_directory`, `read_skeleton`, `filter_cli_output` | Adds the difference between the original and the shorter text |
| `modulate_region`, `get_original_output` | Subtracts the tokens of the original text that is read again |

`ingest_context` and `read_skeleton` both record the same document. Reading a skeleton several times therefore increases the reported savings each time. The values describe how many tokens the operations avoided in comparison with the complete text. They do not prove that the complete text would otherwise have been sent to a model.

An operation that makes a text longer counts as a loss. The total can become negative for this reason, or when original text is read again. `modulate_region` has no `session_id` parameter, so its subtraction always belongs to the session `default`.

## Reports in a session

| Tool | Result |
| --- | --- |
| `get_savings_report` | Tokens, ratios and estimated cost of the session, for each tool |
| `get_savings_inline` | One line with the same totals |
| `discover_savings` | Files or texts that would benefit most from compression |
| `calculate_roi` | Monthly estimate from numbers that you supply |

Pass the same `session_id` to the tools whose use you want to compare.

When the recorded operations of a session cover at least 24 hours, `get_savings_report` also extrapolates the savings to 30 days and compares them with the price of the hosted product. The extrapolation assumes that the use stays the same.

## Reports for several sessions

The command `gotcontext-stats` reads the session journals in the data directory. `token-saver-stats` is another name for it.

```bash
gotcontext-stats --by-tool
gotcontext-stats --days 30 --json
```

| Option | Description |
| --- | --- |
| `--daily` | Values for each day |
| `--weekly` | Only the last seven days |
| `--days <number>` | Only the last days |
| `--by-tool` | Values for each tool |
| `--cost` | Estimated cost |
| `--model <name>` | Model whose price is used for the estimated cost of all operations. The default is `claude-sonnet-4-6` |
| `--json`, `--csv` | Output for other programs |
| `--storage-dir <directory>` | Another directory with session journals |

Set `GOTCONTEXT_DATA_DIR` to the same value as for the server.

## Budgets

`check_budget` adds tokens to counters and compares them with limits for a session, a day and a month. The [getting started guide](../getting-started/GETTING_STARTED.md#track-usage-and-budgets) contains an example and explains the scope and the reset of the counters.

| Setting | Limit |
| --- | --- |
| `TOKEN_BUDGET_SESSION` | Tokens for each session |
| `TOKEN_BUDGET_DAILY` | Tokens for each UTC day |
| `TOKEN_BUDGET_MONTHLY` | Tokens for each UTC month |

The value `0` means no limit and is the default. The result contains an alert level: `info` from 50%, `warning` from 75% and `critical` from 90% of a limit.

A budget only reports. The server does not refuse a call when a limit is exceeded, and it counts only what the client passes in `record_tokens`. Enforce limits in your application or at the provider.

## Team data

`export_team_data` converts usage figures that you supply into JSON, CSV or Prometheus text. It does not collect figures from other servers.

## Prices

The prices are in [`pricing.py`](../../src/cli_benchmark/pricing.py). For a model that is not listed, the server uses 3 USD for one million input tokens. The prices can be outdated. Check the current prices of your provider.

## Related pages

- [Tools reference](../guides/MCP_TOOLS_GUIDE.md)
- [Prompt caching](../guides/PROMPT_CACHING.md)
- [Monitoring](../deployment/DEPLOYMENT.md#monitoring)
