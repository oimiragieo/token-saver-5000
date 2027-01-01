# Provider and client compatibility for prompt caching

This page lists the provider APIs and clients whose cache data the server can read, the fields that prove the reuse of a prompt, and the parts that depend on the client. Read [Prompt caching](PROMPT_CACHING.md) first for the order of a prompt and the procedure.

Two components decide whether caching works:

- The **provider** defines which prompts are eligible, how long a cache lives and which fields report a hit.
- The **client**, for example a command-line agent, assembles the final prompt. It can add instructions, change the order of tools or shorten the history, and thereby change the prefix.

## Compatibility

The identifier in the second column is the value of `harness` for `assess_cache_compatibility`.

| Surface | Identifier | Field that reports reuse | What can hide or change the result |
| --- | --- | --- | --- |
| Anthropic API | `anthropic_api` | `cache_read_input_tokens`. `cache_creation_input_tokens` reports new cache entries | Frameworks can change tools, system instructions or messages before the request |
| Claude Code | `claude_code` | The same fields, when usage data or logs are available | Project instructions and the growing conversation change the prefix |
| OpenAI API | `openai_api` | `usage.prompt_tokens_details.cached_tokens` | A different order of tools or additional metadata |
| Codex CLI | `codex_cli` | `cached_tokens`, when usage data is available | Resumed threads, shortened history and a change of the model |
| Gemini API | `gemini_api` | `cachedContentTokenCount` or `usage_metadata.cached_content_token_count` | The authentication mode and the assembly of the prompt |
| Gemini CLI | `gemini_cli` | `/stats` or exported counters such as `cachedTokens` | The assembly of the prompt and the authentication mode |

The server needs the usage data. It cannot read the traffic between a client and its provider. When a client shows no usage data, `assess_cache_compatibility` reports the support as conditional:

```json
{
  "name": "assess_cache_compatibility",
  "arguments": {
    "model": "claude-sonnet-4.6",
    "harness": "claude_code",
    "raw_usage_available": false
  }
}
```

## Recommended checks

1. Read the current caching documentation of the provider.
2. Find out how the client exposes usage data, and capture one real response.
3. Pass it to `capture_cache_telemetry`. An unknown model returns an error. `get_provider_profile` shows whether the server knows the model.
4. Repeat the same request within the lifetime of the cache, and compare the cached tokens.
5. Observe the ratio for complete sessions. One successful request does not show that later requests reuse the prefix.

## Prices

`get_provider_profile`, `estimate_model_cost` and `capture_cache_telemetry` use prices that are stored in the release. Use them for comparisons and not for invoices. Check the current prices of your provider.

## Provider documentation

- [Anthropic: prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- [OpenAI: prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching/)
- [OpenAI: Codex CLI reference](https://developers.openai.com/codex/cli/reference)
- [Gemini: context caching](https://ai.google.dev/gemini-api/docs/caching)
- [Gemini CLI: token caching](https://geminicli.com/docs/cli/token-caching/)
