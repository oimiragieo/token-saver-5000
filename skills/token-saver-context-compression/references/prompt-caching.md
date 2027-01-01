# Prompt caching

Use this guide when the user sends the same context in several requests and wants to reduce the cost of these requests.

A model provider can reuse the processed beginning of a prompt when a later request starts with exactly the same content. Content that changes must therefore be at the end.

## Order of a prompt

1. tool definitions
2. system instructions
3. compressed context
4. examples
5. conversation history
6. metadata, for example time and request identifier
7. current question

## Rules

- Compress the context once and reuse the same text. Compression for a different question can produce a different text.
- Do not put a date, a random identifier or a user name in the first four sections.
- Keep the order of tools and JSON keys the same in every request.

## Check the reuse

Read the field for cached tokens in the response of the provider:

| Provider | Field |
| --- | --- |
| Anthropic | `cache_read_input_tokens` |
| OpenAI | `usage.prompt_tokens_details.cached_tokens` |
| Gemini | `cachedContentTokenCount` |

The value is zero for the first request. If it stays zero, compare the beginning of two requests and check the minimum length for caching in the documentation of the provider.

## More functions

The MCP server of this repository can check the order of a prompt, read the usage data of a response and explain a missed cache. See [Prompt caching](../../../docs/guides/PROMPT_CACHING.md) and [Provider and client compatibility](../../../docs/guides/PROVIDER_CACHE_COMPATIBILITY.md).
