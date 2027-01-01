# Prompt caching

This page explains how to arrange prompts so that a model provider can reuse the processed beginning of a prompt, and how to measure whether it does. It is for developers who build applications or agents that call a provider's API. The caching tools need the `full` tool profile.

Prompt caching is a function of the model provider. The server helps you to arrange and check prompts. It does not send requests to a provider.

## How prompt caching works

A provider stores the result of processing the beginning of a prompt. A later request that starts with exactly the same content reuses the result at a lower price. One changed character ends the reuse at that position. Therefore, place content that does not change first and content that changes last.

Providers differ in the minimum length, the lifetime and the price. `advise_cache_strategy` and `optimize_for_model` return the values that the server uses for a model. They are stored in the release and can be outdated. The [documentation of the provider](PROVIDER_CACHE_COMPATIBILITY.md#provider-documentation) is authoritative.

## Order of a prompt

`render_prompt_template` and `audit_prompt_cacheability` use this order:

| Position | Section | Changes |
| --- | --- | --- |
| 1 | `tool_definitions` | With a release of your application |
| 2 | `system_instructions` | Rarely |
| 3 | `rag_context` | With each document. Skeletons belong here |
| 4 | `few_shot_examples` | Rarely |
| 5 | `chat_history` | Grows with each turn |
| 6 | `metadata` | With each request, for example time or request identifier |
| 7 | `user_query` | With each request |

Do not put a date, a random identifier or a user name in the first four sections.

## Use tool results in a cached prefix

| Tool | Recommendation |
| --- | --- |
| `read_skeleton` | Without a query, the skeleton of an unchanged document stays the same. With a query, the selection of nodes depends on the query. Set `cache_stable_prefix` to also receive a skeleton that does not depend on it, and place that text in the cached part |
| `afm_build_context` | The selection of messages depends on the current query and the budget. Place the result after the cached part |
| `ace_get_playbook`, `ace_generate` | The results contain no timestamps. They change when the playbook changes |

A new ingestion, a changed compression ratio or a new server release can change a skeleton. Store the text that you sent if you need to reproduce a request.

## Measure the reuse

1. Create a template with `create_prompt_template` and render it:

   ```json
   {
     "name": "render_prompt_template",
     "arguments": {
       "name": "review",
       "variables": {"question": "How often is state saved?"},
       "rag_context": "=== SEMANTIC SKELETON: queue === ..."
     }
   }
   ```

   The result contains `prompt_id`, the sections in the recommended order, and `cacheable_prefix`.

2. Send the sections to the provider.

3. Pass the response to `capture_cache_telemetry`:

   ```json
   {
     "name": "capture_cache_telemetry",
     "arguments": {
       "model": "gpt-5.4",
       "prompt_id": "prompt-cache-1d7c5c81a7264488810bc544b71d00f0",
       "session_id": "review-42",
       "expected_cache_hit": true,
       "api_response": {
         "usage": {
           "prompt_tokens": 5000,
           "completion_tokens": 100,
           "prompt_tokens_details": {"cached_tokens": 4096}
         }
       }
     }
   }
   ```

   `telemetry.cache_hit_detected` and `telemetry.cache_hit_ratio` show the reuse. When you pass both `prompt_id` and `session_id`, `telemetry.session_metrics` shows the values for the session.

4. When the reuse is lower than expected, call `diagnose_cache_miss` and pass the prefix that your application sent in `actual_rendered_prefix`. The result compares it with the rendered prefix and names the probable cause.

The first request normally reports no reuse, because it creates the cache. Repeated creation of a cache for the same prefix, without reads, shows that the prefix changes or that the cache expires between requests.

Prompt identifiers and telemetry are kept in memory and are lost when the server stops.

## Find changes in the prefix

`audit_prompt_cacheability` checks a list of sections before you send them. It reports sections in the wrong order, and dates or identifiers in the stable part.

Common causes of an unexpected miss are:

- a time, date or request identifier in the system instructions
- tool definitions in a different order
- a framework or client that adds its own content before your prompt
- a changed model, or a prompt shorter than the minimum length
- more time between two requests than the lifetime of the cache

## Related pages

- [Provider and client compatibility](PROVIDER_CACHE_COMPATIBILITY.md)
- [Tools for prompt templates and provider caching](MCP_TOOLS_GUIDE.md)
