Show compression, dialogue memory and resource statistics.

1. Call `mcp__token-saver__list_documents`.
2. Call `mcp__token-saver__get_stats` with the `file_id` of each document for its token counts and compression ratio.
3. Call `mcp__token-saver__afm_get_stats` for the dialogue memory.
4. Call `mcp__token-saver__check_resource_health` for storage, memory and document limits.

Report only values that the tools returned:

| Document | Original tokens | Outline tokens | Ratio |
| --- | ---: | ---: | ---: |

Then list the dialogue message counts by importance, the resource usage with its limits, and any warnings from the health check.
