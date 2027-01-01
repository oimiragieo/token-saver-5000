Search the ingested documents.

1. Call `mcp__token-saver__search_semantic` with the question as `query` and `top_k` 5. To search one document, also pass its `file_id` from `mcp__token-saver__list_documents`.
2. List the results in order with the node ID, the document and a short preview.
3. Before you answer a question from the results, read the matching sections with `mcp__token-saver__modulate_region` at `fidelity_level` `RAW`.

If nothing relevant is found, say so.

Query: $ARGUMENTS
