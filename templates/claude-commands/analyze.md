Analyze a document and report the findings with their sources.

1. Call `mcp__token-saver__ingest_context` with the document text and a short `file_id`. If the argument is a path, read the file first and also pass it as `file_path`.
2. Call `mcp__token-saver__read_skeleton` with the `file_id` and identify the main topics.
3. For each topic, call `mcp__token-saver__search_semantic` with the `file_id`. Look for claims, evidence, conclusions and recommendations.
4. Call `mcp__token-saver__modulate_region` with the `node_ids` you rely on and `fidelity_level` `RAW`.
5. Draft the report, then call `mcp__token-saver__check_blind_spots` with the draft as `ai_response`, the `file_id` and the expanded nodes as `retrieved_nodes`. Read the sections it names and correct the draft if needed.

Report:
- A summary of one or two sentences
- The key findings, each with its node ID
- Open questions and sections you did not read
- The token counts that the tools returned

Document: $ARGUMENTS
