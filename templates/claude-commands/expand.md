Show the original text of a section.

1. Take the node IDs from the argument. They have the form `<file_id>_n<number>`.
2. Call `mcp__token-saver__modulate_region` with `node_ids` and `fidelity_level` `RAW`. Use `OUTLINE` or `DETAILED` instead if a summary was requested.
3. Show the returned text without changes.

If the argument contains no node ID, call `mcp__token-saver__list_documents` and ask which document to search.

Section: $ARGUMENTS
