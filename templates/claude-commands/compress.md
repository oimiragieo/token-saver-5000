Ingest a document and show its outline.

1. Call `mcp__token-saver__ingest_context` with the document as `text` and a short, descriptive `file_id`. If the argument is a path, read the file first and also pass it as `file_path`. If it is an HTTPS URL, pass it as `file_url` instead of `text`. Leave `file_path` out if the server refuses access to the path.
2. Call `mcp__token-saver__read_skeleton` with the `file_id` and show the outline.
3. Report the original token count, the outline token count and the compression ratio that the tools returned. If the outline is longer than the original, say so.

Mention that `/search-docs` finds passages and `/expand` shows the original text of a section.

Document: $ARGUMENTS
