Estimate the token count of a file without reading its content.

1. Call `mcp__token-saver__should_compress` with the path as `file_path`.
2. Report `estimated_tokens`, `recommendation` and `reason` from the result.
3. Suggest the next step:
   - `SKIP` or `DIRECT_READ`: read the file directly.
   - `COMPRESS`: use `/compress` with the path.
   - `CONVERT_THEN_COMPRESS`: convert the file to text with the tool named in `conversion_tool`, then use `/compress`.

If the server refuses access to the path, report the directories that it allows.

The count is an estimate from the file size. Do not present it as an exact value.

File: $ARGUMENTS
