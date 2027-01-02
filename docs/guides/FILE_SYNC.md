# File synchronization and versions

An ingested document is a copy. When the source file changes, the copy stays as it was. This page explains how to compare a document with its file, update it and read its history. It is for users who ingest files that change during their work.

The [tool guide](MCP_TOOLS_GUIDE.md#file-synchronization-and-versions) lists all parameters.

## Prerequisites

The server can only compare a document when it knows the path of the source file:

- `ingest_directory` records the path of each file.
- `ingest_context` records `file_path` when you pass it. The parameter identifies the source. The server stores the content of `text` and does not read the file during ingestion.

```json
{
  "name": "ingest_context",
  "arguments": {
    "file_id": "notes",
    "text": "...",
    "file_path": "/home/user/project/notes.md"
  }
}
```

The path must be in a [directory that the server may read](../deployment/SECURITY.md#readable-directories). A server that runs on another computer or in a container cannot see your local files. Ingest the changed text again instead.

## Check a document

```json
{"name": "check_file_sync", "arguments": {"file_id": "notes"}}
```

```json
{
  "file_id": "notes",
  "in_sync": false,
  "reason": "File content changed on disk",
  "file_path": "/home/user/project/notes.md",
  "cached_checksum": "...",
  "current_checksum": "..."
}
```

The server compares the modification time first. When it differs, the server compares the checksums of the content, so a file that was only saved again counts as unchanged. A result of `"in_sync": true` with the reason `No source file (text-only document)` means that no path was recorded and nothing was compared.

`read_skeleton` runs the same check. When the file has changed, the result contains the field `staleness_warning`. The skeleton still shows the stored version.

### Read a file again

With `diff_on_reread`, `check_file_sync` also returns the content of the file in the field `reread`. The first call returns the full content, and later calls return only what has changed since the previous call. Set `force_full` to receive the full content again. This state is kept in memory for the last 1,000 documents, separately for each account and session.

## Show the differences

```json
{"name": "diff_cached_file", "arguments": {"file_id": "notes", "context_lines": 3}}
```

The result is a unified diff between the latest stored version and the file:

```diff
--- notes (cached v1)
+++ /home/user/project/notes.md (current on disk)
```

## Update a document

```json
{"name": "refresh_document", "arguments": {"file_id": "notes"}}
```

The server reads the file, replaces the document and adds a version to the history. Embeddings are calculated again for the whole document, so a large file takes as long as the first ingestion. The identifiers of nodes can change. Read the skeleton again afterward.

To update a document from text instead of a file, call `ingest_context` again with the same `file_id`. Pass `file_path` again as well. `diff_reingest` is faster for small changes, but the version that it stores has no path. `diff_cached_file` then reports a missing source file until the document is refreshed or ingested again.

## Read the history

```json
{"name": "get_version_history", "arguments": {"doc_id": "notes"}}
```

The result lists the versions with their number, time, checksum, path and token counts. This tool uses the parameter name `doc_id` instead of `file_id`.

Every ingestion and every refresh adds a version, also when the content is unchanged. The server keeps the last 10 versions of each document in `versions/` in the data directory. Each version contains the complete text.

## Limits

- Only text files in UTF-8 are supported.
- There is no tool that restores an older version. Keep source files in a version control system.
- Files are not watched. The server compares them only when a tool asks for it.
- Paths are recorded for up to 1,000 documents. When there are more, the record of the document that was ingested first is removed.
- Documents with [scope fields](MCP_TOOLS_GUIDE.md#scope-fields) need the same fields in each of these calls.

## Problems

| Message | Cause and solution |
| --- | --- |
| `Document not registered (no metadata)` | The document does not exist in this scope, or its record was removed. Check `file_id` and the scope fields, or ingest the document again |
| `No source file (text-only document)` | The document was ingested without `file_path`. Ingest it again with the path |
| `Source file deleted` | The file was moved or removed. Ingest it from the new location |
| `No source file path` | The latest version was stored by `diff_reingest`. Call `refresh_document` |
| `Invalid source file path` | The directory is not readable for the server. Check `GOTCONTEXT_ALLOWED_DIRS` |
