# Workflows

This page shows sequences of tools for common tasks. It is for developers who write instructions for agents or call the tools from an application. The [tools reference](MCP_TOOLS_GUIDE.md) describes the parameters.

The first workflow needs only the tools of the `core_stable` profile, except for `should_compress` and `advise_context`. The other workflows need the `full` profile.

## Read a large document

1. `should_compress` estimates from the file size whether compression is useful.
2. `ingest_context` stores the text under a `file_id`.
3. `read_skeleton` returns the outline.
4. `search_semantic` finds the sections for a question.
5. `modulate_region` returns these sections. Use `RAW` for the original text.
6. `advise_context` optionally analyzes the stored documents and recommends which of them to shorten or remove from the context.

## Answer a question that must be correct

1. `ingest_context` stores the source.
2. `read_skeleton` with `query` returns an outline for the question.
3. `search_semantic` with `evidence_aware` reports whether matching sections exist.
4. `modulate_region` at `RAW` returns the original text of the sections. Base the answer on this text, not on the outline.
5. `check_blind_spots` lists similar sections that were not read.

The checks compare similarity. They can miss errors, so a person must review important answers. See [similarity checks](MCP_TOOLS_GUIDE.md#similarity-checks).

## Hand over work

1. `create_handoff_bundle` stores the outline of a document and, with `query`, the matching sections. Use `metadata` for decisions and open questions.
2. The other agent calls `replay_handoff_bundle` with the `bundle_id` and receives the same content.

The bundle is kept in the memory of the server, so both agents must use the same server process.

## Use memories and prompt templates

1. `add_memory` stores facts or preferences of a user or a team.
2. `search_memory` or `get_user_profile` returns them when a prompt is created.
3. `create_prompt_template` and `update_prompt_template` store versions of a prompt.
4. `deploy_prompt_version` assigns a label to the version in use.
5. `render_prompt_template` creates the prompt in an order that suits [prompt caching](PROMPT_CACHING.md).

Memories and templates are [kept in memory](MCP_TOOLS_GUIDE.md#data-that-is-kept-in-memory) and are lost when the server stops.

## Follow changing sources

For files that the server can read:

1. `ingest_directory` ingests the files of a directory.
2. `check_file_sync` reports whether an ingested file has changed.
3. `diff_cached_file` shows the changes.
4. `refresh_document` ingests the new content.
5. `get_version_history` lists the stored versions.

See [File synchronization](FILE_SYNC.md).

For content that another program exports from a website, GitHub, S3 or Slack, pass it to `create_connector_feed` and then call `sync_connector_feed`. The server does not connect to these services. See [Connector feeds](MCP_TOOLS_GUIDE.md#connector-feeds).

## Separate projects and users

Add `workspace_id` to each call, and `user_id`, `agent_id` or `session_id` when you need a finer separation. Use the same values for all calls that belong together. Different values refer to different documents.

These fields organize data. They do not protect it, because the caller chooses them. See [multi-tenant deployment](../deployment/SAAS_MULTI_TENANT.md) for isolation between customers.
