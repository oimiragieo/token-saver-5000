# Use the server with Claude Code

This page explains how to connect Claude Code to the server and how to make it use the tools. It is for developers who have [installed the server](../getting-started/GETTING_STARTED.md#install-from-source).

## Connect the server

1. Open a terminal in the directory of your project.

2. Write the configuration:

   | Use | Command |
   | --- | --- |
   | Only on this computer | `gotcontext-setup --project` |
   | Shared with a team | `gotcontext-setup --portable-project` |

   Both commands write the entry `token-saver` to `.mcp.json` in the project and keep other entries. The first command writes absolute paths. Do not commit them. The second command writes only the name `token-saver-mcp`, so the server must be on the `PATH` of each computer that uses the file.

3. Restart Claude Code. Approve the server when Claude Code asks for permission to use the project configuration.

4. Check the connection:

   ```bash
   claude mcp list
   ```

5. Try the [sample document](../getting-started/GETTING_STARTED.md#retrieve-a-source-passage).

To see the entry without writing a file, run `token-saver-install-mcp --project-config --print-config`. Use `--portable-project-config` for the shared form. To remove the entry, run `gotcontext-setup --uninstall --project`.

### Settings

Add an `env` object to the entry for the settings of the server:

```json
{
  "mcpServers": {
    "token-saver": {
      "command": "token-saver-mcp",
      "args": [],
      "env": {
        "GOTCONTEXT_DATA_DIR": "/var/lib/gotcontext/my-project",
        "MCP_TOOL_PROFILE": "core_stable"
      }
    }
  }
}
```

When you run the setup command again, it keeps these settings.

| Setting | Use |
| --- | --- |
| `GOTCONTEXT_DATA_DIR` | Directory for documents and indexes. Use a different directory for each server process |
| `MCP_TOOL_PROFILE` | `full` offers all tools and is the default. `core_stable` offers the seven document tools, which use less of the context window |
| `GOTCONTEXT_ALLOWED_DIRS` | Directories that the tools may read. See [readable directories](../deployment/SECURITY.md#readable-directories) |

[Configure the server](../getting-started/GETTING_STARTED.md#configure-the-server) lists the other settings.

## Project instructions

Claude Code sees the descriptions of all tools. To make it use them consistently, add instructions to the `CLAUDE.md` file of the project:

```markdown
## Large documents
- Call `mcp__token-saver__should_compress` with the path before you read a large file.
- If it recommends compression, pass the text and a short `file_id` to
  `mcp__token-saver__ingest_context`.
- Find passages with `mcp__token-saver__search_semantic` and read them with
  `mcp__token-saver__modulate_region` at `RAW` fidelity before you quote them.
- When the file has changed, ingest it again.
```

`should_compress` needs the `full` profile. Without it, remove the first line.

`should_compress` estimates the token count from the size of the file. Its `recommendation` is one of these values:

| Value | Meaning |
| --- | --- |
| `SKIP` | Fewer than 100 tokens. Compression has no benefit |
| `DIRECT_READ` | Between 100 and 500 tokens. Read the file |
| `COMPRESS` | More than 500 tokens. Ingest the text |
| `CONVERT_THEN_COMPRESS` | The file is binary, for example PDF or DOCX. Convert it to text with another program first |

Short documents can become longer through compression. The benefit starts at approximately 1,000 tokens.

## Commands and hooks

- [Slash commands](../../templates/README.md): files for `/check-size`, `/compress`, `/search-docs`, `/expand`, `/analyze`, `/remember` and `/token-stats`. Copy them to `.claude/commands` in your project.
- [Hooks](HOOK_RECIPES.md): calls that run automatically, for example at the end of a session.

## Example

The following sequence answers a question about a large specification:

1. `should_compress` with `file_path` returns `COMPRESS`.
2. `ingest_context` with the text and `file_id` `spec` stores the document. The result contains the number of tokens before and after compression.
3. `search_semantic` with the question returns matching sections, each with a node identifier such as `spec_n5`.
4. `modulate_region` with `node_ids` `["spec_n5"]` and `fidelity_level` `RAW` returns the original text of the section.
5. `check_blind_spots` with the answer in `ai_response` and the sections that were read in `retrieved_nodes` lists important sections that the answer does not use.

The levels of `fidelity_level` are `ABSTRACT`, `OUTLINE`, `STRUCTURE`, `DETAILED` and `RAW`. See [fidelity](HOW_IT_WORKS.md) for the differences and the [tools reference](MCP_TOOLS_GUIDE.md) for all parameters.

## Troubleshooting

| Problem | Action |
| --- | --- |
| The server is not in the list | Run `claude mcp list` in the directory that contains `.mcp.json`. Entries in `.claude/.mcp.json`, which earlier releases wrote, are not read. Run the setup command again |
| The connection fails | Run `token-saver-install-mcp --doctor --human` in the project. Start `token-saver-mcp` in a terminal. It must wait for input without an error. Stop it with Ctrl+C |
| The first call takes long | The server downloads and loads the embedding model. Later calls are faster |
| `Access denied` for a path | The file is outside the [readable directories](../deployment/SECURITY.md#readable-directories) |

See [Troubleshooting](TROUBLESHOOTING.md) for other problems.
