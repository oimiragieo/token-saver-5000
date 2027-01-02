# Claude Code hooks

This page shows hooks that use the server from Claude Code without a prompt. It is for developers who have [connected Claude Code](CLAUDE_CODE_SETUP.md) to the server with the key `token-saver` and the `full` tool profile.

Hooks belong in the `hooks` object of `.claude/settings.json` in the project, or of `~/.claude/settings.json` for one user. The [Claude Code hook reference](https://code.claude.com/docs/en/hooks) describes the format, the events and the input of each event. Hooks of the type `mcp_tool` call a tool of a connected MCP server. Update Claude Code if your version does not accept this type.

## Save decisions from a session

These hooks collect decisions, lessons and problems from the answers of the assistant, and write them to Markdown files when the session ends:

```json
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "mcp_tool",
            "server": "token-saver",
            "tool": "ingest_transcript",
            "input": {
              "text": "${last_assistant_message}",
              "source": "claude-code",
              "workspace_id": "my-project"
            }
          }
        ]
      }
    ],
    "SessionEnd": [
      {
        "hooks": [
          {
            "type": "mcp_tool",
            "server": "token-saver",
            "tool": "compile_knowledge",
            "input": {
              "workspace_id": "my-project",
              "write_files": true,
              "output_dir": "knowledge/${session_id}"
            },
            "timeout": 10
          }
        ]
      }
    ]
  }
}
```

1. After each answer, `ingest_transcript` finds sentences that state a decision, a lesson or a problem, and stores them as memories. An answer without such sentences adds nothing. Text rules select the sentences, without a language model. Review the result before you rely on it.
2. At the end of the session, `compile_knowledge` writes one article for each category, and an `index.md`, to the `knowledge` directory of the project. The directory must be [readable for the server](../deployment/SECURITY.md#readable-directories).

Memories are kept in memory and are lost when the server stops, usually at the end of the session. A directory for each session therefore prevents a later session from replacing the files of an earlier one.

The articles can contain confidential information from the conversation. Add the directory to `.gitignore` unless you want to share it.

## Mention the size of large files

This hook runs a local script before Claude Code reads a file. For large files, it adds the size and a reference to the tools. It does not change or block the call.

Save the script as `.claude/hooks/large_file.py`:

```python
"""Tell Claude Code about the size of a file before it reads the file."""

import json
import os
import sys

LIMIT_BYTES = 40_000

event = json.load(sys.stdin)
path = event.get("tool_input", {}).get("file_path", "")
size = os.path.getsize(path) if os.path.isfile(path) else 0
if size > LIMIT_BYTES:
    text = (
        f"{path} has {size} bytes. The token-saver tools should_compress and "
        "ingest_context can return an outline of large text files."
    )
    output = {"hookEventName": "PreToolUse", "additionalContext": text}
    print(json.dumps({"hookSpecificOutput": output}))
```

Register it:

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Read",
        "hooks": [
          {
            "type": "command",
            "command": "python \"$CLAUDE_PROJECT_DIR/.claude/hooks/large_file.py\""
          }
        ]
      }
    ]
  }
}
```

## Use the collected memories

During the session, these tools work with the memories. Pass the same `workspace_id` as in the hooks.

| Tool | Purpose |
| --- | --- |
| `search_memory` | Finds memories by shared words |
| `search_memory_index` | Finds compiled articles by title or index entry |
| `get_knowledge_index` | Returns the index without writing files |
| `lint_knowledge` | Reports old, similar and contradictory memories |
| `add_memory` | Stores one memory |

The [tools reference](MCP_TOOLS_GUIDE.md) describes the parameters.

## Limits

- A hook that calls a tool needs a running server. At the start of a session, the server is not yet connected, so an `mcp_tool` hook for `SessionStart` does not run.
- The server has no command that calls a single tool from a shell or a scheduler. Use an MCP client for that purpose.
- Hooks for `SessionEnd` have a short time limit. The `timeout` value in the example extends it.
