# Claude Code command templates

These Markdown files add slash commands that call Token Saver tools. [Connect Claude Code](../docs/guides/CLAUDE_CODE_SETUP.md) to the server first. The commands assume the server key `token-saver` and the `full` tool profile, which are the defaults.

## Install

Copy the files into the `.claude/commands` directory of your project:

```bash
mkdir -p .claude/commands
cp /path/to/token-saver-5000/templates/claude-commands/*.md .claude/commands/
```

## Commands

| Command | Action | Example |
| --- | --- | --- |
| [`/check-size`](claude-commands/check-size.md) | Estimates the token count of a file without reading it into the conversation | `/check-size docs/specification.md` |
| [`/compress`](claude-commands/compress.md) | Ingests a document and shows its outline | `/compress docs/specification.md` |
| [`/search-docs`](claude-commands/search-docs.md) | Searches the ingested documents | `/search-docs token expiry` |
| [`/expand`](claude-commands/expand.md) | Shows the original text of a section | `/expand specification_n3` |
| [`/analyze`](claude-commands/analyze.md) | Ingests a document and writes a summary with sources | `/analyze docs/specification.md` |
| [`/remember`](claude-commands/remember.md) | Adds a statement to the dialogue memory | `/remember I have a peanut allergy` |
| [`/token-stats`](claude-commands/token-stats.md) | Shows compression and resource statistics | `/token-stats` |

## Project instructions

To have Claude Code use the tools without a command, add a section such as this one to the `CLAUDE.md` file of your project:

```markdown
## Large documents
- Call `mcp__token-saver__should_compress` with the path before you read a large file.
- If it recommends compression, pass the text and a short `file_id` to `mcp__token-saver__ingest_context`.
- Find passages with `mcp__token-saver__search_semantic` and read them with
  `mcp__token-saver__modulate_region` at `RAW` fidelity before you quote them.
```
