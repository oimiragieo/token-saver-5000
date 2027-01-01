# Compression scripts and the standalone skill

This page describes two ways to compress text from the command line without an MCP client, and how to redistribute the skill. It is for developers of scripts and agent skills.

| Variant | Location | Method | Requirements |
| --- | --- | --- | --- |
| Standalone skill | [`skills/token-saver-context-compression/`](../../skills/token-saver-context-compression/SKILL.md) | Compares words. It does not use an embedding model | Python 3.10 or later |
| Engine scripts | [`scripts/skills/`](../../scripts/skills/) | Uses the compression engine of the server with embeddings | A source checkout with the [development environment](../getting-started/GETTING_STARTED.md#python-environment-for-development) |

Both variants have scripts with the same names but different options and results. Use the engine scripts when texts use different words for the same subject.

## Use the engine scripts

1. Measure the text:

   ```bash
   python scripts/skills/profile_tokens.py --file path/to/context.txt
   ```

2. Compress it for a question:

   ```bash
   python scripts/skills/compress_context.py --file path/to/context.txt --mode evidence_aware --query "your question"
   ```

3. Check whether the text contains sections that match the question:

   ```bash
   python scripts/skills/validate_evidence.py --file path/to/context.txt --query "your question"
   ```

`run_skill_workflow.py` runs the three steps together. With `--fail-on-insufficient-evidence`, it returns an error when no section matches. `validate_evidence.py` always does.

| Mode | Use |
| --- | --- |
| `baseline` | General overview without a question |
| `query_guided` | The question is known |
| `evidence_aware` | The question is known and the result must report whether matching sections exist |

The check compares similarity values with a limit. It does not prove that an answer is correct. With the default model and the default limit, texts on other subjects can also pass. See [similarity checks](MCP_TOOLS_GUIDE.md#similarity-checks).

## Redistribute the skill

1. Copy the complete directory `skills/token-saver-context-compression`.
2. Add [LICENSE](../../LICENSE), [NOTICE](../../NOTICE) and [COMMERCIAL.md](../../COMMERCIAL.md) from the same revision next to `SKILL.md`.
3. Keep the complete license visible in your distribution.

The commands in the skill expect the directory structure of this repository. Adjust the paths when you install the skill in another location.
