---
name: token-saver-context
description: Compress long text before it is sent to a model, with local Python scripts and without an MCP server. Use this skill when the user asks to shorten a document, transcript, log or JSON payload, to reduce token cost, to keep the passages that answer a question, to check whether a compressed text still contains enough evidence, or to prepare context for prompt caching. Also use it for questions about compress_context.py, run_skill_workflow.py, validate_evidence.py or profile_tokens.py.
compatibility: Python 3.10 or later
---

# Context compression

The scripts of this skill select the important parts of a long text. They compare words and do not need an embedding model, an MCP server or additional packages.

Run the commands from the root of the repository. To use the skill in another location, adjust the paths. When you distribute it, include the license and notices as described in the [packaging instructions](../../docs/guides/CLAUDE_SKILL_PACKAGING.md).

## Scripts

| Task | Script in `skills/token-saver-context-compression/scripts/` |
| --- | --- |
| Measure the token counts before and after compression | `profile_tokens.py` |
| Compress a text or JSON payload | `compress_context.py` |
| Check whether the text contains evidence for a question | `validate_evidence.py` |
| Measure, compress and check in one step | `run_skill_workflow.py` |
| Compare the output formats | `benchmark_toon_vs_json.py` |

The skill contains no other scripts. Use these scripts and not the MCP tools or `python -m src.server`, unless the user asks for the server.

## Modes

| Mode | Use |
| --- | --- |
| `baseline` | There is no specific question |
| `query_guided` | There is a question |
| `evidence_aware` | There is a question, and the result must state whether the evidence is sufficient |

Use `evidence_aware` when a wrong answer has consequences, for example in audits and reviews.

## Commands

Compress a file for a question:

```bash
python skills/token-saver-context-compression/scripts/compress_context.py --file <path> --mode query_guided --query "<question>" --output-format auto
```

Run the complete workflow. The command returns exit code 1 if the evidence is not sufficient:

```bash
python skills/token-saver-context-compression/scripts/run_skill_workflow.py --file <path> --mode evidence_aware --query "<question>" --output-format auto --fail-on-insufficient-evidence
```

Check the evidence only. The command returns exit code 1 if the evidence is not sufficient:

```bash
python skills/token-saver-context-compression/scripts/validate_evidence.py --file <path> --query "<question>" --min-similarity 0.4 --output-format json
```

Measure the token counts:

```bash
python skills/token-saver-context-compression/scripts/profile_tokens.py --file <path> --output-format auto
```

Compress a JSON payload from LangChain or LlamaIndex:

```bash
python skills/token-saver-context-compression/scripts/compress_context.py --json-file <payload.json> --input-adapter auto --mode query_guided --query "<question>" --output-format auto
```

Compare the output formats:

```bash
python skills/token-saver-context-compression/scripts/benchmark_toon_vs_json.py
```

## Output format

| Value of `--output-format` | Output |
| --- | --- |
| `json` | Compact JSON |
| `toon` | Token-Oriented Object Notation (TOON), or JSON if TOON needs more tokens |
| `auto` | TOON if the result contains a list of at least 8 objects with the same fields and TOON does not need more tokens. Otherwise JSON |

## Procedure

1. Measure the text with `profile_tokens.py`.
2. Select the mode from the table above and compress the text.
3. If the evidence is not sufficient, use the words of the document in the question, or set a higher `--skeleton-ratio` or `--top-k`, and compress the text again.
4. Report the result.

For several requests with the same context, compress the context once, and place it before the question and other content that changes. A provider can then reuse the beginning of the prompt.

## Report

If the user asks for a command, give the command first. Then state:

1. the mode and the reason for the choice
2. the token counts, or the percentage of tokens saved
3. whether the evidence was sufficient, and therefore whether the result is safe to answer from
4. the next step if the evidence was not sufficient, for example `run_skill_workflow.py` or `validate_evidence.py`

Do not state that an answer is safe if the evidence check failed or was not run. Mention that a compressed text can omit details.

## References

Read a reference when the task needs it:

- [Workflow guide](references/workflow-guide.md): selection of the script, mode and input
- [Prompt caching](references/prompt-caching.md): order of a prompt and the fields that report the reuse
- [Evaluation](references/evaluation.md): how to check the skill with the prompts in [`evals/evals.json`](evals/evals.json)
