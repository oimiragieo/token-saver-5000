# Workflow guide

Use this guide to choose a script and a compression mode. Run the commands from the root of the repository.

## Choose a script

| Task | Script | Notes |
| --- | --- | --- |
| Measure the token counts before and after compression | `profile_tokens.py` | |
| Compress a text | `compress_context.py` | Supports all modes |
| Check whether a text contains evidence for a question | `validate_evidence.py` | Returns exit code 1 when the evidence is not sufficient, and 2 for invalid input |
| Measure, compress and check in one step | `run_skill_workflow.py` | Returns exit code 1 for insufficient evidence only with `--fail-on-insufficient-evidence` |
| Compare the output formats | `benchmark_toon_vs_json.py` | |

The names in this table are the only scripts of the skill. Do not replace them with MCP tools or `python -m src.server`, unless the user asks for the server.

## Choose a mode

| Mode | Use |
| --- | --- |
| `baseline` | There is no specific question |
| `query_guided` | There is a question |
| `evidence_aware` | There is a question, and the result must state whether the evidence is sufficient |

## Choose the input

- `--file` reads a UTF-8 text file.
- `--text` contains the text.
- `--json` or `--json-file` contains JSON from a framework. Use `--input-adapter auto` unless the format is known.

## Examples

Compress a document for a question:

```bash
python skills/token-saver-context-compression/scripts/compress_context.py --file <path> --mode query_guided --query "<question>" --output-format auto
```

Run the complete workflow when the answer must be correct:

```bash
python skills/token-saver-context-compression/scripts/run_skill_workflow.py --file <path> --mode evidence_aware --query "<question>" --output-format auto --fail-on-insufficient-evidence
```

Compress the JSON output of a framework:

```bash
python skills/token-saver-context-compression/scripts/compress_context.py --json-file <payload.json> --input-adapter auto --mode query_guided --query "<question>" --output-format auto
```

## Report the result

When the user asks for a command, give the command first. Then state:

1. the mode and the reason for the choice
2. the token savings or the compression ratio
3. whether the evidence was sufficient
4. the next step, when the evidence was not sufficient

Do not state that an answer is safe when the evidence check failed or was not run.
