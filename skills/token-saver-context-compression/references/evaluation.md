# Evaluation

Use this guide to check that the skill chooses the right command and that the compressed text still contains the necessary information.

## Sample prompts

[`evals/evals.json`](../evals/evals.json) contains prompts with the expected behavior for these tasks:

1. compress a document for a question
2. check whether the result contains enough evidence
3. compress the JSON output of a framework

## Procedure

Run the commands from the root of the repository.

1. Run a prompt from `evals/evals.json` and compare the answer with the expectations in the file.
2. Measure the token counts before and after compression:

   ```bash
   python skills/token-saver-context-compression/scripts/profile_tokens.py --file tests/fixtures/skill_context_sample.txt --output-format auto
   ```

3. Run the complete workflow:

   ```bash
   python skills/token-saver-context-compression/scripts/run_skill_workflow.py --file tests/fixtures/skill_context_sample.txt --mode evidence_aware --query "what are the retry rules?" --output-format auto --fail-on-insufficient-evidence
   ```

   For this sample, the command returns exit code 1, because the wording of the question and the text differ. This is the expected behavior of `--fail-on-insufficient-evidence`.

4. Read the compressed text and check that it answers the question.
5. If the evidence is not sufficient, use the words of the document in the question, or set a higher `--skeleton-ratio` or `--top-k`.

To check the output formats, run:

```bash
python skills/token-saver-context-compression/scripts/benchmark_toon_vs_json.py
```

## Expected results

- The text has fewer tokens. Short texts can show a small difference or none.
- The passages that support the answer are present.
- The output states when the evidence is not sufficient.
- The same input produces the same output.

## Limits

The scripts compare words, not meaning. A low similarity does not prove that the answer is missing, and a high similarity does not prove that an answer is correct.
