# Compression benchmark

[Project overview](README.md) · [Documentation](docs/README.md) · [Benchmark script](scripts/run_public_benchmark.py) · [Corpus](benchmarks/corpus/)

This benchmark asks how much shorter the default document outline is than its source. It compares **whitespace-separated word counts** on four synthetic samples. To estimate model costs, tokenize the entire request with the tokenizer for the model you use.

## Reproduce the results

Follow the [Python environment instructions](docs/getting-started/GETTING_STARTED.md#python-environment-for-development) to install the package in a virtual environment. From the repository root, run the following command.

```bash
python scripts/run_public_benchmark.py
```

The default embedding model downloads on first use. The script supports `--output results.json` for machine-readable results and `--corpus-dir PATH` for a directory with the same layout as the [bundled corpus](benchmarks/corpus/manifest.json).

## Reference run

Measured on Windows on 2026-12-26 at [`bae895a`](https://github.com/oimiragieo/token-saver-5000/commit/bae895a34b38e4b202151ad867eacac66d54cbbc), with Python 3.12.12, `gotcontext-server` 0.11.0, Sentence Transformers 6.3.0, PyTorch 2.16.0 and the default `BAAI/bge-small-en-v1.5` model.

| Input | Source words | Outline words | Ratio | Reduction |
| --- | ---: | ---: | ---: | ---: |
| [Small](benchmarks/corpus/small.txt) | 554 | 220 | 2.52× | 60.29% |
| [Medium](benchmarks/corpus/medium.txt) | 2,348 | 429 | 5.47× | 81.73% |
| [Large](benchmarks/corpus/large.txt) | 7,173 | 675 | 10.63× | 90.59% |
| [Python source](benchmarks/corpus/code/) | 3,390 | 212 | 15.99× | 93.75% |

These results describe the four files or file groups above. Your input structure, model, dependencies and compression settings can change the result. For a very short input, the outline’s headers and identifiers can outweigh the text they replace.

## Method

1. The [runner](scripts/run_public_benchmark.py) reads `small.txt`, `medium.txt` and `large.txt` separately. For the code sample it joins the first five top-level Python files in filename order, with a blank line between files. Use `--code-files` to change that count.
2. Each case gets a fresh [`SemanticCompressor`](src/semantic_compressor.py). The script calls `ingest_file` and `read_skeleton` with default settings. The code sample follows the same text pipeline as the other cases.
3. The JSON keys `original_tokens` and `skeleton_tokens` both use `len(text.split())`. Ratio is source words divided by outline words. Reduction is `100 × (1 − outline words / source words)`.

The benchmark excludes the MCP response envelope, subsequent searches, expanded passages, model outputs and provider cache pricing. For an end-to-end example, [retrieve a passage from the medium sample](docs/getting-started/GETTING_STARTED.md#retrieve-a-source-passage).

## Evaluate quality separately

A shorter outline can omit details that matter to a particular question. Check that the agent can recover the relevant passage before comparing request costs. Record the revision, model, input set and measurement method with any reported result.

- [Public benchmark tests](tests/test_public_benchmark.py) exercise reduction thresholds. [Determinism tests](tests/test_output_determinism.py) cover repeatability across process hash seeds.
- [Quality tests](tests/test_quality_gate.py) cover retrieval quality. The [CI harness](docs/guides/BENCHMARK_HARNESS.md) uses separate fixtures, query modes and internal token accounting. Its scores are specific to that harness.
