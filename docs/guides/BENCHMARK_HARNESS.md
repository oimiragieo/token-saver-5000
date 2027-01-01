# Regression benchmark

This page describes the benchmark that detects a loss of compression between two revisions. It is for contributors who change the compression engine. For published measurements and their method, see [the public benchmark](../../BENCHMARK.md).

The benchmark compresses a small fixed set of texts and compares the ratio and the token savings with limits. Its values are specific to these texts and do not predict the result for other documents. The texts include a repetitive document, which compresses better than usual.

## Prerequisites

Use a source checkout with the [development environment](../getting-started/GETTING_STARTED.md#python-environment-for-development). The first run downloads the embedding model.

## Run the benchmark

```bash
python scripts/benchmarks/run_benchmarks.py --compare baseline,query_guided,evidence_aware
python scripts/benchmarks/check_benchmark_guard.py --strict-case-set
```

The first command measures three modes and writes the reports. The second command compares the reports with the limits and returns an error when a value is too low. The workflow [`benchmark-guard.yml`](../../.github/workflows/benchmark-guard.yml) runs the same commands when the engine changes.

| Mode | Selection of the sections |
| --- | --- |
| `baseline` | By importance in the document |
| `query_guided` | By importance and similarity to the query of the test case |
| `evidence_aware` | As `query_guided`, with a check that the selected sections match the query |

Useful options of `run_benchmarks.py`:

| Option | Description |
| --- | --- |
| `--mode <mode>` | Measures one mode |
| `--case <identifier>` | Measures one test case, for example `medium_architecture`. Can be repeated |
| `--skeleton-ratio <number>`, `--similarity-threshold <number>` | Settings of the engine for this run |
| `--output <file>` | File for the report |
| `--allow-failures` | Returns success when a limit is not reached |

`check_benchmark_guard.py --summary-file <file>` writes the comparison as Markdown.

## Files

| File | Content |
| --- | --- |
| [`tests/fixtures/benchmark_corpus.json`](../../tests/fixtures/benchmark_corpus.json) | Texts, queries and minimum values for each test case |
| [`artifacts/benchmarks/golden_thresholds.json`](../../artifacts/benchmarks/golden_thresholds.json) | Limits for the comparison |
| `artifacts/benchmarks/latest.json` and `latest_<mode>.json` | Reports. They are not in version control |
| [`src/benchmark_harness.py`](../../src/benchmark_harness.py) | Measurement |
| [`tests/test_benchmark_harness.py`](../../tests/test_benchmark_harness.py) | Tests of the measurement |

A report contains the token counts, the ratio and the savings for each case, and the averages.

## Change a limit

1. Run the benchmark before and after your change on the same computer.
2. Explain in the pull request why the values changed. Check the retrieval quality separately with the [quality tests](../../tests/test_quality_gate.py), because a higher ratio can mean that more information is missing.
3. Change the limit in `golden_thresholds.json`, and run the tests:

   ```bash
   python -m pytest -o addopts= -q tests/test_benchmark_harness.py
   ```
