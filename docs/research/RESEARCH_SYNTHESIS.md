# Research background

This page lists the published work that influenced the server, and states what the server takes from each paper. It is for readers who want to understand or evaluate the design. It is not necessary for the use of the server.

The server is not an implementation of these papers by their authors. Results in the papers were measured with other models, data and tasks. They do not describe the performance of this server. For measurements of the server, see [the public benchmark](../../BENCHMARK.md).

## Papers used by standard functions

| Paper | What the server takes from it | Implementation |
| --- | --- | --- |
| [Adaptive Focus Memory for Language Models](https://arxiv.org/abs/2511.12712), Cruz, 2025 | Dialogue memory with three levels of detail for each message, chosen from relevance, age and importance, within a token budget. The server keeps critical messages in preference to others | [`afm.py`](../../src/afm.py) |
| [Agentic Context Engineering](https://arxiv.org/abs/2510.04618), Zhang et al., 2025 | Playbooks that change through small additions, with generation, reflection and curation. The server does not call a language model for these steps | [`ace_framework.py`](../../src/ace_framework.py) |
| [COMI: Coarse-to-fine Context Compression via Marginal Information Gain](https://arxiv.org/abs/2602.01719), Tang et al., 2026 | Selection of sections for a query by relevance minus similarity to sections that are already selected. The server selects whole sections and does not merge tokens | [`semantic_compressor_ingest.py`](../../src/semantic_compressor_ingest.py) |
| [Lossless Token Sequence Compression via Meta-Tokens](https://arxiv.org/abs/2506.00307), Harvill et al., 2025 | Replacement of repeated phrases by markers that can be reversed | [`meta_tokens.py`](../../src/meta_tokens.py) |
| [AttentionRAG](https://arxiv.org/abs/2503.10720), Fang et al., 2025 | Removal of sections that are less relevant to a query. The server compares embeddings and does not use the attention of a model | [`attention_pruning.py`](../../src/attention_pruning.py) |
| [R-KV: Redundancy-aware KV Cache Compression for Reasoning Models](https://arxiv.org/abs/2505.24133), Cai et al., 2025 | The idea of removing redundant content, applied to similar sections of one document | [`intra_doc_dedup.py`](../../src/intra_doc_dedup.py) |

## Papers used by experimental functions

| Paper | What the server takes from it | Details |
| --- | --- | --- |
| [Joint Semantic-Channel Coding and Modulation for Token Communications](https://arxiv.org/abs/2511.15699), Ying et al., 2025 | A compression ratio that depends on the content and the available space, and a division into levels | [Summary](JSCCM_PAPER_ANALYSIS.md) |
| [Semantic Context Matters: Improving Conditioning for Autoregressive Models](https://arxiv.org/abs/2511.14063), Jin et al., 2025 | Projection of embeddings to fewer dimensions. The network in the server is not trained | [Summary](SCAR_PAPER_SUMMARY.md) |
| [Audited Skill-Graph Self-Improvement](https://arxiv.org/abs/2512.23760), Huang and Huang, 2025 | Evidence records and rewards with separate components for compression results | [`evidence_bundle.py`](../../src/evidence_bundle.py), [`compression_rewards.py`](../../src/compression_rewards.py) |

## Papers that influenced the design

[Fidelity-Preserving Quantum Encoding for Quantum Neural Networks](https://arxiv.org/abs/2511.15363), Lu and Shi, 2025, supports the view that the loss of structure matters more than the reduction of size alone. The server contains no function from this paper. See the [summary](FPQE_PAPER_ANALYSIS.md).

## Open questions

The repository does not contain measurements for these questions:

- whether a graph with PageRank selects better sections than simpler methods for a specific type of document
- whether an adaptive ratio leads to better answers than a fixed ratio
- whether a measure for the preserved structure predicts the quality of answers better than the compression ratio

Check the quality of answers with your own documents and questions before you rely on compression. [Evaluate quality separately](../../BENCHMARK.md#evaluate-quality-separately) describes the available tests.
