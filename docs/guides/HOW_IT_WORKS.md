# How it works

This page explains what the server does with a document, how it builds a skeleton and how it finds and returns the original text. It is for users who want to understand or tune the results, and for developers who are new to the code. For the structure of the code, read [Architecture](../reference/ARCHITECTURE.md). For the parameters of each tool, read the [MCP tools guide](MCP_TOOLS_GUIDE.md).

## Overview

The server replaces a long document in the model context with a short skeleton. The skeleton contains a summary of the important sections and an identifier for each section. The client requests the original text of a section when it needs it.

```text
document -> nodes -> embeddings -> similarity graph -> importance
                                                          |
                     skeleton <- selection of anchors <---+
                        |
            search -> node identifiers -> original text
```

The summaries are extracted from the text. The server does not call a language model. Nodes are not merged or deleted, so the text of every node remains available.

## Documents

### Splitting a document

[`semantic_compressor_ingest.py`](../../src/semantic_compressor_ingest.py) splits a document into nodes. The parameter `chunking_strategy` of `ingest_context` selects the method:

| Strategy | Behavior |
| --- | --- |
| `fixed` | Splits Markdown at second-level and third-level headings. Other text is split at paragraphs and sentences. The target size is 512 tokens. A section that is much larger is split again at paragraphs |
| `semantic` | Places a boundary where the similarity between neighboring paragraphs drops. If this gives more nodes than `fixed`, the nodes of `fixed` are used, because every node makes the skeleton longer |
| `auto` (default) | Uses `fixed` for Markdown with headings and lists, and for texts with fewer than 400 tokens or three paragraphs. Uses `semantic` for other text |

The text of a node is an exact part of the document, with its indentation and line breaks. Only whitespace is left out between two nodes. If a node does not start with a heading, search also compares the query with the heading of its section.

The strategy and a `skeleton_ratio` from `ingest_context` are saved with the document. `diff_reingest`, `refresh_document` and `ingest_directory` use them again.

When `GOTCONTEXT_STRUCTURED_CHUNKING=1` is set, JSON arrays, JSON Lines and CSV files are split at the boundaries between records.

Source code is split in the same way as text. See [Source code](#source-code).

Each node receives the identifier `<file_id>_n<number>`, for example `queue_n8`. The identifier of a [scoped document](MCP_TOOLS_GUIDE.md#scope-fields) also contains the scope.

### Embeddings

An embedding is a vector that represents the meaning of a text. The default model is `BAAI/bge-small-en-v1.5` with 384 dimensions. It runs on the machine of the server. The model files are downloaded from Hugging Face when they are first needed, unless they are already present.

| Setting | Effect |
| --- | --- |
| `DEFAULT_TEXT_MODEL` | Selects another Sentence Transformers model |
| `EMBEDDING_TIER` | `standard` uses PyTorch. `onnx` uses ONNX Runtime with the default model, as in the Docker image |

Vectors of different models cannot be compared. When a stored document has vectors of another model, the server calculates them again on the first use. You do not have to ingest the document again.

### Graph and importance

Two nodes are connected when the cosine similarity of their embeddings is 0.75 or higher. PageRank gives each node an importance based on its connections. The server then raises the importance of first-level and second-level headings, of words that express severity or a conclusion, and of numbered lists, and scales the values to the range from 0 to 1.

For documents with more than 2,500 nodes, only the first 2,500 are connected (`MAX_GRAPH_CHUNKS`). The other nodes remain searchable.

### Skeleton

The skeleton shows the selected nodes, called anchors, with a summary and key entities. It lists each other node with its identifier and a few words. The entries follow the order of the document.

```text
=== SEMANTIC SKELETON: queue ===
Skeleton-Version: 2
Total nodes: 37 | Skeleton nodes: 29
Compression: 80% of content shown
Hidden regions expand via modulate_region(node_id).

[queue_n0] [rag:queue_n0] [ANCHOR] (importance: 0.997)
  Summary: Distributed Task Queue System — Architecture Specification Version: 2.4.0 ...
  Key entities: Distributed, Task, Queue
```

The `Skeleton-Version` line identifies the format. The line `Compression` shows the share of nodes selected as anchors. It is not the token saving.

By default, the share of anchors depends on the length of the document:

| Words in the document | Share of nodes shown as anchors |
| --- | --- |
| Below 8,000 | 80% |
| 8,000 to 31,999 | 50% |
| 32,000 to 99,999 | 20% |
| 100,000 or more | 10% |

Set `skeleton_ratio` in `ingest_context` to choose a fixed share for one document.

When `read_skeleton` receives a query, the server first removes the less relevant half of the nodes from the result. It then ranks the others with a combination of relevance, importance and content type, and avoids near-duplicates. The fields `total_nodes` and `total_tokens` describe the remaining nodes. The removed nodes are still stored and can be found with `search_semantic`. The [selection modes](MCP_TOOLS_GUIDE.md#selection-modes) control this behavior.

Set `cache_stable_prefix` to also receive the skeleton without the effect of the query. Place it at the start of a prompt to keep the [provider cache](PROMPT_CACHING.md) valid when the query changes.

### Search

`search_semantic` calculates the embedding of the query and returns the nodes with the highest cosine similarity. Scope fields and time filters are applied before the result limit, so nodes outside the scope do not take the place of results.

| Setting | Effect |
| --- | --- |
| `GOTCONTEXT_SEARCH_RANKING=vector` | Default. Ranks by embedding similarity |
| `GOTCONTEXT_SEARCH_RANKING=hybrid` | Combines embedding similarity with keyword ranking (BM25) |
| `GOTCONTEXT_SEARCH_RANKING=auto` | Experimental. Adds keyword ranking only when the query contains numbers, identifiers or quoted phrases |
| `GOTCONTEXT_RERANK_ENABLED=1` | Orders the first 50 results again with a second model. `GOTCONTEXT_RERANK_POOL_SIZE` changes the number |

The field `score_type` shows whether the scores are cosine similarities or combined ranks.

With `evidence_aware`, the search also reports whether the best result reaches `min_similarity` and repeats the search with a larger limit if it does not. Read [Similarity checks](MCP_TOOLS_GUIDE.md#similarity-checks) for the limits of this method.

### Original text

`modulate_region` returns a node at one of five [fidelity levels](MCP_TOOLS_GUIDE.md#fidelity-levels). `RAW` returns the stored text unchanged. The other levels are shorter extracts and can leave out important details.

## Source code

The server offers two ways to work with code:

- **Ingested files.** `ingest_context` and `ingest_directory` treat code as text. Nodes follow paragraphs and the size limit, not functions. `RAW` returns the code unchanged.
- **Code tools.** `compress_codebase`, `generate_structural_summary`, `verify_code_flow_delta` and `detect_dead_code` read source code directly and do not store it.

The Python class `CodeSemanticCompressor` splits code at functions and classes and uses the model `microsoft/codebert-base`. It is part of the [Python API](../reference/API_REFERENCE.md#code). The MCP tools do not use it. See [Code and images](CODE_AND_IMAGES.md).

## Dialogue memory

Adaptive Focus Memory (AFM) selects earlier messages for the current query. [`afm.py`](../../src/afm.py) works in three steps:

1. Each message is classified with a list of keywords. Messages that mention, for example, an allergy, a danger or a prohibition are critical. Messages that express a preference or requirement, and system messages, are relevant. All others are trivial.
2. A critical message has the score 1.0. For other messages, the score combines the distance from the average of the conversation (40%), the similarity to the query (30%) and the age (30%), which counts half after every 12 turns.
3. The token budget is used for the latest message first, then for critical messages, and then for the others in order of their score. A score of 0.45 or higher keeps the full text, and 0.25 or higher keeps a compressed version. Other messages become a placeholder. When the remaining budget is too small for a level, the next lower level is used. A message that does not fit at any level is left out.

The selected messages are returned in the order of the dialogue. When the budget is very small, even critical messages can be shortened or left out. Check the counts of full, compressed, placeholder and dropped messages in the result.

The classification uses English keywords. Do not rely on it to protect safety-relevant information.

## Playbooks

Agentic Context Engineering (ACE) stores short guidelines for an agent. The tools select guidelines for a task, record the outcome, and raise or lower the confidence of each guideline. Similar guidelines are merged, and the weakest are removed when the playbook has more than 100. The method uses embeddings and rules and does not call a language model. See [Playbooks](MCP_TOOLS_GUIDE.md#playbooks).

## Storage

Documents, embeddings and version histories are stored in the data directory (`GOTCONTEXT_DATA_DIR`) as JSON files. With the optional `chromadb` extra, the texts and embeddings of documents are stored in ChromaDB. The server loads them when it starts, including documents that were stored with scope fields.

See [Data that is kept in memory](MCP_TOOLS_GUIDE.md#data-that-is-kept-in-memory) for the features that do not survive a restart, and [File synchronization](FILE_SYNC.md) for version histories.

## Limits

- The skeleton is a selection. A sentence that is not in a summary is missing until the client searches for it or expands the node.
- Summaries are extracted from the first sentences of a node. They can be short or incomplete, for example when a node starts with a number.
- The default model is trained on English text. Results for other languages are less reliable.
- Short documents do not benefit. See [Savings](MCP_TOOLS_GUIDE.md#savings).

## Related pages

- [Research background](../research/RESEARCH_SYNTHESIS.md)
- [Benchmark](../../BENCHMARK.md)
- [Troubleshooting](TROUBLESHOOTING.md)
