# Python API

This page describes the Python classes behind the MCP tools. Use them when you build a script or test on top of the engine without an MCP client. Most users do not need this page: the [MCP tools](../guides/MCP_TOOLS_GUIDE.md) are the supported interface.

The classes are internal modules in the package `src`. They have no stability guarantee and can change in any release. Pin the version of `gotcontext-server` when you use them.

Install the package as described in [Getting started](../getting-started/GETTING_STARTED.md#install-from-source). The embedding model is downloaded on first use.

## Documents

[`src/semantic_compressor.py`](../../src/semantic_compressor.py)

```python
from src.semantic_compressor import SemanticCompressor
from src.semantic_compressor_types import FidelityLevel

compressor = SemanticCompressor(skeleton_ratio="auto")

with open("spec.md", encoding="utf-8") as source:
    result = compressor.ingest_file(source.read(), file_id="spec")

print(result.total_tokens, result.skeleton_tokens)
print(compressor.read_skeleton("spec"))

for node_id, score in compressor.search_semantic_with_scores("retry limit", file_id="spec", top_k=3):
    print(node_id, round(score, 3))
    print(compressor.modulate_region([node_id], FidelityLevel.RAW))
```

### `SemanticCompressor`

```python
SemanticCompressor(model_name="BAAI/bge-small-en-v1.5", similarity_threshold=0.75, skeleton_ratio=0.2)
```

`skeleton_ratio` is the share of nodes shown as anchors, or `"auto"`. The server uses `"auto"`. The constructor default is 0.2.

| Method | Returns | Description |
| --- | --- | --- |
| `ingest_file(text, file_id, metadata=None, *, max_chunk_size=None)` | `SkeletonResponse` | Stores a document in memory. Raises `RuntimeError` inside a running event loop |
| `await ingest_file_async(text, file_id, metadata=None, chunking_strategy="stored", skeleton_ratio="stored")` | `SkeletonResponse` | The same for asynchronous code. `"stored"` keeps the settings of a stored document. A new document uses `"auto"` and the ratio of the compressor |
| `diff_reingest(file_id, new_text)`, `await diff_reingest_async(...)` | `DiffReingestionResult` | Replaces a document and reuses the embeddings of unchanged nodes |
| `read_skeleton(file_id, query=None, selection_strategy="auto", skeleton_ratio=None)` | `str` | Skeleton text. `skeleton_ratio` applies to this call only |
| `read_skeleton_evidence_aware(file_id, query, top_k=5, min_similarity=None)` | `str` | Skeleton that keeps the evidence for the query |
| `search_semantic(query, file_id=None, top_k=5)` | `list[str]` | Node identifiers, best match first |
| `search_semantic_with_scores(query, file_id=None, top_k=5, file_filter=None)` | `list[tuple[str, float]]` | Node identifiers and scores |
| `retrieve_evidence(query, file_id=None, top_k=5, min_similarity=None, expansion_factor=2)` | `EvidenceResult` | Results with a statement about the evidence threshold |
| `modulate_region(node_ids, fidelity_level=FidelityLevel.RAW)` | `str` | Content of the nodes |
| `set_file_skeleton_ratio(file_id, ratio)` | `None` | Ratio for one document, which is saved with it. `None` selects the ratio of the compressor |
| `find_duplicates(threshold=0.95, timeout_seconds=30.0)` | `list[dict]` | Similar nodes in different documents |
| `get_stats(file_id=None)` | `dict` | Statistics |

The class keeps documents in memory only. Use [`PersistenceManager`](#storage) to store them.

### Result types

[`src/semantic_compressor_types.py`](../../src/semantic_compressor_types.py)

| Type | Fields |
| --- | --- |
| `SkeletonResponse` | `file_id`, `total_nodes`, `total_tokens`, `skeleton_tokens`, `compression_ratio`, `skeleton_text`, `node_map` |
| `EvidenceResult` | `node_ids`, `scores`, `sufficient`, `best_score`, `threshold`, `used_expanded_search`, `message`, `score_type` |
| `DiffReingestionResult` | `file_id`, `chunks_unchanged`, `chunks_updated`, `chunks_added`, `chunks_removed` |
| `SemanticNode` | `node_id`, `text`, `embedding`, `importance`, `metadata` |
| `FidelityLevel` | `ABSTRACT`, `OUTLINE`, `STRUCTURE`, `DETAILED`, `RAW` |

`compression_ratio` is the number of original tokens divided by the number of skeleton tokens. A value below 1 means that the skeleton is larger than the document.

### Batches

`BatchCompressionManager(compressor, max_concurrent=4)` in [`src/batch_manager.py`](../../src/batch_manager.py) ingests several documents concurrently:

```python
import asyncio

from src.batch_manager import BatchCompressionManager, BatchDocument
from src.semantic_compressor import SemanticCompressor


async def main() -> None:
    manager = BatchCompressionManager(SemanticCompressor())
    documents = [
        BatchDocument(file_id="a", text="The first document describes the release process.", metadata={}),
        BatchDocument(file_id="b", text="The second document describes the backup process.", metadata={}),
    ]
    for result in await manager.compress_batch(documents):
        print(result.file_id, result.success, result.error)


asyncio.run(main())
```

## Code

[`src/code_compressor.py`](../../src/code_compressor.py)

`CodeSemanticCompressor` divides source code at functions and classes. The MCP ingestion tools do not use this class. See [Code and images](../guides/CODE_AND_IMAGES.md).

```python
CodeSemanticCompressor(model_name="microsoft/codebert-base", similarity_threshold=0.7)
```

| Method | Returns | Description |
| --- | --- | --- |
| `ingest_code_file(code, file_id, filepath=None, metadata=None)` | `dict` | Creates nodes. The extension of `filepath` selects the language |
| `generate_code_skeleton(file_id, show_top_n=None, budget_tokens=None, query="")` | `str` | Imports, signatures and first documentation lines. With `budget_tokens`, the most important code that fits the budget |
| `search_code(query, file_id=None, top_k=5)` | `list[tuple[str, float]]` | Node identifiers and scores |
| `get_code_chunk(chunk_id, include_context=False)` | `str` | Code of one node |

Python is parsed with the `ast` module, and JavaScript and TypeScript with patterns. Other languages are divided every 50 lines. Statements outside imports, functions and classes become nodes of the type `block`.

## Dialogue memory

[`src/afm.py`](../../src/afm.py)

```python
from src.afm import AFMConfig, FocusManager

manager = FocusManager(AFMConfig(half_life=12))
manager.add_message("user", "I am allergic to peanuts.")
manager.add_message("assistant", "Understood. I will exclude peanuts.")

messages, stats = manager.build_context("Suggest a snack.", budget_tokens=200)
print(messages)
print(stats.full_count, stats.compressed_count, stats.placeholder_count, stats.dropped_count)
```

| Method | Returns | Description |
| --- | --- | --- |
| `add_message(role, content, metadata=None, tool_key=None, ...)` | `Message` | Adds a message and classifies it |
| `build_context(current_query, budget_tokens, system_preamble=None)` | `tuple[list[tuple[str, str]], PackingStats]` | Role and text of the selected messages, and statistics |
| `get_stats()` | `dict` | Counts for each importance level |
| `clear_history()` | `None` | Removes all messages |

`AFMConfig` has the thresholds `tau_high` (0.45) and `tau_mid` (0.25). The options `use_llm_importance` and `use_llm_compression` are reserved. They have no effect in this version, and no message text is sent to an external service. Histories are saved with `PersistenceManager.save_afm_history`.

## Multimodal projects

[`src/multimodal_compressor.py`](../../src/multimodal_compressor.py)

`MultiModalCompressor(use_clip_for_images=True, use_codebert_for_code=False)` accepts text, code and image items:

| Method | Returns | Description |
| --- | --- | --- |
| `ingest_mixed_content(content_items, project_id, similarity_threshold=0.7)` | `dict` | Items have `type` (`text`, `code` or `image`), `content` and optional `metadata`. Image content is given as bytes |
| `search_cross_modal(query, query_type="text", project_id=None, top_k=5, filter_modality=None)` | `list[tuple[str, float, str]]` | Node identifier, score and type |
| `get_node_content(node_id)` | `dict` | Content and metadata of one node |
| `generate_multimodal_summary(project_id)` | `str` | Overview |

Image support needs Pillow and the model `clip-ViT-B-32`. This model produces vectors with 512 dimensions, and the default text model produces vectors with 384 dimensions. Images and text can therefore not be combined in one project with the default models.

## Answer checks

[`src/blind_spot_detector.py`](../../src/blind_spot_detector.py)

| Class and method | Returns |
| --- | --- |
| `BlindSpotDetector(compressor, similarity_threshold=0.7, urgency_threshold=0.5).analyze_response(ai_response, file_id, retrieved_node_ids, auto_inject_threshold=0.6)` | `BlindSpotReport` |
| `HaloEffectDetector(compressor).detect_hallucination(ai_response, file_id, confidence_threshold=0.3)` | Whether the response is suspicious, and the reasons |

Both classes compare embeddings. Read [Similarity checks](../guides/MCP_TOOLS_GUIDE.md#similarity-checks) for the limits.

## Storage

| Class | Source | Description |
| --- | --- | --- |
| `PersistenceManager(storage_dir=None)` | [`src/persistence.py`](../../src/persistence.py) | `save_document`, `load_document`, `list_documents`, `delete_document`, and the same for dialogue histories. Uses ChromaDB when it is installed, otherwise JSON |
| `VersionManager(storage_dir=None, max_versions=10)` | [`src/version_manager.py`](../../src/version_manager.py) | `add_version`, `get_version_history`, `diff_versions`, `diff_with_current_file`, `prune_old_versions` |
| `FileSyncManager(max_entries=1000)` | [`src/file_sync_manager.py`](../../src/file_sync_manager.py) | `register_file`, `check_file_sync`, `get_stale_documents`, `get_sync_summary` |
| `ResourceManager(limits=None)` | [`src/resource_manager.py`](../../src/resource_manager.py) | `reserve_document`, `commit_document`, `release_document`, `check_health`, `get_stats` |

Without `storage_dir`, files are written to the [data directory](ARCHITECTURE.md#storage). Use a temporary directory in tests.

## Output formats

`TOONSerializer` in [`src/toon_serializer.py`](../../src/toon_serializer.py) writes search results, document lists, statistics and handoff bundles in Token-Oriented Object Notation (TOON):

```python
from src.toon_serializer import TOONSerializer

rows = [{"node_id": "spec_n1", "score": 0.81}, {"node_id": "spec_n4", "score": 0.77}]
print(TOONSerializer().serialize_search_results(rows, fields=["node_id", "score"]))
```

The format is experimental. Compare the token counts with compact JSON for your own data before you use it.

## Errors

| Exception | Raised when |
| --- | --- |
| `ValueError` | A document or node is unknown, or an argument is not valid |
| `RuntimeError` | A synchronous method is called in a running event loop |
| `src.error_types.RateLimitExceededError` | A rate limiter is called without waiting and has no capacity |
| `src.url_fetcher.URLFetchError` | A `file_url` cannot be fetched. The attribute `code` contains the reason |

## Examples

The directory [`examples/`](../../examples/) contains complete scripts for documents, code, dialogue memory, playbooks and observability.
