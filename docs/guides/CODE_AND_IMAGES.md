# Code and images

This page explains what the server does with source code, images, audio and mixed content, and which tool fits each task. The [tool guide](MCP_TOOLS_GUIDE.md) lists all parameters.

## Select a tool

| Task | Tool |
| --- | --- |
| See the classes and functions of one file | `generate_structural_summary` |
| Send the most important parts of a directory within a token budget | `compress_codebase` |
| Store source files and search them by meaning | `ingest_directory` or `ingest_context`, then `search_semantic` |
| Search source files for a pattern | `search_code` |
| Find Python files that are never imported | `detect_dead_code` |
| Check that an edit changed only the intended functions | `verify_code_flow_delta` |
| Search images by caption or recognized text, together with documents | `ingest_multimodal`, then `search_multimodal` |

Tools that read files accept only [readable directories](../deployment/SECURITY.md#readable-directories).

## Source code

### Outline of a file

`generate_structural_summary` keeps imports, classes and function signatures. Pass the source as `text`. The extension of `file_path` selects the language.

```json
{
  "name": "generate_structural_summary",
  "arguments": {
    "file_path": "store.py",
    "text": "import os\n\nclass Store:\n    def add(self, item: str) -> None:\n        self.items.append(item)\n"
  }
}
```

The field `summary` of the result contains:

```python
# store.py (5 lines)

import os

class Store:
    def add(self, item: str) -> None: ...
```

Python is parsed. Other languages are read with patterns, so the outline can be incomplete.

### Directory within a token budget

`compress_codebase` reads `.py`, `.js` and `.ts` files. Without `budget_tokens` it only lists them. With a budget, each file receives an equal share. The tool selects the functions and blocks that fit. Docstrings and the comments between statements of Python code are left out. Pass `query` to select files that contain its words. Use a budget of at most about 11,000 tokens, because a longer result is replaced by a [short preview](MCP_TOOLS_GUIDE.md#results-and-errors).

### Ingested source files

`ingest_context` and `ingest_directory` store source files as text:

- Nodes follow paragraphs and the size limit. A node can contain several functions, and a long function can be divided.
- Search uses the text model, not a model for code. Names and comments influence the result more than the logic does.
- `modulate_region` with `RAW` returns the original code.

Read the `RAW` content or the file itself before you edit code. Do not edit code from a skeleton or an outline.

### Changes

`verify_code_flow_delta` compares two versions of Python code. It reports changed functions, missing branches, removed `return` statements and dropped calls. It does not run the code and does not replace tests.

### Python API

The class `CodeSemanticCompressor` divides code at functions and classes and uses the model `microsoft/codebert-base`. Only the [Python API](../reference/API_REFERENCE.md#code) offers it. The setting `PRELOAD_CODE_MODEL` loads this model when the server starts. It needs about 400 MB of additional memory and does not change the results of the MCP tools, so leave it off.

## Images, audio and mixed content

`ingest_multimodal` combines several types of content in one project:

```json
{
  "name": "ingest_multimodal",
  "arguments": {
    "doc_id": "checkout",
    "text_content": "The checkout service validates the cart and creates the order.",
    "image_paths": ["/home/user/project/diagrams/checkout.png"],
    "image_captions": {
      "/home/user/project/diagrams/checkout.png": "Sequence diagram of cart validation, payment and order creation"
    }
  }
}
```

```json
{"name": "search_multimodal", "arguments": {"doc_id": "checkout", "query": "When is the payment made?"}}
```

| Content | What is indexed |
| --- | --- |
| Text and code | The text |
| Images | The caption in `image_captions` and the recognized text in `image_ocr_text`. The pixels are not indexed, and the server does not recognize text itself |
| Audio | The transcript in `audio_items`. The server does not transcribe audio |
| Documents | The text and images in `document_items` |
| Video | Not supported |

An image query returns no results. Projects are kept in memory and are lost when the server stops.

## Limits

- Source code is not executed, and dependencies are not resolved.
- `search_code` needs the optional `code` extra. Without it, use the search of your editor or client.
- An outline or skeleton of a small file can be as large as the file. Compare the token counts in the result.
