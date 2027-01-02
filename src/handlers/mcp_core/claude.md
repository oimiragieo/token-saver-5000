# Folder guide: `src/handlers/mcp_core/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../../../CLAUDE.md).

## Contents

### Python modules

#### `__init__.py`

Schemas, registry and dispatch of the MCP tools.

_No top-level classes or functions._

#### `_constants.py`

Constants that the modules of this package share.

_No top-level classes or functions._

#### `_profile.py`

Select the tools of a profile.

| Kind | Name |
|------|------|
| `def` | `_normalize_tool_profile` |
| `def` | `_enabled_tool_names` |
| `def` | `_tools_for_profile` |

#### `dispatch.py`

Call the handler of an MCP tool.

| Kind | Name |
|------|------|
| `async def` | `route_tool_call` |

#### `registry.py`

Registry of the MCP tools.

| Kind | Name |
|------|------|
| `class` | `RegisteredTool` |
| `def` | `_live_handler` |
| `def` | `_annotations` |
| `def` | `_build_registry` |
| `def` | `registered_tools` |
| `def` | `registered_tool_names` |
| `def` | `get_registered_tool` |

#### `schemas_ace.py`

Schemas of the tools for ACE playbooks.

_No top-level classes or functions._

#### `schemas_afm_temporal.py`

Schemas of the dialogue memory (AFM) and fact history tools.

_No top-level classes or functions._

#### `schemas_compression.py`

Compression MCP tool schemas (core + batch modules).

_No top-level classes or functions._

#### `schemas_compression_batch.py`

Schemas of the tools for batches, directories, code and context budgets.

_No top-level classes or functions._

#### `schemas_compression_core.py`

Schemas of the tools that ingest, read, search and delete documents.

_No top-level classes or functions._

#### `schemas_cost.py`

Schemas of the tools for savings, budgets and team reports.

_No top-level classes or functions._

#### `schemas_experimental.py`

Schemas of the experimental tools, which are not intended for production.

_No top-level classes or functions._

#### `schemas_filesync_bundle.py`

Schemas of the tools for file changes, versions and handoff bundles.

_No top-level classes or functions._

#### `schemas_memory.py`

Schemas of the tools for memories.

_No top-level classes or functions._

#### `schemas_misc.py`

Schemas of the connector, resource, detection, documentation and help tools.

_No top-level classes or functions._

#### `schemas_model_experiment.py`

Schemas of the tools for models, prompt caches, datasets and experiments.

_No top-level classes or functions._

#### `schemas_multimodal_viz.py`

Schemas of the tools for graph export and multimodal documents.

_No top-level classes or functions._

#### `schemas_prompts_ace.py`

Schemas of the tools for prompt templates.

_No top-level classes or functions._

#### `schemas_token_optimization.py`

Schemas of the tools that estimate tokens, choose settings and report savings.

_No top-level classes or functions._

#### `setup.py`

Schemas that the server returns for the MCP request ``tools/list``.

| Kind | Name |
|------|------|
| `def` | `setup_mcp_tools` |

#### `tool_effects.py`

Names of the tools that read, change or delete data.

_No top-level classes or functions._

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
