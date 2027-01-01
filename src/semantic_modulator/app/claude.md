# Folder guide: `src/semantic_modulator/app/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../../../CLAUDE.md).

## Contents

### Python modules

#### `__init__.py`

Services that create, start and run the MCP server.

_No top-level classes or functions._

#### `ace_context_manager.py`

In-memory storage of ACE contexts with a limit for each account.

| Kind | Name |
|------|------|
| `class` | `_LRUContextStore` |
| `class` | `ACEContextManager` |

#### `bootstrap.py`

Start and stop of the server process.

| Kind | Name |
|------|------|
| `class` | `_ServerProtocol` |
| `def` | `create_server` |
| `async def` | `_run_until_stopped` |
| `async def` | `async_main` |
| `def` | `main` |

#### `context_service.py`

Creation of the handler context and checks of tool arguments.

| Kind | Name |
|------|------|
| `class` | `ServerContextService` |

#### `contract_validation.py`

Checks that a dictionary has exactly the keys of its type.

| Kind | Name |
|------|------|
| `def` | `contract_key_mismatch_message` |
| `def` | `validate_contract_keys` |

#### `lifecycle_service.py`

Steps that the server runs when it starts and stops.

| Kind | Name |
|------|------|
| `class` | `StartupRequest` |
| `class` | `ShutdownRequest` |
| `class` | `ServerLifecycleService` |

#### `mcp_context_surfaces.py`

Prompts and resources of the Token Saver MCP server.

| Kind | Name |
|------|------|
| `def` | `_prompt_catalog` |
| `def` | `list_prompts` |
| `def` | `_required_argument` |
| `def` | `_optional_argument` |
| `def` | `get_prompt` |
| `def` | `list_resources` |
| `def` | `list_resource_templates` |
| `async def` | `read_resource` |

#### `persistence_orchestration_service.py`

Loading of stored documents, and loading and saving of the file sync metadata.

| Kind | Name |
|------|------|
| `class` | `LoadPersistedRequest` |
| `class` | `LoadSyncRequest` |
| `class` | `SaveSyncRequest` |
| `class` | `PersistenceOrchestrationService` |

#### `progress_service.py`

Progress bars as text.

| Kind | Name |
|------|------|
| `class` | `ProgressRequest` |
| `class` | `ProgressRenderService` |

#### `router_binding.py`

Registration of the tool, prompt and resource handlers with an MCP server.

| Kind | Name |
|------|------|
| `def` | `_get_formatter` |
| `def` | `_format_result` |
| `class` | `BindRequest` |
| `def` | `validate_bind_request_map` |
| `def` | `bind_mcp_handlers` |

#### `runtime_service.py`

Execution of the MCP server over standard input and output.

| Kind | Name |
|------|------|
| `class` | `RunRequest` |
| `class` | `RuntimeService` |

#### `server_aliases.py`

Names of the classes that can be replaced when the server objects are created.

| Kind | Name |
|------|------|
| `def` | `validate_override_keys` |
| `def` | `build_server_class_overrides` |

#### `server_factory_service.py`

Creation of the objects that SemanticModulatorServer uses.

| Kind | Name |
|------|------|
| `class` | `FactoryClassMap` |
| `class` | `BuildKwargsMap` |
| `class` | `CoreRuntimeArtifacts` |
| `class` | `ServiceLayerArtifacts` |
| `class` | `BuildArtifacts` |
| `class` | `FactoryValidationResult` |
| `class` | `DefaultBuildInputs` |
| `class` | `BuildDefaultRequest` |
| `class` | `BuildRequest` |
| `class` | `ServerFactoryService` |

#### `server_service_adapter.py`

Connection between SemanticModulatorServer and the application services.

| Kind | Name |
|------|------|
| `class` | `ServerServiceAdapter` |

#### `tool_profile_service.py`

Selection of the tool profile when the server starts.

| Kind | Name |
|------|------|
| `class` | `BootstrapRequest` |
| `class` | `ToolProfileBootstrapService` |

#### `tooling.py`

Access of the application services to the MCP tools, prompts and resources.

| Kind | Name |
|------|------|
| `class` | `ProfileState` |
| `class` | `MCPToolingGateway` |

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
