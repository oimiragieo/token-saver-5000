"""Types of the dictionaries that are passed to the handlers of the tools."""

from typing import TypedDict, Any, TYPE_CHECKING
from collections.abc import Callable
from typing_extensions import NotRequired, ReadOnly

from src.semantic_compressor import SemanticCompressor
from src.blind_spot_detector import BlindSpotDetector, HaloEffectDetector
from src.afm import FocusManager
from src.adaptive_rate_allocator import ContextWindowAdapter, MultiLevelSemanticEncoder
from src.persistence import PersistenceManager
from src.resource_manager import ResourceManager
from src.file_sync_manager import FileSyncManager
from src.version_manager import VersionManager
from src.ace_framework import ACEFramework
from src.path_validator import PathValidator

# server.py imports this module, so an import at run time would be circular.
if TYPE_CHECKING:
    from src.memory_api import MemoryAPI
    from src.prompt_registry import PromptRegistry
    from src.semantic_modulator.app.ace_context_manager import ACEContextManager
    from src.structured_bundles import HandoffBundleRegistry


class HandlerContext(TypedDict, total=True):
    """Objects and functions that the server passes to each tool handler.

    ``ServerContextService.build_context`` creates the dictionary.

    Attributes:
        compressor: Compression engine with the documents in memory
        blind_spot_detector: Search for relevant passages that a response did not use
        halo_detector: Check whether a response is similar to the document
        context_window_adapter: Skeletons for a limited number of tokens
        multilevel_encoder: Skeletons with nodes grouped by importance
        focus_manager: Dialogue history with Adaptive Focus Memory (AFM)
        persistence: Storage of the documents, in ChromaDB or in JSON files
        resource_manager: Limits for the size of the documents
        sync_manager: Detection of source files that changed after the ingestion
        version_manager: Version history of the documents
        path_validator: Check that a path is in an allowed directory
        ace_framework: Playbooks of Agentic Context Engineering (ACE)
        ace_contexts: ACE contexts of each account
        validate_file_id: Check of a document identifier
        validate_node_ids: Check of a list of node IDs
        validate_token_count: Check of a number of tokens
        save_file_sync_metadata: Function that saves the metadata of the sync manager
        tool_profile: Name of the active tool profile
        enabled_tool_names: Names of the tools in the active profile
        retrieval_history: Expanded node IDs by document identifier with scope. The handlers change
            the lists, which are kept until the server stops.
        memory_api: Storage for memories that replaces the one of the process
        prompt_registry: Registry for prompt templates that replaces the one of the process
        handoff_bundle_registry: Storage for handoff bundles that replaces the one of the process
    """

    compressor: ReadOnly[SemanticCompressor]
    blind_spot_detector: ReadOnly[BlindSpotDetector]
    halo_detector: ReadOnly[HaloEffectDetector]

    context_window_adapter: ReadOnly[ContextWindowAdapter]
    multilevel_encoder: ReadOnly[MultiLevelSemanticEncoder]

    focus_manager: ReadOnly[FocusManager]

    persistence: ReadOnly[PersistenceManager]
    resource_manager: ReadOnly[ResourceManager]

    sync_manager: ReadOnly[FileSyncManager]
    version_manager: ReadOnly[VersionManager]
    path_validator: ReadOnly[PathValidator]

    ace_framework: ReadOnly[ACEFramework]
    ace_contexts: ReadOnly["ACEContextManager"]

    validate_file_id: ReadOnly[Callable[[str, bool], None]]
    validate_node_ids: ReadOnly[Callable[[list[str]], None]]
    validate_token_count: ReadOnly[Callable[[int, int | None], None]]
    save_file_sync_metadata: ReadOnly[Callable[[], None]]

    tool_profile: ReadOnly[str]
    enabled_tool_names: ReadOnly[list[str]]
    retrieval_history: ReadOnly[dict[str, list[str]]]
    memory_api: NotRequired[ReadOnly["MemoryAPI"]]
    prompt_registry: NotRequired[ReadOnly["PromptRegistry"]]
    handoff_bundle_registry: NotRequired[ReadOnly["HandoffBundleRegistry"]]


class ToolArguments(TypedDict, total=False):
    """Arguments that several tools have in common. The tool schemas describe them in detail."""

    text: str
    file_id: str
    file_path: str | None
    metadata: dict[str, Any] | None
    workspace_id: str
    user_id: str
    agent_id: str
    session_id: str

    node_ids: list[str]
    fidelity: str

    query: str
    top_k: int

    target_tokens: int
    query_priority: float
    metadata_priority: float

    user_message: str
    system_preamble: str | None
    context_budget: int
    include_preamble: bool

    context_id: str
    bullet_points: list[str]
    playbook_topic: str


FileID = str
NodeID = str
ChunkID = str
ContextID = str
MessageID = str

HandlerFunction = Callable[[dict[str, Any], HandlerContext], str]
