"""Help texts of the tools for memories, facts, connectors, experiments and bundles."""

from typing import Any

from .bundle_handlers import get_bundle_output_fields
from .connector_handlers import get_connector_output_fields
from .experiment_handlers import get_dataset_output_fields, get_experiment_output_fields
from .memory_handlers import get_memory_output_fields, get_user_profile_output_fields
from .multimodal_handlers import get_multimodal_output_fields
from .temporal_handlers import get_temporal_output_fields

HELP_TEXTS: dict[str, dict[str, Any]] = {
    "ingest_multimodal": {
        "category": "Multimodal",
        "description": "Ingest text, code, images, transcripts and documents with images.",
        "parameters": {
            "doc_id": "ID of the multimodal document (required)",
            "text_content": "Optional text",
            "code_content": "Optional source code",
            "code_language": "Optional programming language of the code",
            "image_paths": "Optional paths of images inside an allowed directory",
            "image_captions": "Optional caption for each path in image_paths",
            "image_ocr_text": "Optional text recognized in each image, by path",
            "audio_items": "Optional audio recordings with their transcripts",
            "document_items": "Optional documents that contain text and images",
        },
        "output_fields": get_multimodal_output_fields(),
        "examples": [
            {
                "description": "Ingest a text with code",
                "args": {
                    "doc_id": "release_brief",
                    "text_content": "Architecture and rollout notes",
                    "code_content": "def deploy():\n    return 'ok'",
                    "code_language": "python",
                },
            }
        ],
        "tips": [
            "Pass captions or recognized text for images, because a search can find them",
            "Audio recordings need a transcript. The server does not recognize speech",
            "Videos are not supported, and requests with videos are rejected",
        ],
        "related_tools": ["search_multimodal", "multimodal_ingest"],
    },
    "search_multimodal": {
        "category": "Multimodal",
        "description": "Search a multimodal document with a text, code or image query.",
        "parameters": {
            "doc_id": "ID of the multimodal document (required)",
            "query": "Required for text or code queries",
            "query_type": "Optional: text, code or image (default: text)",
            "image_query_path": "Required for image queries",
            "top_k": "Optional maximum number of results (default: 5)",
            "filter_modality": "Optional type of the results",
        },
        "output_fields": get_multimodal_output_fields(),
        "examples": [
            {
                "description": "Search a multimodal document",
                "args": {"doc_id": "release_brief", "query": "deployment checklist", "top_k": 3},
            }
        ],
        "tips": [
            "Text queries also find images by their captions and recognized text",
            "Use filter_modality=image to find only images",
        ],
        "related_tools": ["ingest_multimodal", "search_semantic"],
    },
    "create_handoff_bundle": {
        "category": "Handoff Bundles",
        "description": "Create a handoff bundle from an ingested document.",
        "parameters": {
            "file_id": "Document ID (required)",
            "query": "Optional query that selects the content of the bundle",
            "top_k": "Optional number of search results for the query (default: 5)",
            "metadata": "Optional metadata such as owner or destination",
        },
        "output_fields": get_bundle_output_fields(),
        "examples": [
            {
                "description": "Create an authentication handoff bundle",
                "args": {
                    "file_id": "auth_doc",
                    "query": "authentication flow",
                    "metadata": {"owner": "team-auth"},
                },
            }
        ],
        "tips": [
            "Pass a query if the bundle is for a specific task",
            "A bundle contains a replay text and a structured artifact",
        ],
        "related_tools": [
            "list_handoff_bundles",
            "get_handoff_bundle",
            "replay_handoff_bundle",
        ],
    },
    "list_handoff_bundles": {
        "category": "Handoff Bundles",
        "description": "List the handoff bundles of the current scope.",
        "parameters": {
            "file_id": "Optional ID of the document that the bundles were created from",
        },
        "output_fields": get_bundle_output_fields(),
        "examples": [
            {"description": "List the bundles of a workspace", "args": {"workspace_id": "acme"}}
        ],
        "tips": ["Bundles have the same scopes as documents."],
        "related_tools": ["create_handoff_bundle", "get_handoff_bundle"],
    },
    "get_handoff_bundle": {
        "category": "Handoff Bundles",
        "description": "Return the structured data of a handoff bundle.",
        "parameters": {
            "bundle_id": "Bundle ID (required)",
            "format": "json (default) or toon, which is shorter",
        },
        "output_fields": get_bundle_output_fields(),
        "examples": [{"description": "Fetch a bundle", "args": {"bundle_id": "bundle-1"}}],
        "tips": ["Use replay_handoff_bundle to get the text of the bundle."],
        "related_tools": ["list_handoff_bundles", "replay_handoff_bundle"],
    },
    "replay_handoff_bundle": {
        "category": "Handoff Bundles",
        "description": "Return the text of a handoff bundle.",
        "parameters": {
            "bundle_id": "Bundle ID (required)",
        },
        "output_fields": get_bundle_output_fields(),
        "examples": [{"description": "Replay a bundle", "args": {"bundle_id": "bundle-1"}}],
        "tips": ["Pass the text to the agent or person that continues the work."],
        "related_tools": ["get_handoff_bundle", "create_handoff_bundle"],
    },
    "add_memory": {
        "category": "Memory API",
        "description": "Store a memory for a user, agent, workspace or session.",
        "parameters": {
            "text": "Text of the memory (required)",
            "category": "Optional category (default: detected from the text)",
            "source": "Optional source, such as manual, hook or import",
            "file_id": "Optional ID of the source document",
            "metadata": "Optional structured metadata",
            "workspace_id": "Optional workspace scope",
            "user_id": "Optional user scope",
            "agent_id": "Optional agent scope",
            "session_id": "Optional session scope",
        },
        "output_fields": get_memory_output_fields(),
        "examples": [
            {
                "description": "Store a coding preference",
                "args": {
                    "text": "Prefer pytest fixtures for state isolation.",
                    "user_id": "alice",
                    "workspace_id": "acme",
                },
            }
        ],
        "tips": [
            "Use memories for preferences and decisions that apply to more than one prompt",
            "Pass scope fields to keep the memories of users and workspaces separate",
        ],
        "related_tools": ["search_memory", "list_memories", "get_user_profile"],
    },
    "search_memory": {
        "category": "Memory API",
        "description": "Return the memories of a scope that are most similar to the query.",
        "parameters": {
            "query": "Search query (required)",
            "top_k": "Optional maximum number of results (default: 5)",
            "category": "Optional category filter",
            "workspace_id": "Optional workspace scope",
            "user_id": "Optional user scope",
            "agent_id": "Optional agent scope",
            "session_id": "Optional session scope",
        },
        "output_fields": get_memory_output_fields(),
        "examples": [
            {
                "description": "Find stored test preferences",
                "args": {"query": "pytest fixtures", "user_id": "alice"},
            }
        ],
        "tips": [
            "Pass the same scope fields that you used to store the memories",
            "Pass category to find only one type of memory, such as decisions",
        ],
        "related_tools": ["add_memory", "list_memories", "summarize_user_memory"],
    },
    "list_memories": {
        "category": "Memory API",
        "description": "List the memories of a scope.",
        "parameters": {
            "category": "Optional category filter",
            "limit": "Optional maximum number of memories",
            "workspace_id": "Optional workspace scope",
            "user_id": "Optional user scope",
            "agent_id": "Optional agent scope",
            "session_id": "Optional session scope",
        },
        "output_fields": get_memory_output_fields(),
        "examples": [{"description": "List one user's memories", "args": {"user_id": "alice"}}],
        "tips": [
            "Without scope fields, only unscoped memories are listed",
            "get_user_profile uses these memories",
        ],
        "related_tools": ["search_memory", "delete_memory", "get_user_profile"],
    },
    "delete_memory": {
        "category": "Memory API",
        "description": "Delete one memory of a scope.",
        "parameters": {
            "memory_id": "Memory ID (required)",
            "workspace_id": "Optional workspace scope",
            "user_id": "Optional user scope",
            "agent_id": "Optional agent scope",
            "session_id": "Optional session scope",
        },
        "examples": [
            {"description": "Delete one memory", "args": {"memory_id": "mem_1", "user_id": "alice"}}
        ],
        "tips": [
            "A memory is deleted only if the scope fields match",
        ],
        "related_tools": ["list_memories", "add_memory"],
    },
    "summarize_user_memory": {
        "category": "Memory API",
        "description": "Summarize the preferences and topics in the memories of a user.",
        "parameters": {
            "user_id": "User ID (required)",
            "workspace_id": "Optional workspace scope",
            "agent_id": "Optional agent scope",
            "session_id": "Optional session scope",
        },
        "output_fields": get_user_profile_output_fields(),
        "examples": [
            {
                "description": "Summarize a user",
                "args": {"user_id": "alice", "workspace_id": "acme"},
            }
        ],
        "tips": [
            "Use it to give a model a short overview of the user",
        ],
        "related_tools": ["get_user_profile", "search_memory"],
    },
    "get_user_profile": {
        "category": "Personalization",
        "description": "Build the profile of a user from the stored memories.",
        "parameters": {
            "user_id": "User ID (required)",
            "workspace_id": "Optional workspace scope",
            "agent_id": "Optional agent scope",
            "session_id": "Optional session scope",
        },
        "output_fields": get_user_profile_output_fields(),
        "examples": [
            {"description": "Build a profile", "args": {"user_id": "alice", "workspace_id": "acme"}}
        ],
        "tips": [
            "The same memories always produce the same profile",
            "Store preferences with add_memory first",
        ],
        "related_tools": ["summarize_user_memory", "add_memory", "list_memories"],
    },
    "create_dataset": {
        "category": "Experiments",
        "description": "Create a dataset for experiments from test cases or from a file.",
        "parameters": {
            "name": "Dataset name (required)",
            "description": "Description of the dataset (required)",
            "cases": "Optional test cases",
            "source_path": "Optional path of a JSON file with test cases",
            "metadata": "Optional metadata",
        },
        "output_fields": get_dataset_output_fields(),
        "examples": [
            {
                "description": "Create a dataset from a file",
                "args": {
                    "name": "release-gate",
                    "description": "Test cases for releases",
                    "source_path": "tests/fixtures/benchmark_corpus.json",
                },
            }
        ],
        "tips": [
            "Run experiments with the same dataset to compare their results",
        ],
        "related_tools": ["list_datasets", "run_experiment"],
    },
    "list_datasets": {
        "category": "Experiments",
        "description": "List the datasets for experiments.",
        "parameters": {},
        "output_fields": get_dataset_output_fields(),
        "examples": [{"description": "List datasets", "args": {}}],
        "tips": [
            "The server provides a default dataset",
        ],
        "related_tools": ["create_dataset", "run_experiment"],
    },
    "run_experiment": {
        "category": "Experiments",
        "description": "Run an experiment with a dataset and store its results.",
        "parameters": {
            "dataset_name": "Name of the dataset (required)",
            "mode": "Optional mode: baseline, query_guided or evidence_aware (default: baseline)",
            "case_ids": "Optional IDs of the test cases to run",
            "similarity_threshold": "Optional similarity threshold (default: 0.75)",
            "skeleton_ratio": "Optional skeleton ratio (default: 0.2)",
            "baseline_run_id": "Optional ID of a run to compare with later",
            "metadata": "Optional metadata",
        },
        "output_fields": get_experiment_output_fields(),
        "examples": [
            {
                "description": "Run an experiment with queries",
                "args": {
                    "dataset_name": "benchmark-corpus",
                    "mode": "query_guided",
                    "case_ids": ["medium_architecture"],
                },
            }
        ],
        "tips": [
            "The results contain a summary, checks of the output and a quality score with its parts",
        ],
        "related_tools": ["get_experiment_run", "compare_experiment_runs", "list_datasets"],
    },
    "get_experiment_run": {
        "category": "Experiments",
        "description": "Return the results of an experiment.",
        "parameters": {"run_id": "ID of the run (required)"},
        "output_fields": get_experiment_output_fields(),
        "examples": [{"description": "Get the results of a run", "args": {"run_id": "exp_1"}}],
        "tips": [
            "The results contain the checks and the quality score of each test case",
        ],
        "related_tools": ["run_experiment", "compare_experiment_runs"],
    },
    "compare_experiment_runs": {
        "category": "Experiments",
        "description": "Compare the quality and token savings of two experiments.",
        "parameters": {
            "run_id_a": "ID of the first run (required)",
            "run_id_b": "ID of the second run (required)",
        },
        "output_fields": get_experiment_output_fields(),
        "examples": [
            {"description": "Compare two runs", "args": {"run_id_a": "exp_1", "run_id_b": "exp_2"}}
        ],
        "tips": [
            "Use it to check whether another mode or threshold improved the results",
        ],
        "related_tools": ["run_experiment", "get_experiment_run"],
    },
    "list_connector_types": {
        "category": "Connectors",
        "description": "List the supported connector types.",
        "parameters": {},
        "output_fields": get_connector_output_fields(),
        "examples": [{"description": "List connector types", "args": {}}],
        "tips": ["A connector feed converts exported data into documents."],
        "related_tools": ["create_connector_feed", "list_connector_feeds"],
    },
    "create_connector_feed": {
        "category": "Connectors",
        "description": "Create a connector feed, which sync_connector_feed can ingest later.",
        "parameters": {
            "name": "Feed name (required)",
            "connector_type": "Connector type: web, github, s3 or slack_export (required)",
            "config": "Exported data in the format of the connector type (required)",
            "metadata": "Optional metadata",
        },
        "output_fields": get_connector_output_fields(),
        "examples": [
            {
                "description": "Create a web feed",
                "args": {
                    "name": "docs-web",
                    "connector_type": "web",
                    "config": {
                        "pages": [
                            {"url": "https://example.com/docs", "content": "Example docs body"}
                        ]
                    },
                },
            }
        ],
        "tips": [
            "Create a feed once, then call sync_connector_feed each time you want to ingest it."
        ],
        "related_tools": ["list_connector_types", "sync_connector_feed", "get_connector_feed"],
    },
    "list_connector_feeds": {
        "category": "Connectors",
        "description": "List the connector feeds and the result of their last synchronization.",
        "parameters": {},
        "output_fields": get_connector_output_fields(),
        "examples": [{"description": "List feeds", "args": {}}],
        "tips": ["Use get_connector_feed to see the complete configuration of a feed."],
        "related_tools": ["create_connector_feed", "get_connector_feed"],
    },
    "get_connector_feed": {
        "category": "Connectors",
        "description": "Return the definition of a connector feed.",
        "parameters": {"name": "Feed name (required)"},
        "output_fields": get_connector_output_fields(),
        "examples": [{"description": "Get one feed", "args": {"name": "docs-web"}}],
        "tips": ["The stored configuration is used for every synchronization."],
        "related_tools": ["list_connector_feeds", "sync_connector_feed"],
    },
    "sync_connector_feed": {
        "category": "Connectors",
        "description": "Ingest the documents of a connector feed.",
        "parameters": {
            "name": "Feed name (required)",
            "workspace_id": "Optional workspace scope",
            "user_id": "Optional user scope",
            "agent_id": "Optional agent scope",
            "session_id": "Optional session scope",
        },
        "output_fields": get_connector_output_fields(),
        "examples": [{"description": "Sync a feed", "args": {"name": "docs-web"}}],
        "tips": [
            "The limits for the number and size of documents also apply to feeds.",
            "Pass scope fields to keep the documents of different users and workspaces separate.",
        ],
        "related_tools": ["create_connector_feed", "list_connector_feeds", "list_connector_types"],
    },
    "get_context_block": {
        "category": "Temporal Context",
        "description": "Return the skeleton of a document together with its valid facts and recent events.",
        "parameters": {
            "file_id": "Document ID (required)",
            "query": "Optional query for the skeleton",
            "as_of": "Optional reference time as ISO 8601 text or Unix timestamp",
            "max_facts": "Maximum number of facts (default: 5)",
            "limit": "Maximum number of events (default: 10)",
            "include_invalidated": "Include invalidated facts and their events (default: false)",
            "workspace_id": "Optional workspace scope",
            "user_id": "Optional user scope",
            "agent_id": "Optional agent scope",
            "session_id": "Optional session scope",
        },
        "output_fields": get_temporal_output_fields(),
        "examples": [
            {"description": "Get the context of a document", "args": {"file_id": "design_doc"}}
        ],
        "tips": [
            "Use it to add recent changes of a document to a prompt.",
        ],
        "related_tools": ["search_timeline", "list_fact_history", "invalidate_fact"],
    },
    "search_timeline": {
        "category": "Temporal Context",
        "description": "Search the events of documents, such as ingests, reads, searches and invalidations.",
        "parameters": {
            "query": "Optional text that the events contain",
            "file_id": "Optional document ID",
            "fact_id": "Optional fact ID",
            "event_types": "Optional list of event types",
            "since": "Optional start time",
            "until": "Optional end time",
            "limit": "Maximum number of events (default: 25)",
            "include_invalidated": "Include events of invalidated and replaced facts (default: true)",
            "workspace_id": "Optional workspace scope",
            "user_id": "Optional user scope",
            "agent_id": "Optional agent scope",
            "session_id": "Optional session scope",
        },
        "output_fields": get_temporal_output_fields(),
        "examples": [
            {"description": "Search the events of a document", "args": {"file_id": "design_doc"}}
        ],
        "tips": ["Use event_types to find only one type of event."],
        "related_tools": ["get_context_block", "list_fact_history"],
    },
    "list_fact_history": {
        "category": "Temporal Context",
        "description": "List the versions of the facts of a document, or of one fact.",
        "parameters": {
            "file_id": "Optional document ID",
            "fact_id": "Optional fact ID",
            "as_of": "Optional time at which the versions were valid",
            "include_invalidated": "Include invalidated versions (default: true)",
            "workspace_id": "Optional workspace scope",
            "user_id": "Optional user scope",
            "agent_id": "Optional agent scope",
            "session_id": "Optional session scope",
        },
        "output_fields": get_temporal_output_fields(),
        "examples": [
            {"description": "List the facts of a document", "args": {"file_id": "design_doc"}}
        ],
        "tips": ["Pass a fact ID to invalidate_fact to mark the fact as invalid."],
        "related_tools": ["search_timeline", "invalidate_fact", "get_context_block"],
    },
    "invalidate_fact": {
        "category": "Temporal Context",
        "description": "Mark a fact as invalid. Skeletons and searches then exclude it by default.",
        "parameters": {
            "fact_id": "ID of the fact (required)",
            "reason": "Reason why the fact is invalid (required)",
            "timestamp": "Optional time of the invalidation",
        },
        "output_fields": get_temporal_output_fields(),
        "examples": [
            {
                "description": "Invalidate an outdated fact",
                "args": {"fact_id": "design_doc_n0", "reason": "Replaced by a newer design"},
            }
        ],
        "tips": ["Invalidated facts remain in the history."],
        "related_tools": ["list_fact_history", "search_timeline", "get_context_block"],
    },
}
