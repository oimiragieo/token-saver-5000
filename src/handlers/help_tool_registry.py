"""Help texts that tool_help returns: parameters, output fields, examples and tips."""

from typing import Any, Dict

from .compression_handlers import (
    get_ingest_context_output_fields,
    get_read_skeleton_output_fields,
    get_recommend_fidelity_output_fields,
    get_search_semantic_output_fields,
)
from .bundle_handlers import get_bundle_output_fields
from .connector_handlers import get_connector_output_fields
from .experiment_handlers import get_dataset_output_fields, get_experiment_output_fields
from .memory_handlers import get_memory_output_fields, get_user_profile_output_fields
from .model_handlers import (
    get_cache_compatibility_output_fields,
    get_cache_diagnostic_output_fields,
    get_cache_telemetry_output_fields,
    get_model_output_fields,
)
from .multimodal_handlers import get_multimodal_output_fields
from .prompt_handlers import (
    get_prompt_audit_output_fields,
    get_prompt_compare_output_fields,
    get_prompt_deploy_output_fields,
    get_prefix_collision_output_fields,
    get_prompt_output_fields,
    get_prompt_render_output_fields,
)
from .resource_handlers import get_check_environment_output_fields
from .temporal_handlers import get_temporal_output_fields

TOOL_HELP_REGISTRY: Dict[str, Dict[str, Any]] = {
    "ingest_context": {
        "category": "Document Compression",
        "description": "Ingest a document and return its skeleton.",
        "parameters": {
            "text": "Text of the document. Pass either text or file_url.",
            "file_url": "HTTPS URL of the document. Pass either text or file_url.",
            "file_id": "Unique ID for the document (required)",
            "file_path": "Optional path of the source file, to track its changes",
            "metadata": "Optional metadata such as author, date, source and tags",
            "chunking_strategy": "Optional: auto (default), fixed or semantic",
        },
        "output_fields": get_ingest_context_output_fields(),
        "examples": [
            {
                "description": "Ingest a text",
                "args": {"text": "Your document text...", "file_id": "doc_1"},
            },
            {
                "description": "Ingest a text and track its source file",
                "args": {
                    "text": "Code content...",
                    "file_id": "main.py",
                    "file_path": "/path/to/main.py",
                },
            },
        ],
        "tips": [
            "Use a file_id that describes the document, for example 'auth_service.py'",
            "Pass file_path to detect later changes of the source file",
            "chunking_strategy=auto uses fixed chunking for structured Markdown and semantic chunking otherwise",
            "get_stats shows the metadata of a document",
        ],
        "related_tools": ["read_skeleton", "search_semantic", "modulate_region"],
    },
    "read_skeleton": {
        "category": "Document Compression",
        "description": "Return the skeleton of an ingested document.",
        "parameters": {
            "file_id": "ID of the document (required)",
            "selection_mode": "Optional: auto, baseline, query_guided or evidence_aware (default: auto)",
            "query": "Query text. Required for the modes query_guided and evidence_aware",
            "top_k": "Optional number of evidence nodes for the mode evidence_aware (default: 5)",
            "min_similarity": "Optional similarity from which evidence is sufficient (default: depends on the embedding model, 0.6 for the standard model)",
            "as_of": "Optional time, as ISO 8601 text or Unix timestamp, at which facts must be valid",
            "include_invalidated": "Optional: include invalidated facts (default: false)",
        },
        "output_fields": get_read_skeleton_output_fields(),
        "examples": [
            {"description": "Read document skeleton", "args": {"file_id": "my_doc"}},
            {
                "description": "Skeleton for a query",
                "args": {
                    "file_id": "my_doc",
                    "selection_mode": "query_guided",
                    "query": "error handling strategy",
                },
            },
            {
                "description": "Skeleton with a check of the evidence",
                "args": {
                    "file_id": "my_doc",
                    "selection_mode": "evidence_aware",
                    "query": "authentication flow",
                    "top_k": 5,
                    "min_similarity": 0.65,
                },
            },
        ],
        "tips": [
            "The skeleton shows summaries of important nodes and lists the other nodes",
            "Pass node IDs from the skeleton to modulate_region to read their content",
            "Use selection_mode=query_guided to select nodes that match your query",
            "Use selection_mode=evidence_aware to check whether the document answers your query",
            "The response contains a warning if the source file changed",
        ],
        "related_tools": ["ingest_context", "modulate_region", "check_file_sync"],
    },
    "modulate_region": {
        "category": "Document Compression",
        "description": "Return the content of nodes at the chosen level of detail.",
        "parameters": {
            "node_ids": "IDs of the nodes to return (required, unless node_id is passed)",
            "fidelity_level": "Level of detail: ABSTRACT, OUTLINE, STRUCTURE, DETAILED or RAW (default: RAW)",
        },
        "examples": [
            {
                "description": "Read two nodes in detail",
                "args": {"node_ids": ["doc_n0", "doc_n1"], "fidelity_level": "DETAILED"},
            },
            {
                "description": "Read a short summary",
                "args": {"node_ids": ["doc_n0"], "fidelity_level": "ABSTRACT"},
            },
        ],
        "tips": [
            "Use recommend_fidelity to choose a level of detail",
            "Lower levels use fewer tokens, higher levels show more detail",
            "Use search_semantic first to find relevant nodes",
        ],
        "related_tools": ["read_skeleton", "search_semantic", "recommend_fidelity"],
    },
    "search_semantic": {
        "category": "Document Compression",
        "description": "Search the ingested documents by meaning.",
        "parameters": {
            "query": "Search query (required)",
            "file_id": "Optional ID of the only document to search",
            "top_k": "Maximum number of results (default: 5)",
            "evidence_aware": "Optional: check whether the results are sufficient, and search more widely if not (default: false)",
            "min_similarity": "Optional similarity from which evidence is sufficient (default: depends on the embedding model, 0.6 for the standard model)",
            "as_of": "Optional time, as ISO 8601 text or Unix timestamp, at which facts must be valid",
            "include_invalidated": "Optional: include invalidated facts in results (default: false)",
        },
        "output_fields": get_search_semantic_output_fields(),
        "examples": [
            {"description": "Search all documents", "args": {"query": "authentication logic"}},
            {
                "description": "Search one document",
                "args": {"query": "error handling", "file_id": "auth.py", "top_k": 10},
            },
            {
                "description": "Search and check the evidence",
                "args": {
                    "query": "token refresh race condition",
                    "file_id": "auth.py",
                    "evidence_aware": True,
                    "min_similarity": 0.65,
                },
            },
        ],
        "tips": [
            "Each result has a similarity to the query and an importance (PageRank) in the document",
            "Pass file_id to search one document",
            "Set evidence_aware=true to find out whether the results are sufficient",
            "Results are ordered by similarity of meaning, not by keywords",
        ],
        "related_tools": ["modulate_region", "read_skeleton", "check_blind_spots"],
    },
    "ingest_directory": {
        "category": "Directory Ingestion",
        "description": "Ingest the files of a directory that match glob patterns.",
        "parameters": {
            "directory": "Directory to ingest (required)",
            "patterns": "Glob patterns of the files (default: ['*.py', '*.js', '*.ts'])",
            "exclude_patterns": "Patterns to exclude (default: node_modules, __pycache__, virtual environments and .git)",
            "max_files": "Maximum number of files (default: 50, maximum: 100)",
            "max_concurrent": "Number of files to ingest at the same time (default: 4, maximum: 8)",
        },
        "examples": [
            {
                "description": "Ingest Python files",
                "args": {"directory": "./src", "patterns": ["*.py"]},
            },
            {
                "description": "Exclude directories",
                "args": {
                    "directory": "./project",
                    "patterns": ["*.py", "*.js"],
                    "exclude_patterns": ["**/test/**", "**/vendor/**"],
                    "max_files": 30,
                },
            },
        ],
        "tips": [
            "The directory must be within the allowed directories",
            "The file_id is the relative path, for example 'src/main.py'",
        ],
        "related_tools": ["ingest_context", "batch_ingest_documents", "list_documents"],
    },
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
        "description": "Return one handoff bundle with its artifacts.",
        "parameters": {
            "bundle_id": "Bundle ID (required)",
        },
        "output_fields": get_bundle_output_fields(),
        "examples": [{"description": "Fetch a bundle", "args": {"bundle_id": "bundle-1"}}],
        "tips": ["Use replay_handoff_bundle to get the text of the bundle."],
        "related_tools": ["list_handoff_bundles", "replay_handoff_bundle"],
    },
    "replay_handoff_bundle": {
        "category": "Handoff Bundles",
        "description": "Return the text and the artifacts of a handoff bundle.",
        "parameters": {
            "bundle_id": "Bundle ID (required)",
        },
        "output_fields": get_bundle_output_fields(),
        "examples": [{"description": "Replay a bundle", "args": {"bundle_id": "bundle-1"}}],
        "tips": ["Pass the text to the agent or person that continues the work."],
        "related_tools": ["get_handoff_bundle", "create_handoff_bundle"],
    },
    "get_provider_profile": {
        "category": "Model Optimization",
        "description": "Return the prices, cache fields and prompt recommendations for a model.",
        "parameters": {"model": "Model ID (required)"},
        "output_fields": get_model_output_fields(),
        "examples": [
            {"description": "Inspect Claude Sonnet profile", "args": {"model": "claude-sonnet-4.6"}}
        ],
        "tips": [
            "Read the returned cache field in the responses of the provider to check prompt caching.",
        ],
        "related_tools": ["estimate_model_cost", "optimize_for_model"],
    },
    "estimate_model_cost": {
        "category": "Model Optimization",
        "description": "Estimate the cost savings for a model from the token counts before and after compression.",
        "parameters": {
            "model": "Model ID (required)",
            "original_tokens": "Original token count (required)",
            "compressed_tokens": "Compressed token count (required)",
        },
        "output_fields": get_model_output_fields(),
        "examples": [
            {
                "description": "Estimate savings for GPT-5.4",
                "args": {
                    "model": "gpt-5.4",
                    "original_tokens": 100000,
                    "compressed_tokens": 20000,
                },
            }
        ],
        "tips": [
            "The estimate uses the prices that get_provider_profile returns.",
        ],
        "related_tools": ["get_provider_profile", "optimize_for_model"],
    },
    "optimize_for_model": {
        "category": "Model Optimization",
        "description": "Recommend a level of detail, an output format, caching and a prompt structure for a model.",
        "parameters": {
            "model": "Model ID (required)",
            "text": "Typical text that you want to compress (required)",
            "use_case": "What you want to do with the text (required)",
            "num_nodes": "Expected number of nodes (required)",
            "token_budget": "Optional maximum number of tokens",
            "query_complexity": "Optional: simple, medium or complex (default: medium)",
        },
        "output_fields": get_model_output_fields(),
        "examples": [
            {
                "description": "Get recommendations for a model",
                "args": {
                    "model": "claude-opus-4.6",
                    "text": "Architecture context...",
                    "use_case": "topic_overview",
                    "num_nodes": 8,
                },
            }
        ],
        "tips": [
            "Without token_budget, the budget depends on the price and context window of the model."
        ],
        "related_tools": ["get_provider_profile", "estimate_model_cost", "recommend_fidelity"],
    },
    "assess_cache_compatibility": {
        "category": "Model Optimization",
        "description": "Check whether a provider and client report enough data to monitor prompt caching.",
        "parameters": {
            "model": "Model ID (required)",
            "harness": "API or client: anthropic_api, claude_code, openai_api, codex_cli, gemini_api or gemini_cli (required)",
            "raw_usage_available": "Whether you can read the usage data in the responses of the provider",
            "cli_stats_available": "Whether the client shows cache statistics, such as /stats in Gemini CLI",
        },
        "output_fields": get_cache_compatibility_output_fields(),
        "examples": [
            {
                "description": "Check what Codex reports about caching",
                "args": {
                    "model": "gpt-5.3-codex",
                    "harness": "codex_cli",
                    "raw_usage_available": False,
                    "cli_stats_available": True,
                },
            }
        ],
        "tips": [
            "Check the documentation of the provider and of the client. Both can prevent cache hits.",
            "Without usage data of the provider, check whether your client shows cache statistics.",
        ],
        "related_tools": [
            "get_provider_profile",
            "optimize_for_model",
            "capture_cache_telemetry",
        ],
    },
    "capture_cache_telemetry": {
        "category": "Model Optimization",
        "description": "Read the prompt cache data in a provider response and warn about cache misses.",
        "parameters": {
            "model": "Model ID (required)",
            "api_response": "Response of the provider with its usage data (required)",
            "file_id": "Optional ID of the related document",
            "prompt_id": "Optional prompt_id from render_prompt_template, to compare the result with the expected caching",
            "session_id": "Optional session ID, to combine the cache data of several turns",
            "actual_rendered_prefix": "Optional prefix that was sent to the provider, to find the cause of a cache miss",
            "expected_cache_hit": "Set to true to get a warning if there was no cache hit (default: false)",
        },
        "output_fields": get_cache_telemetry_output_fields(),
        "examples": [
            {
                "description": "Check caching in an OpenAI response",
                "args": {
                    "model": "gpt-5.4",
                    "api_response": {
                        "usage": {
                            "prompt_tokens": 500,
                            "completion_tokens": 100,
                            "prompt_tokens_details": {"cached_tokens": 300},
                        }
                    },
                    "expected_cache_hit": True,
                },
            }
        ],
        "tips": [
            "Use it directly after a provider call to notice cache misses early.",
            "Pass the prompt_id from render_prompt_template to compare the result with the expected caching.",
            "If there are no cache hits, look for IDs, timestamps and changed sections before the query.",
            "Gemini CLI shows cache data in /stats.",
        ],
        "related_tools": [
            "get_provider_profile",
            "optimize_for_model",
            "estimate_model_cost",
            "assess_cache_compatibility",
        ],
    },
    "diagnose_cache_miss": {
        "category": "Model Optimization",
        "description": "Find the cause of a cache miss by comparing the expected prefix with the prefix that was sent.",
        "parameters": {
            "prompt_id": "The prompt_id from render_prompt_template (required)",
            "model": "Model ID (required)",
            "actual_rendered_prefix": "Prefix that was sent to the provider (required)",
            "api_response": "Response of the provider with its usage data (required)",
        },
        "output_fields": get_cache_diagnostic_output_fields(),
        "examples": [
            {
                "description": "Find a UUID that caused a cache miss",
                "args": {
                    "prompt_id": "prompt-cache-abc123",
                    "model": "gpt-5.4",
                    "actual_rendered_prefix": '[system_instructions]\\nBe accurate.\\n{"id":"550e8400-e29b-41d4-a716-446655440000"}',
                    "api_response": {
                        "usage": {
                            "prompt_tokens": 500,
                            "completion_tokens": 100,
                            "prompt_tokens_details": {"cached_tokens": 0},
                        }
                    },
                },
            }
        ],
        "tips": [
            "You need the exact prefix that was sent to the provider.",
            "UUIDs and timestamps in the stable prefix are common causes of cache misses.",
        ],
        "related_tools": [
            "render_prompt_template",
            "capture_cache_telemetry",
            "audit_prompt_cacheability",
        ],
    },
    "create_prompt_template": {
        "category": "Prompt Registry",
        "description": "Create a prompt template with version 1 and an optional deployment label.",
        "parameters": {
            "name": "Unique name of the template (required)",
            "description": "Description of the template (required)",
            "system_prompt": "System prompt, which should rarely change (required)",
            "user_prompt_template": "User prompt with optional {variables} (required)",
            "variables": "Optional names of the variables in the template",
            "metadata": "Optional metadata, such as the owner",
            "deployment_label": "Optional deployment label, such as production or staging",
        },
        "output_fields": get_prompt_output_fields(),
        "examples": [
            {
                "description": "Create a code review prompt",
                "args": {
                    "name": "review-default",
                    "description": "Prompt for code reviews",
                    "system_prompt": "You are a senior reviewer.",
                    "user_prompt_template": "Review this diff for {language}: {diff}",
                    "variables": ["language", "diff"],
                    "deployment_label": "production",
                },
            }
        ],
        "tips": [
            "Put instructions that rarely change in system_prompt, so that providers can cache them",
            "Use deployment labels to keep staging and production versions apart",
        ],
        "related_tools": [
            "update_prompt_template",
            "deploy_prompt_version",
            "compare_prompt_versions",
        ],
    },
    "update_prompt_template": {
        "category": "Prompt Registry",
        "description": "Create a new version of an existing prompt template.",
        "parameters": {
            "name": "Name of the template (required)",
            "description": "Optional new description",
            "system_prompt": "Optional new system prompt",
            "user_prompt_template": "Optional new user prompt",
            "variables": "Optional new list of variables",
            "metadata": "Optional metadata to merge into the metadata of the latest version",
            "change_note": "Optional description of the change",
        },
        "output_fields": get_prompt_output_fields(),
        "examples": [
            {
                "description": "Create version 2 with another system prompt",
                "args": {
                    "name": "review-default",
                    "system_prompt": "You are a senior reviewer. Prioritize correctness over style.",
                    "change_note": "Focus reviews on bug risk",
                },
            }
        ],
        "tips": [
            "Every update creates a new version and keeps the earlier ones",
            "Use change_note to explain the purpose of a version",
        ],
        "related_tools": [
            "get_prompt_template",
            "compare_prompt_versions",
            "deploy_prompt_version",
        ],
    },
    "list_prompt_templates": {
        "category": "Prompt Registry",
        "description": "List all prompt templates with their deployment labels.",
        "parameters": {
            "include_versions": "Optional: include all versions for each template (default: false)"
        },
        "examples": [{"description": "List prompt templates", "args": {}}],
        "tips": [
            "The server creates templates from the compression presets when it starts",
            "Use include_versions=true to see the history of each template",
        ],
        "related_tools": ["get_prompt_template", "deploy_prompt_version"],
    },
    "get_prompt_template": {
        "category": "Prompt Registry",
        "description": "Return a prompt template by version or deployment label.",
        "parameters": {
            "name": "Name of the template (required)",
            "version": "Optional version number",
            "deployment_label": "Optional deployment label, such as production or staging",
        },
        "output_fields": get_prompt_output_fields(),
        "examples": [
            {"description": "Get the latest version", "args": {"name": "review-default"}},
            {
                "description": "Get the production version",
                "args": {"name": "review-default", "deployment_label": "production"},
            },
        ],
        "tips": [
            "Pass either version or deployment_label, not both",
            "The response shows which labels point to the returned version",
        ],
        "related_tools": ["list_prompt_templates", "compare_prompt_versions"],
    },
    "deploy_prompt_version": {
        "category": "Prompt Registry",
        "description": "Assign a deployment label to a version of a prompt template.",
        "parameters": {
            "name": "Name of the template (required)",
            "version": "Number of the version (required)",
            "deployment_label": "Deployment label, such as production, staging or canary (required)",
            "allow_stable_prefix_change": "Must be true to move a label to a version with a different stable prefix (default: false)",
        },
        "examples": [
            {
                "description": "Move production to version 3",
                "args": {
                    "name": "review-default",
                    "version": 3,
                    "deployment_label": "production",
                },
            }
        ],
        "output_fields": get_prompt_deploy_output_fields(),
        "tips": [
            "You can move a deployment label, but you cannot change a version",
            "If the stable prefix changes, a label that is in use moves only with allow_stable_prefix_change=true.",
            "Check stable_prefix_analysis to see whether the change invalidates cached prefixes.",
            "Use compare_prompt_versions before you move the production label",
        ],
        "related_tools": ["compare_prompt_versions", "get_prompt_template"],
    },
    "compare_prompt_versions": {
        "category": "Prompt Registry",
        "description": "Show the differences of two versions of a prompt template.",
        "parameters": {
            "name": "Name of the template (required)",
            "version_a": "Number of the first version (required)",
            "version_b": "Number of the second version (required)",
        },
        "examples": [
            {
                "description": "Compare versions 1 and 2",
                "args": {"name": "review-default", "version_a": 1, "version_b": 2},
            }
        ],
        "output_fields": get_prompt_compare_output_fields(),
        "tips": [
            "The changed fields show whether the system prompt, user prompt, variables or metadata differ",
            "The stable prefix analysis shows whether the part that providers can cache changed.",
            "Use it before you deploy a new version to production",
        ],
        "related_tools": ["update_prompt_template", "deploy_prompt_version"],
    },
    "audit_prompt_cacheability": {
        "category": "Prompt Registry",
        "description": "Check whether the order and content of prompt sections allow caching.",
        "parameters": {
            "sections": "Prompt sections in order, each with a standard name and its text (required)",
            "max_stable_prefix_chars": "Optional number of characters of the stable prefix to check for changing content",
        },
        "output_fields": get_prompt_audit_output_fields(),
        "examples": [
            {
                "description": "Check a prompt before you send it",
                "args": {
                    "sections": [
                        {"name": "system_instructions", "content": "You are a reviewer."},
                        {"name": "metadata", "content": '{"workspace_id":"acme"}'},
                        {"name": "user_query", "content": "Review this diff."},
                    ]
                },
            }
        ],
        "tips": [
            "Use the standard section names, because the check of the order depends on them.",
            "Move UUIDs and timestamps from stable sections to the metadata or the user query.",
        ],
        "related_tools": [
            "create_prompt_template",
            "get_prompt_template",
            "capture_cache_telemetry",
        ],
    },
    "render_prompt_template": {
        "category": "Prompt Registry",
        "description": "Fill in a prompt template and order its sections so that providers can cache them.",
        "parameters": {
            "name": "Name of the template (required)",
            "variables": "Values of the template variables",
            "version": "Optional version number",
            "deployment_label": "Optional deployment label, such as production or staging",
            "tool_definitions": "Optional tool definitions as text, for the stable prefix",
            "rag_context": "Optional retrieved context, placed before the sections that change",
            "few_shot_examples": "Optional list of examples",
            "chat_history": "Optional list of earlier messages",
            "metadata": "Optional metadata, placed at the end with the sections that change",
            "enforce_stability": "If true, reject a prompt whose stable prefix contains changing content",
            "max_stable_prefix_chars": "Optional number of characters of the stable prefix to check for changing content",
        },
        "output_fields": get_prompt_render_output_fields(),
        "examples": [
            {
                "description": "Render a prompt for a provider call",
                "args": {
                    "name": "review-default",
                    "variables": {"diff": "print('hi')"},
                    "metadata": {"request_id": "req-123"},
                },
            }
        ],
        "tips": [
            "Use it instead of joining the sections yourself to get an order that providers can cache.",
            "Pass the returned prompt_id to capture_cache_telemetry to check whether the provider used its cache.",
            "Use audit_prompt_cacheability to check the structure of a prompt.",
        ],
        "related_tools": [
            "create_prompt_template",
            "get_prompt_template",
            "audit_prompt_cacheability",
            "capture_cache_telemetry",
        ],
    },
    "list_prefix_collisions": {
        "category": "Prompt Registry",
        "description": "List the stable prefixes that several rendered prompts have in common.",
        "parameters": {},
        "output_fields": get_prefix_collision_output_fields(),
        "examples": [{"description": "List shared prefixes", "args": {}}],
        "tips": [
            "Templates with the same stable prefix can use the same cache entry of the provider.",
            "Use it before a deployment to see which templates share a prefix.",
        ],
        "related_tools": [
            "render_prompt_template",
            "deploy_prompt_version",
            "capture_cache_telemetry",
        ],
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
        "description": "Search the memories of a scope for words of the query.",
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
                    "source_path": "tests\\fixtures\\benchmark_corpus.json",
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
    "should_compress": {
        "category": "Resource Management",
        "description": "Estimate the tokens of a file and recommend whether to compress it, read it directly or convert it first.",
        "parameters": {
            "file_path": "Path of the file (required)",
            "content_type": "Optional: auto, prose or code (default: auto)",
        },
        "examples": [
            {"description": "Check a text file", "args": {"file_path": "C:\\project\\README.md"}},
            {
                "description": "Check a source file",
                "args": {"file_path": "C:\\project\\main.py", "content_type": "code"},
            },
        ],
        "tips": [
            "Use it before you ingest a file",
            "For binary files, the recommendation is CONVERT_THEN_COMPRESS",
        ],
        "related_tools": ["ingest_context", "check_environment", "check_context_budget"],
    },
    "check_context_budget": {
        "category": "Context Budget",
        "description": "Calculate how much of the context window is in use and recommend when to compress.",
        "parameters": {
            "current_tokens": "Number of tokens in the context (required)",
            "context_limit": "Optional size of the context window in tokens (default: 200000)",
        },
        "examples": [
            {"description": "Check the default context window", "args": {"current_tokens": 120000}},
            {
                "description": "Check a smaller context window",
                "args": {"current_tokens": 28000, "context_limit": 32000},
            },
        ],
        "tips": [
            "Use it before you add more text to the context",
            "Use advise_context for recommendations about all documents",
        ],
        "related_tools": ["adapt_to_context_window", "advise_context", "should_compress"],
    },
    "prune_by_relevance": {
        "category": "Document Compression",
        "description": "Return the IDs of the nodes of a document that are most similar to a query.",
        "parameters": {
            "doc_id": "Document ID (required)",
            "query": "Query to compare the nodes with (required)",
            "keep_ratio": "Fraction of nodes to keep (default: 0.5)",
        },
        "examples": [
            {
                "description": "Find the most relevant half",
                "args": {"doc_id": "auth_doc", "query": "token refresh flow"},
            },
        ],
        "tips": [
            "Use it when you need the nodes for one task instead of a general skeleton",
            "Pass kept_node_ids to modulate_region to read the nodes",
        ],
        "related_tools": ["read_skeleton", "search_semantic", "modulate_region"],
    },
    "get_multi_level_skeleton": {
        "category": "Document Compression",
        "description": "Return a document at three levels: headline, summary and full.",
        "parameters": {
            "doc_id": "Document ID (required)",
        },
        "examples": [
            {
                "description": "Get the three levels",
                "args": {"doc_id": "system_design_doc"},
            },
        ],
        "tips": [
            "The levels contain the top 10%, the top 30% and all nodes",
            "Use read_skeleton to select nodes for a query",
        ],
        "related_tools": ["read_skeleton", "modulate_region", "advise_context"],
    },
    "advise_context": {
        "category": "Context Budget",
        "description": "Analyze the ingested documents and recommend models, documents to remove and a compression strategy.",
        "parameters": {},
        "examples": [
            {"description": "Get recommendations for all documents", "args": {}},
        ],
        "tips": [
            "Use it after you ingest several documents",
            "Use check_context_budget to check how full the context window is",
        ],
        "related_tools": ["check_context_budget", "adapt_to_context_window", "list_documents"],
    },
    "afm_add_message": {
        "category": "AFM Dialogue",
        "description": "Add a message to the dialogue history and classify its importance.",
        "parameters": {
            "role": "Role of the author: user, assistant or system (required)",
            "content": "Text of the message (required)",
            "tool_key": "Optional key that controls whether the message is visible in the context",
        },
        "examples": [
            {
                "description": "Add a message of the user",
                "args": {"role": "user", "content": "I have a peanut allergy"},
            },
            {
                "description": "Add a response of the assistant",
                "args": {"role": "assistant", "content": "Noted, I'll remember that."},
            },
        ],
        "tips": [
            "Messages about allergies and other safety topics are classified as CRITICAL",
            "Older messages have a lower priority",
            "Use afm_build_context to get a context for a query",
        ],
        "related_tools": ["afm_build_context", "afm_get_stats", "afm_clear_history"],
    },
    "afm_build_context": {
        "category": "AFM Dialogue",
        "description": "Build a context for a query from the dialogue history within a token budget.",
        "parameters": {
            "current_query": "Query that the context is for (required)",
            "budget_tokens": "Maximum number of tokens in the context (required)",
            "system_preamble": "Optional system message at the start of the context",
        },
        "examples": [
            {
                "description": "Build context",
                "args": {"current_query": "What can I eat?", "budget_tokens": 500},
            },
        ],
        "tips": [
            "CRITICAL messages have priority, but a very small budget can still exclude them",
            "Returns the context and statistics",
        ],
        "related_tools": ["afm_add_message", "afm_get_stats"],
    },
    "ace_generate": {
        "category": "ACE Framework",
        "description": "Apply the bullets of a playbook to a task with a text template. No language model is called.",
        "parameters": {
            "task": "The task or query (required)",
            "context_id": "Optional playbook ID (default: 'default')",
            "max_steps": "Optional maximum number of steps (default: 5)",
            "top_k_bullets": "Optional number of bullets per step (default: 5)",
        },
        "examples": [
            {
                "description": "Apply the playbook to a task",
                "args": {"task": "Fix the login error", "max_steps": 1},
            },
        ],
        "tips": [
            "Add bullets with ace_grow_context first. Without bullets, the result has no steps",
            "Use ace_execute_cycle to run ace_generate, ace_reflect and ace_curate in one call",
            "Bullets are selected by similarity to the task and by confidence",
        ],
        "related_tools": ["ace_reflect", "ace_curate", "ace_execute_cycle"],
    },
    "check_file_sync": {
        "category": "File Sync",
        "description": "Check whether the source file of a document changed since it was ingested.",
        "parameters": {
            "file_id": "ID of the document (required)",
        },
        "examples": [
            {"description": "Check a document", "args": {"file_id": "main.py"}},
        ],
        "tips": [
            "Compares the modification time and the MD5 checksum",
            "The field in_sync is false if the file changed",
            "Use refresh_document to ingest the new version",
        ],
        "related_tools": ["refresh_document", "diff_cached_file", "get_version_history"],
    },
    "refresh_document": {
        "category": "File Sync",
        "description": "Ingest a document again from its source file.",
        "parameters": {
            "file_id": "ID of the document (required)",
        },
        "examples": [
            {"description": "Refresh a document", "args": {"file_id": "config.py"}},
        ],
        "tips": [
            "Requires that file_path was passed when the document was ingested",
            "Adds a version to the version history",
            "Use it when check_file_sync reports a change",
        ],
        "related_tools": ["check_file_sync", "get_version_history", "ingest_context"],
    },
    "check_blind_spots": {
        "category": "Detection",
        "description": "Check whether a response missed relevant parts of a document.",
        "parameters": {
            "file_id": "Document that the response is about (required)",
            "retrieved_nodes": "IDs of the nodes that you already read (required)",
            "ai_response": "The response that you wrote (required)",
        },
        "examples": [
            {
                "description": "Check a response",
                "args": {
                    "file_id": "manual",
                    "retrieved_nodes": ["manual_n0", "manual_n1"],
                    "ai_response": "Set the token in the configuration file.",
                },
            },
        ],
        "tips": [
            "Each result has an urgency, such as high or critical",
            "A high urgency means that the node is important and similar to the response",
            "Use it after you write a response",
        ],
        "related_tools": ["search_semantic", "detect_hallucination"],
    },
    "check_resource_health": {
        "category": "Resource Management",
        "description": "Return the use of storage and memory and the number of documents.",
        "parameters": {},
        "examples": [
            {"description": "Check the resources", "args": {}},
        ],
        "tips": [
            "Shows warnings at 80% of a limit",
            "Includes recommendations",
            "By default, the limits are 1 GB of storage and 1000 documents",
        ],
        "related_tools": ["check_environment", "list_documents", "delete_document"],
    },
    "check_environment": {
        "category": "Resource Management",
        "description": (
            "Check the environment: models, memory, cache, disk space and tool profile."
        ),
        "parameters": {},
        "output_fields": get_check_environment_output_fields(),
        "examples": [
            {"description": "Check the environment", "args": {}},
        ],
        "tips": [
            "Shows which embedding models are loaded",
            "Shows the hit rate of the cache",
            "Lists documents whose source file changed",
            "Shows the tool_profile with the active profile and the enabled_tools",
        ],
        "related_tools": ["check_resource_health", "check_file_sync"],
    },
    "recommend_fidelity": {
        "category": "Fidelity Advisor",
        "description": "Recommend a level of detail for a use case.",
        "parameters": {
            "use_case": "What you want to do, for example 'quick_summary' or 'detailed_analysis' (required)",
            "num_nodes": "Number of nodes that you want to read (required)",
            "token_budget": "Optional maximum number of tokens",
            "query_complexity": "Optional: 'simple', 'medium' or 'complex'",
        },
        "output_fields": get_recommend_fidelity_output_fields(),
        "examples": [
            {
                "description": "Get a recommendation for a summary",
                "args": {"use_case": "quick_summary", "num_nodes": 3},
            },
            {
                "description": "Get a recommendation for a token budget",
                "args": {"use_case": "question_answering", "num_nodes": 5, "token_budget": 1000},
            },
        ],
        "tips": [
            "Use it before modulate_region",
            "Returns a token estimate for the recommended level",
            "Suggests alternative levels",
        ],
        "related_tools": ["modulate_region", "search_semantic"],
    },
}


_AUTO_CATEGORY_BY_PREFIX = {
    "ace_": "ACE Framework",
    "afm_": "AFM Dialogue",
}

_AUTO_CATEGORY_BY_TOOL = {
    "adapt_to_context_window": "Document Compression",
    "batch_ingest_documents": "Batch Processing",
    "calculate_reward": "Experimental",
    "check_blind_spots": "Detection",
    "delete_document": "Document Compression",
    "detect_hallucination": "Detection",
    "diff_cached_file": "File Sync",
    "diff_reingest": "File Sync",
    "evict_stale": "Document Compression",
    "explain_compression_decision": "Visualization",
    "export_graph_graphml": "Visualization",
    "export_graph_json": "Visualization",
    "find_duplicates": "Document Compression",
    "generate_rewrite_prompt": "Document Compression",
    "generate_synthetic_tests": "Experimental",
    "get_compression_insights": "Document Compression",
    "get_compression_presets": "Document Compression",
    "get_evidence_stats": "Experimental",
    "get_stats": "Document Compression",
    "get_version_history": "File Sync",
    "ingest_directory": "Directory Ingestion",
    "ingest_multimodal": "Multimodal",
    "list_documents": "Document Compression",
    "multilevel_encode": "Document Compression",
    "multimodal_ingest": "Multimodal",
    "recommend_fidelity": "Fidelity Advisor",
    "scar_compress": "Experimental",
    "scar_get_stats": "Experimental",
    "tool_help": "Help & Documentation",
    "toon_decode": "Experimental",
    "toon_encode": "Experimental",
    "verify_compression": "Experimental",
    "visualize_graph_html": "Visualization",
}

_AUTO_RELATED_TOOLS = {
    "tool_help": ["ingest_context", "read_skeleton", "search_semantic"],
    "list_documents": ["get_stats", "delete_document", "read_skeleton"],
    "delete_document": ["list_documents", "ingest_context", "get_stats"],
    "batch_ingest_documents": ["ingest_context", "ingest_directory", "list_documents"],
    "detect_hallucination": ["search_semantic", "read_skeleton", "verify_compression"],
    "adapt_to_context_window": ["check_context_budget", "advise_context", "recommend_fidelity"],
    "multilevel_encode": ["read_skeleton", "get_multi_level_skeleton", "adapt_to_context_window"],
    "diff_cached_file": ["check_file_sync", "refresh_document", "get_version_history"],
    "diff_reingest": ["diff_cached_file", "refresh_document", "get_version_history"],
    "evict_stale": ["check_file_sync", "refresh_document", "list_documents"],
    "export_graph_json": [
        "visualize_graph_html",
        "export_graph_graphml",
        "explain_compression_decision",
    ],
    "visualize_graph_html": ["export_graph_json", "export_graph_graphml", "read_skeleton"],
    "toon_encode": ["toon_decode", "verify_compression", "create_handoff_bundle"],
    "verify_compression": ["calculate_reward", "get_evidence_stats", "read_skeleton"],
}
