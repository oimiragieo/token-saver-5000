"""Help texts of the tools for models, provider caches and prompt templates."""

from typing import Any

from .model_handlers import (
    get_cache_compatibility_output_fields,
    get_cache_diagnostic_output_fields,
    get_cache_telemetry_output_fields,
    get_model_output_fields,
)
from .prompt_handlers import (
    get_prompt_audit_output_fields,
    get_prompt_compare_output_fields,
    get_prompt_deploy_output_fields,
    get_prefix_collision_output_fields,
    get_prompt_output_fields,
    get_prompt_render_output_fields,
)

HELP_TEXTS: dict[str, dict[str, Any]] = {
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
                    "variables": {"language": "Python", "diff": "print('hi')"},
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
}
