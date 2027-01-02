"""Default values and limits. Many can be changed with environment variables."""

import logging
import os
from typing import Any

from . import __version__
from .env_settings import env_float, env_int

DEFAULT_TEXT_MODEL = os.environ.get("DEFAULT_TEXT_MODEL") or "BAAI/bge-small-en-v1.5"
"""
Embedding model for text, with 384 dimensions.

The DEFAULT_TEXT_MODEL environment variable selects another model.
"""

DEFAULT_CODE_MODEL = "microsoft/codebert-base"
"""
Embedding model for source code.

The embedding manager uses DEFAULT_TEXT_MODEL when this model cannot be loaded.
"""

DEFAULT_IMAGE_MODEL = "clip-ViT-B-32"
"""CLIP model that embeds images and text in the same vector space."""

# Commits of the default models on Hugging Face. With them, results stay the same when a repository
# is updated. Other models are loaded in their latest version.
_MODEL_REVISIONS = {
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    DEFAULT_CODE_MODEL: "3b0952feddeffad0063f274080e3c23d75e7eb39",
    DEFAULT_IMAGE_MODEL: "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}


def get_model_revision(model_name: str) -> str | None:
    """Return the commit of a default model on Hugging Face, or None for another model."""
    return _MODEL_REVISIONS.get(model_name)


# Cosine similarity of neighboring paragraphs below which semantic chunking starts a new chunk.
# The values differ by model because bge-small-en-v1.5 gives unrelated paragraphs a higher
# similarity than all-MiniLM-L6-v2. With a threshold that is too low, a document with several
# topics stays in one chunk. SEMANTIC_CHUNK_BOUNDARY_THRESHOLD overrides the table.
_SEMANTIC_CHUNK_BOUNDARY_THRESHOLDS = {
    "all-MiniLM-L6-v2": 0.50,
    "sentence-transformers/all-MiniLM-L6-v2": 0.50,
    "BAAI/bge-small-en-v1.5": 0.62,
    "bge-small-en-v1.5": 0.62,
}

# Models that are not in the table use the value of the default text model.
_DEFAULT_SEMANTIC_CHUNK_BOUNDARY_THRESHOLD = 0.62


def get_semantic_chunk_boundary_threshold(model_name: str | None = None) -> float:
    """Return the similarity below which semantic chunking starts a new chunk.

    The ``SEMANTIC_CHUNK_BOUNDARY_THRESHOLD`` environment variable takes precedence, unless it is
    not a number. Otherwise the value depends on the text embedding model.
    """
    env_override = os.environ.get("SEMANTIC_CHUNK_BOUNDARY_THRESHOLD")
    if env_override is not None:
        try:
            return float(env_override)
        except (TypeError, ValueError):
            pass
    if model_name and model_name in _SEMANTIC_CHUNK_BOUNDARY_THRESHOLDS:
        return _SEMANTIC_CHUNK_BOUNDARY_THRESHOLDS[model_name]
    return _DEFAULT_SEMANTIC_CHUNK_BOUNDARY_THRESHOLD


# Derived from two ranges that were measured with the documents and questions in tests/fixtures: the
# best similarity of a question to the document that answers it, and to documents on other
# subjects.
#   all-MiniLM-L6-v2:  answered 0.34-0.69, unrelated -0.02-0.12  -> 0.35
#   bge-small-en-v1.5: answered 0.64-0.84, unrelated  0.37-0.50  -> 0.60
_EVIDENCE_SIMILARITY_THRESHOLDS = {
    "all-MiniLM-L6-v2": 0.35,
    "sentence-transformers/all-MiniLM-L6-v2": 0.35,
}
_DEFAULT_EVIDENCE_SIMILARITY_THRESHOLD = 0.60


def get_evidence_similarity_threshold(model_name: str | None = None) -> float:
    """Return the cosine similarity from which a passage counts as evidence for a text."""
    return _EVIDENCE_SIMILARITY_THRESHOLDS.get(
        model_name or "", _DEFAULT_EVIDENCE_SIMILARITY_THRESHOLD
    )


DEFAULT_CHUNK_SIZE = 512
"""
Target number of tokens in one chunk.

A chunk can be longer, for example when it contains a long sentence. 512 tokens hold a few
paragraphs and match the input length of common embedding models.
"""

MAX_TEXT_LENGTH_BYTES = env_int("MAX_TEXT_LENGTH_BYTES", 1_000_000)
"""
Maximum size in bytes of the text that one ingest request may contain.

The limit keeps a single request from exhausting memory. The MAX_TEXT_LENGTH_BYTES environment
variable changes it.
"""

if MAX_TEXT_LENGTH_BYTES < 1000:
    raise ValueError("MAX_TEXT_LENGTH_BYTES must be at least 1000")

MAX_CONTEXT_TOKENS = 100_000
"""
Default context window in tokens.

The value is below the window of most current models, so that output fits when the model is
unknown.
"""

DEFAULT_VERSION_RETENTION = 10
"""
Number of versions kept for each document. The oldest versions are deleted first.

0 keeps every version, which lets storage grow without a limit.
"""

MAX_FILE_SYNC_ENTRIES = 1000
"""
Maximum number of files whose metadata FileSyncManager tracks.

The least recently used entry is evicted first, so a long-running server does not grow without a
limit. 0 removes the limit.
"""

MAX_ACE_CONTEXTS = env_int("MAX_ACE_CONTEXTS", 100)
"""
Maximum number of ACE (Agentic Context Engineering) contexts kept for each account.

The least recently used context is evicted first, so a long-running server does not grow without a
limit. The MAX_ACE_CONTEXTS environment variable changes the limit.
"""

if MAX_ACE_CONTEXTS < 1:
    raise ValueError("MAX_ACE_CONTEXTS must be at least 1")

# Limits for the in-memory registries. Each registry evicts its oldest entry when it is full,
# so a long-running server does not grow without a limit.

MAX_MEMORY_ENTRIES = env_int("MAX_MEMORY_ENTRIES", 1000)
if MAX_MEMORY_ENTRIES < 1:
    raise ValueError("MAX_MEMORY_ENTRIES must be at least 1")

MAX_PROMPT_TEMPLATES = env_int("MAX_PROMPT_TEMPLATES", 500)
if MAX_PROMPT_TEMPLATES < 1:
    raise ValueError("MAX_PROMPT_TEMPLATES must be at least 1")

MAX_CONNECTOR_FEEDS = env_int("MAX_CONNECTOR_FEEDS", 200)
if MAX_CONNECTOR_FEEDS < 1:
    raise ValueError("MAX_CONNECTOR_FEEDS must be at least 1")

MAX_DATASETS = env_int("MAX_DATASETS", 200)
if MAX_DATASETS < 1:
    raise ValueError("MAX_DATASETS must be at least 1")

MAX_EXPERIMENT_RUNS = env_int("MAX_EXPERIMENT_RUNS", 1000)
if MAX_EXPERIMENT_RUNS < 1:
    raise ValueError("MAX_EXPERIMENT_RUNS must be at least 1")

MAX_SAVINGS_TRACKERS = env_int("MAX_SAVINGS_TRACKERS", 500)
if MAX_SAVINGS_TRACKERS < 1:
    raise ValueError("MAX_SAVINGS_TRACKERS must be at least 1")

# Limits for the evidence, multimodal, handoff and replay stores, which also evict the oldest entry. The
# evidence store is a hash chain. Each bundle refers only to the bundle before it, so the remaining
# chain stays verifiable.
MAX_EVIDENCE_BUNDLES = env_int("MAX_EVIDENCE_BUNDLES", 1000)
if MAX_EVIDENCE_BUNDLES < 1:
    raise ValueError("MAX_EVIDENCE_BUNDLES must be at least 1")

MAX_MULTIMODAL_DOCUMENTS = env_int("MAX_MULTIMODAL_DOCUMENTS", 200)
if MAX_MULTIMODAL_DOCUMENTS < 1:
    raise ValueError("MAX_MULTIMODAL_DOCUMENTS must be at least 1")

MAX_HANDOFF_BUNDLES = env_int("MAX_HANDOFF_BUNDLES", 500)
if MAX_HANDOFF_BUNDLES < 1:
    raise ValueError("MAX_HANDOFF_BUNDLES must be at least 1")

MAX_REPLAY_LOG_ENTRIES = env_int("MAX_REPLAY_LOG_ENTRIES", 1000)
if MAX_REPLAY_LOG_ENTRIES < 1:
    raise ValueError("MAX_REPLAY_LOG_ENTRIES must be at least 1")

# Limits for the history of the facts in documents. The oldest events and versions are removed
# first. An event uses about 1 KB, and a version contains the text of a passage.
MAX_TIMELINE_EVENTS = env_int("MAX_TIMELINE_EVENTS", 50_000)
if MAX_TIMELINE_EVENTS < 1:
    raise ValueError("MAX_TIMELINE_EVENTS must be at least 1")

MAX_FACT_VERSIONS = env_int("MAX_FACT_VERSIONS", 20)
if MAX_FACT_VERSIONS < 1:
    raise ValueError("MAX_FACT_VERSIONS must be at least 1")

VERSION = __version__
"""Installed version of the package."""

TOOL_RESULT_SOFT_LIMIT_CHARS = env_int("TOOL_RESULT_SOFT_LIMIT", 40000)
"""
Size in characters from which a tool result loses its debug metadata.

40,000 leaves room for JSON escaping below the 50,000 characters that Claude Code accepts. The
TOOL_RESULT_SOFT_LIMIT environment variable changes the limit.
"""

TOOL_RESULT_HARD_LIMIT_CHARS = env_int("TOOL_RESULT_HARD_LIMIT", 49000)
"""
Size in characters from which a tool result is truncated or split into pages.

49,000 stays below the 50,000 characters that Claude Code accepts. The TOOL_RESULT_HARD_LIMIT
environment variable changes the limit.
"""

TOOL_RESULT_PREVIEW_CHARS = env_int("TOOL_RESULT_PREVIEW", 2000)
"""
Number of characters shown in the preview of a paginated result.

The TOOL_RESULT_PREVIEW environment variable changes the number.
"""

KNOWN_MODEL_CONTEXT_WINDOWS = {
    # Anthropic, standard context
    "claude-opus-4-6": 200_000,
    "claude-sonnet-4-6": 200_000,
    "claude-haiku-4-5": 200_000,
    "claude-opus-4-5": 200_000,
    "claude-sonnet-4-5": 200_000,
    "claude-opus-4-1": 200_000,
    "claude-opus-4": 200_000,
    "claude-sonnet-4": 200_000,
    # Anthropic, 1M context
    "claude-opus-4-6[1m]": 1_000_000,
    "claude-sonnet-4-6[1m]": 1_000_000,
    "claude-opus-4-5[1m]": 1_000_000,
    "claude-sonnet-4-5[1m]": 1_000_000,
    # OpenAI
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-4": 8_192,
    "o1": 200_000,
    "o1-mini": 128_000,
    "o3": 200_000,
    "o3-mini": 200_000,
    "o4-mini": 200_000,
    # OpenAI Codex CLI
    "gpt-5.1-codex": 200_000,
    "codex-mini": 200_000,
    # Google
    "gemini-2.0-pro": 2_000_000,
    "gemini-2.0-flash": 1_000_000,
    "gemini-1.5-pro": 2_000_000,
    "gemini-1.5-flash": 1_000_000,
    "gemini-2.5-pro": 1_048_576,
    "gemini-2.5-flash": 1_048_576,
    "gemini-3.1-pro": 1_048_576,
    "gemini-3.1-flash": 1_048_576,
    "gemini-3.1-flash-lite": 1_048_576,
    # OpenCode model names, several providers
    "claude-4-opus": 200_000,
    "claude-4-sonnet": 200_000,
    "claude-4.5-sonnet": 200_000,
    "claude-3.7-sonnet": 200_000,
    "claude-3.5-sonnet": 200_000,
    "gpt-4.1": 1_047_576,
    "gpt-4.1-mini": 200_000,
    "gpt-4.1-nano": 200_000,
    "o1-pro": 200_000,
    "gemini-2.0-flash-lite": 1_000_000,
    "groq-llama-4-scout": 512_000,
    "groq-llama-4-maverick": 512_000,
    "groq-deepseek-r1": 128_000,
    "groq-qwq": 128_000,
    "grok-3": 131_072,
    "grok-3-mini": 131_072,
    "default": 100_000,
}
"""
Context window sizes in tokens by model.

configure_for_client uses them to recommend a skeleton ratio. Unknown models use "default". The
context_window_tokens argument overrides the table.
"""

KNOWN_MODEL_COMPRESSION_TRIGGERS = {
    # Gemini CLI
    "gemini-2.5-pro": 0.50,
    "gemini-2.5-flash": 0.50,
    "gemini-3.1-pro": 0.50,
    "gemini-3.1-flash": 0.50,
    "gemini-3.1-flash-lite": 0.50,
    # Claude Code
    "claude-opus-4-6": 0.93,
    "claude-sonnet-4-6": 0.93,
    "claude-opus-4-6[1m]": 0.93,
    "claude-sonnet-4-6[1m]": 0.93,
    # Models whose clients do not compact automatically
    "gpt-4o": 1.0,
    # Codex CLI
    "gpt-5.1-codex": 0.80,
    "codex-mini": 0.80,
    "o3": 0.80,
    "o4-mini": 0.80,
    # OpenCode
    "claude-4-opus": 0.95,
    "claude-4-sonnet": 0.95,
    "claude-4.5-sonnet": 0.95,
    "claude-3.7-sonnet": 0.95,
    "claude-3.5-sonnet": 0.95,
    "gpt-4.1": 0.95,
    "gpt-4.1-mini": 0.95,
    "gpt-4.1-nano": 0.95,
    "o1-pro": 0.80,
    "groq-llama-4-scout": 0.95,
    "groq-llama-4-maverick": 0.95,
    "groq-deepseek-r1": 0.95,
    "groq-qwq": 0.95,
    "grok-3": 0.95,
    "grok-3-mini": 0.95,
    "default": 0.80,
}
"""
Fraction of the context window at which a client starts to compact its history, by model.

Clients that compact early receive a lower recommended skeleton ratio.
"""

DEFAULT_COMPRESSION_PROFILE = "balanced"
"""Profile that applies when a session has not selected one."""

COMPRESSION_PROFILES: dict[str, dict[str, Any]] = {
    "minimal": {
        "skeleton_ratio": 0.05,
        "fidelity": "ABSTRACT",
        "chunk_size": 256,
        "description": "Highest compression, for navigation in a document",
    },
    "summary": {
        "skeleton_ratio": 0.15,
        "fidelity": "OUTLINE",
        "chunk_size": 512,
        "description": "Short overview of a document",
    },
    "balanced": {
        "skeleton_ratio": 0.20,
        "fidelity": "STRUCTURE",
        "chunk_size": 512,
        "description": "Default profile for general use",
    },
    "detailed": {
        "skeleton_ratio": 0.50,
        "fidelity": "DETAILED",
        "chunk_size": 1024,
        "description": "For code review and detailed analysis",
    },
    "full": {
        "skeleton_ratio": 0.80,
        "fidelity": "RAW",
        "chunk_size": 2048,
        "description": "Lowest compression, with most of the original text",
    },
}
"""
Named presets of the skeleton ratio and the fidelity level. ``chunk_size`` is not used.

Explicit arguments take precedence over the values of a profile.
"""

MIG_DEFAULT_LAMBDA = env_float("MIG_DEFAULT_LAMBDA", 0.5)
"""
Weight (0.0 to 1.0) of the redundancy penalty in Marginal Information Gain scoring.

0.5 gives relevance and redundancy the same weight, as in the COMI paper (arXiv 2602.01719). The
MIG_DEFAULT_LAMBDA environment variable changes the weight.
"""

QUALITY_ENTITY_WEIGHT = env_float("QUALITY_ENTITY_WEIGHT", 0.4)
"""
Weight of retained entities in the quality prediction.

Entities carry the largest weight because a lost name or number is hard to recover from context.
"""

QUALITY_COVERAGE_WEIGHT = env_float("QUALITY_COVERAGE_WEIGHT", 0.3)
"""Weight of sentence coverage in the quality prediction."""

QUALITY_RELEVANCE_WEIGHT = env_float("QUALITY_RELEVANCE_WEIGHT", 0.3)
"""
Weight of query relevance in the quality prediction. Coverage takes its place when there is no
query.
"""

_RRF_K = env_int("_RRF_K", 60)
"""
Constant k of Reciprocal Rank Fusion (Cormack, Clarke and Buettcher, SIGIR 2009).

60 is the value used in the paper. A smaller k favors the first results of each ranking and a
larger k flattens the difference. The _RRF_K environment variable changes it.
"""

# Optional reranking of search results with a cross-encoder, disabled by default. When enabled,
# search reads RERANK_POOL_SIZE candidates and the model in cross_encoder_scorer orders them
# before the result is cut to top_k.
RERANK_ENABLED = os.getenv("GOTCONTEXT_RERANK_ENABLED", "0").strip() == "1"
RERANK_POOL_SIZE = env_int("GOTCONTEXT_RERANK_POOL_SIZE", 50)

# Optional splitting of JSON arrays, JSON Lines and CSV files at record boundaries, disabled by
# default. Records then become separate nodes that search can find. Without it, the text chunker
# can place many records in one node that the skeleton hides.
STRUCTURED_CHUNKING_ENABLED = os.getenv("GOTCONTEXT_STRUCTURED_CHUNKING", "0").strip() == "1"

SEARCH_RANKINGS = frozenset({"vector", "hybrid", "auto"})


def search_ranking_from_env() -> str:
    """Return the configured ranking method, or "vector" if the value is unknown."""
    ranking = os.getenv("GOTCONTEXT_SEARCH_RANKING", "vector").lower().strip() or "vector"
    if ranking not in SEARCH_RANKINGS:
        logging.getLogger(__name__).warning(
            "GOTCONTEXT_SEARCH_RANKING=%r is not one of %s. Using 'vector'.",
            ranking,
            sorted(SEARCH_RANKINGS),
        )
        return "vector"
    return ranking


SEARCH_RANKING = search_ranking_from_env()
"""
Ranking method for semantic search, read from the GOTCONTEXT_SEARCH_RANKING environment variable.

- "vector" (default): cosine similarity of the embeddings.
- "hybrid": embedding and BM25 rankings combined with Reciprocal Rank Fusion. Common words can pull
  in unrelated passages, so "vector" can suit paraphrased questions better.
- "auto" (experimental): like "hybrid" when the query contains a number, an identifier or a quoted
  phrase, otherwise like "vector".
"""
