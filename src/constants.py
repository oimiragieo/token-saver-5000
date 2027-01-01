"""Default values and limits. Many can be changed with environment variables."""

import logging
import os

from . import __version__

# --- Embedding models ---

DEFAULT_TEXT_MODEL = os.environ.get("DEFAULT_TEXT_MODEL", "BAAI/bge-small-en-v1.5")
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
    """Resolve the semantic-chunking boundary threshold for ``model_name``.

    Resolution order:
      1. the ``SEMANTIC_CHUNK_BOUNDARY_THRESHOLD`` environment variable
      2. the value for the model in ``_SEMANTIC_CHUNK_BOUNDARY_THRESHOLDS``
      3. ``_DEFAULT_SEMANTIC_CHUNK_BOUNDARY_THRESHOLD``

    Args:
        model_name: Active text embedding model id (e.g. ``DEFAULT_TEXT_MODEL``).

    Returns:
        Boundary similarity threshold in ``[0.0, 1.0]``.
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


# Measured with the documents and questions in tests/fixtures: the best similarity
# of a question to the document that answers it, and to documents on other subjects.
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


# --- Semantic compression parameters ---

SIMILARITY_THRESHOLD = 0.75
"""
Minimum cosine similarity (0.0 to 1.0) for an edge in the semantic graph.

A higher value gives a sparser graph. A lower value also connects weakly related nodes.
"""

SKELETON_RATIO = 0.2
"""
Fraction of nodes (0.0 to 1.0) that the skeleton shows in full.

A higher value keeps more context and compresses less. 0.2 shows one node in five.
"""

DEFAULT_CHUNK_SIZE = 512
"""
Maximum number of tokens in one chunk.

512 tokens hold a few paragraphs and match the input length of common embedding models.
"""

# --- AFM parameters ---

AFM_TAU_HIGH = 0.45
"""Score from which AFM (Adaptive Focus Memory) includes a message verbatim."""

AFM_TAU_MID = 0.25
"""
Score from which AFM includes a compressed version of a message.

Messages below this score are reduced to a short placeholder.
"""

AFM_HALF_LIFE = 12
"""Number of turns after which the recency weight of a message falls to one half."""

# --- Resource limits ---

MAX_TEXT_LENGTH_BYTES = int(os.getenv("MAX_TEXT_LENGTH_BYTES", str(1_000_000)))
"""
Maximum size in bytes of the text that one ingest request may contain.

The limit keeps a single request from exhausting memory. The MAX_TEXT_LENGTH_BYTES environment
variable changes it.
"""

if MAX_TEXT_LENGTH_BYTES < 1000:
    raise ValueError("MAX_TEXT_LENGTH_BYTES must be >= 1000")

MAX_TOTAL_STORAGE_MB = 1024.0
"""Maximum storage in megabytes for all documents together. It keeps disk usage bounded."""

MAX_DOCUMENTS = 1000
"""Maximum number of stored documents. It bounds the memory used for document metadata."""

MAX_MEMORY_MB = 2048.0
"""
Maximum memory in megabytes for the server process.

2 GB leaves room for other programs on a typical developer machine.
"""

# --- Context window management ---

MAX_CONTEXT_TOKENS = 100_000
"""
Default context window in tokens.

The value is below the window of most current models, so that output fits when the model is
unknown.
"""

DEFAULT_ADAPT_MAX_TOKENS = 100_000
"""Default max_tokens for the adapt_to_context_window tool. It equals MAX_CONTEXT_TOKENS."""

# --- Validation thresholds ---

MIN_TEXT_LENGTH = 1
"""Minimum number of characters in a document. An empty document has nothing to compress."""

MIN_TOKEN_BUDGET = 1
"""Minimum token budget for an AFM context. No context fits in zero tokens."""

RESOURCE_WARN_THRESHOLD = 0.8
"""
Fraction of a resource limit from which a warning is logged.

At 0.8, users can free space before the limit rejects a request.
"""

# --- Fidelity level token budgets ---

FIDELITY_ABSTRACT_TOKENS = 10
"""Approximate tokens per node at ABSTRACT fidelity: a one-sentence summary."""

FIDELITY_OUTLINE_TOKENS = 30
"""Approximate tokens per node at OUTLINE fidelity: summary and section markers."""

FIDELITY_STRUCTURE_TOKENS = 50
"""Approximate tokens per node at STRUCTURE fidelity: headers and key entities."""

FIDELITY_DETAILED_TOKENS = 100
"""Approximate tokens per node at DETAILED fidelity: summary, entities and key excerpts."""

# --- File sync & versioning ---

DEFAULT_DIFF_CONTEXT_LINES = 3
"""Number of context lines around each change in a unified diff. Git uses the same default."""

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

MAX_ACE_CONTEXTS = int(os.getenv("MAX_ACE_CONTEXTS", "100"))
"""
Maximum number of ACE (Agentic Context Engineering) contexts kept for each account.

The least recently used context is evicted first, so a long-running server does not grow without a
limit. The MAX_ACE_CONTEXTS environment variable changes the limit.
"""

if MAX_ACE_CONTEXTS < 1:
    raise ValueError("MAX_ACE_CONTEXTS must be >= 1")

# Limits for the in-memory registries. Each registry evicts its oldest entry when it is full,
# so a long-running server does not grow without a limit.

MAX_MEMORY_ENTRIES = int(os.getenv("MAX_MEMORY_ENTRIES", "1000"))
if MAX_MEMORY_ENTRIES < 1:
    raise ValueError("MAX_MEMORY_ENTRIES must be >= 1")

MAX_PROMPT_TEMPLATES = int(os.getenv("MAX_PROMPT_TEMPLATES", "500"))
if MAX_PROMPT_TEMPLATES < 1:
    raise ValueError("MAX_PROMPT_TEMPLATES must be >= 1")

MAX_CONNECTOR_FEEDS = int(os.getenv("MAX_CONNECTOR_FEEDS", "200"))
if MAX_CONNECTOR_FEEDS < 1:
    raise ValueError("MAX_CONNECTOR_FEEDS must be >= 1")

MAX_DATASETS = int(os.getenv("MAX_DATASETS", "200"))
if MAX_DATASETS < 1:
    raise ValueError("MAX_DATASETS must be >= 1")

MAX_EXPERIMENT_RUNS = int(os.getenv("MAX_EXPERIMENT_RUNS", "1000"))
if MAX_EXPERIMENT_RUNS < 1:
    raise ValueError("MAX_EXPERIMENT_RUNS must be >= 1")

MAX_SAVINGS_TRACKERS = int(os.getenv("MAX_SAVINGS_TRACKERS", "500"))
if MAX_SAVINGS_TRACKERS < 1:
    raise ValueError("MAX_SAVINGS_TRACKERS must be >= 1")

# Limits for the evidence, handoff and replay stores, which also evict the oldest entry. The
# evidence store is a hash chain. Each bundle refers only to the bundle before it, so the remaining
# chain stays verifiable.
MAX_EVIDENCE_BUNDLES = int(os.getenv("MAX_EVIDENCE_BUNDLES", "1000"))
if MAX_EVIDENCE_BUNDLES < 1:
    raise ValueError("MAX_EVIDENCE_BUNDLES must be >= 1")

MAX_HANDOFF_BUNDLES = int(os.getenv("MAX_HANDOFF_BUNDLES", "500"))
if MAX_HANDOFF_BUNDLES < 1:
    raise ValueError("MAX_HANDOFF_BUNDLES must be >= 1")

MAX_REPLAY_LOG_ENTRIES = int(os.getenv("MAX_REPLAY_LOG_ENTRIES", "1000"))
if MAX_REPLAY_LOG_ENTRIES < 1:
    raise ValueError("MAX_REPLAY_LOG_ENTRIES must be >= 1")

# --- Logging ---

LOG_LEVEL_DEFAULT = "INFO"
"""Default logging level: DEBUG, INFO, WARNING, ERROR or CRITICAL."""

# --- Version information ---

VERSION = __version__
"""Installed version of the package."""

VERSION_STRING = f"Token Saver 5000 v{VERSION}"
"""Product name and version for logs and display."""

# --- Tool result formatting ---

TOOL_RESULT_SOFT_LIMIT_CHARS = int(os.getenv("TOOL_RESULT_SOFT_LIMIT", "40000"))
"""
Size in characters from which a tool result loses its debug metadata.

40,000 leaves room for JSON escaping below the 50,000 characters that Claude Code accepts. The
TOOL_RESULT_SOFT_LIMIT environment variable changes the limit.
"""

TOOL_RESULT_HARD_LIMIT_CHARS = int(os.getenv("TOOL_RESULT_HARD_LIMIT", "49000"))
"""
Size in characters from which a tool result is truncated or split into pages.

49,000 stays below the 50,000 characters that Claude Code accepts. The TOOL_RESULT_HARD_LIMIT
environment variable changes the limit.
"""

TOOL_RESULT_PREVIEW_CHARS = int(os.getenv("TOOL_RESULT_PREVIEW", "2000"))
"""
Number of characters shown in the preview of a paginated result.

The TOOL_RESULT_PREVIEW environment variable changes the number.
"""

# --- Known model context windows ---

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

# --- Compression profiles ---

COMPRESSION_PROFILES = {
    "minimal": {
        "skeleton_ratio": 0.05,
        "fidelity": "ABSTRACT",
        "chunk_size": 256,
        "description": "Maximum compression, navigation only",
    },
    "summary": {
        "skeleton_ratio": 0.15,
        "fidelity": "OUTLINE",
        "chunk_size": 512,
        "description": "Quick overview, fits in compacted context",
    },
    "balanced": {
        "skeleton_ratio": 0.20,
        "fidelity": "STRUCTURE",
        "chunk_size": 512,
        "description": "Default, good for most tasks",
    },
    "detailed": {
        "skeleton_ratio": 0.50,
        "fidelity": "DETAILED",
        "chunk_size": 1024,
        "description": "Code review, deep analysis",
    },
    "full": {
        "skeleton_ratio": 0.80,
        "fidelity": "RAW",
        "chunk_size": 2048,
        "description": "Near-original, minimal compression",
    },
}
"""
Named presets of the skeleton ratio and the fidelity level. ``chunk_size`` is not used.

Explicit arguments take precedence over the values of a profile.
"""

# --- MIG scoring parameters ---

MIG_DEFAULT_LAMBDA = float(os.getenv("MIG_DEFAULT_LAMBDA", "0.5"))
"""
Weight (0.0 to 1.0) of the redundancy penalty in Marginal Information Gain scoring.

0.5 gives relevance and redundancy the same weight, as in the COMI paper (arXiv 2602.01719). The
MIG_DEFAULT_LAMBDA environment variable changes the weight.
"""

# --- Quality predictor weights ---

QUALITY_ENTITY_WEIGHT = float(os.getenv("QUALITY_ENTITY_WEIGHT", "0.4"))
"""
Weight of retained entities in the quality prediction.

Entities carry the largest weight because a lost name or number is hard to recover from context.
"""

QUALITY_COVERAGE_WEIGHT = float(os.getenv("QUALITY_COVERAGE_WEIGHT", "0.3"))
"""Weight of sentence coverage in the quality prediction."""

QUALITY_RELEVANCE_WEIGHT = float(os.getenv("QUALITY_RELEVANCE_WEIGHT", "0.3"))
"""
Weight of query relevance in the quality prediction. Coverage takes its place when there is no
query.
"""

_RRF_K = int(os.getenv("_RRF_K", "60"))
"""
Constant k of Reciprocal Rank Fusion (Cormack, Clarke and Buettcher, SIGIR 2009).

60 is the value used in the paper. A smaller k favors the first results of each ranking and a
larger k flattens the difference. The _RRF_K environment variable changes it.
"""

# Optional reranking of search results with a cross-encoder, disabled by default. When enabled,
# search reads RERANK_POOL_SIZE candidates and the model in cross_encoder_scorer orders them
# before the result is cut to top_k.
RERANK_ENABLED = os.getenv("GOTCONTEXT_RERANK_ENABLED", "0").strip() == "1"
RERANK_POOL_SIZE = int(os.getenv("GOTCONTEXT_RERANK_POOL_SIZE", "50"))

# Optional splitting of JSON arrays, JSON Lines and CSV files at record boundaries, disabled by
# default. Records then become separate nodes that search can find. Without it, the text chunker
# can place many records in one node that the skeleton hides.
STRUCTURED_CHUNKING_ENABLED = os.getenv("GOTCONTEXT_STRUCTURED_CHUNKING", "0").strip() == "1"

SEARCH_RANKINGS = frozenset({"vector", "hybrid", "auto"})


def search_ranking_from_env() -> str:
    """Return the configured ranking, or dense ranking when the value is unknown."""
    ranking = os.getenv("GOTCONTEXT_SEARCH_RANKING", "vector").lower().strip() or "vector"
    if ranking not in SEARCH_RANKINGS:
        logging.getLogger(__name__).warning(
            "GOTCONTEXT_SEARCH_RANKING=%r is not one of %s; using 'vector'",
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
- "auto" (experimental): like "hybrid" when the query contains a number, an identifier or a quoted phrase,
  otherwise like "vector".
"""
