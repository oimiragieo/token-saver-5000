"""Adaptive focus memory (AFM) for dialogues.

Based on "Adaptive Focus Memory for Language Models" by Christopher Cruz
(arXiv:2511.12712, CC BY 4.0). The scoring of messages differs from the paper, see
``FocusManager._calculate_relevance_score``.

Each message is included in full, as a summary or as a placeholder, depending on its
relevance, age and importance. Messages stay in chronological order and within a token
budget. Critical messages are packed before the others.
"""

import enum
import importlib.util
import logging
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
from difflib import SequenceMatcher
import time
import math
import re
import zlib
import threading

import numpy as np
import tiktoken
from .similarity import cosine_similarity
from .token_estimation import encode_document_text

from .constants import DEFAULT_TEXT_MODEL
from .embeddings import EmbeddingManager

# Check the availability without importing torch and transformers.
try:
    SENTENCE_TRANSFORMERS_AVAILABLE = importlib.util.find_spec("sentence_transformers") is not None
except ValueError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


def __getattr__(name: str) -> Any:
    """Import SentenceTransformer on first access."""
    if name == "SentenceTransformer":
        from sentence_transformers import SentenceTransformer as _ST

        globals()["SentenceTransformer"] = _ST
        return _ST
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# The application configures logging, so basicConfig is not called here.
logger = logging.getLogger("afm")


class FidelityLevel(enum.Enum):
    """Level of detail of a message in the context (Section 3.3 of the paper)."""

    FULL = "full"  # Complete message
    COMPRESSED = "compressed"  # Summary
    PLACEHOLDER = "placeholder"  # Short stub


class ImportanceLevel(enum.Enum):
    """Importance of a message (Section 3.2 of the paper)."""

    CRITICAL = "critical"  # Safety-critical, always gets the highest score
    RELEVANT = "relevant"  # Semantically relevant
    TRIVIAL = "trivial"  # Low importance


@dataclass
class Message:
    """A single dialogue turn with metadata."""

    role: str  # "user", "assistant", "system"
    content: str
    turn_index: int  # Position in the dialogue, starting at 0
    message_id: str = None

    # Computed on first use
    embedding: Optional[np.ndarray] = None
    importance: ImportanceLevel = ImportanceLevel.TRIVIAL
    relevance_score: float = 0.0
    intended_fidelity: FidelityLevel = FidelityLevel.PLACEHOLDER

    # Cached after the first use
    compressed_summary: Optional[str] = None
    placeholder_stub: Optional[str] = None

    timestamp: float = field(default_factory=time.time)

    # Key of a tool output whose visibility the context manager controls
    tool_key: Optional[str] = None
    workspace_id: str = "default"
    session_id: str = "default"

    def __post_init__(self):
        if self.message_id is None:
            self.message_id = f"msg_{self.turn_index}"


@dataclass
class AFMConfig:
    """Configuration of adaptive focus memory."""

    # Score thresholds (Section 3.3)
    tau_high: float = 0.45  # Threshold for FULL fidelity
    tau_mid: float = 0.25  # Threshold for COMPRESSED fidelity

    half_life: int = 12  # Number of turns after which the recency of a message is halved

    max_stub_tokens: int = 12
    target_compression_ratio: float = 0.33  # Length of a summary relative to the message

    embedding_model_name: str = DEFAULT_TEXT_MODEL

    # Without an implementation for language models, these options use the local heuristics.
    use_llm_importance: bool = False
    use_llm_compression: bool = False
    llm_api_key: Optional[str] = None
    llm_model: str = "gpt-4o-mini"


@dataclass
class PackingStats:
    """Statistics of a packed context."""

    total_messages: int
    full_count: int
    compressed_count: int
    placeholder_count: int
    dropped_count: int
    total_tokens: int
    budget_tokens: int
    compression_ratio: float


class TokenCounter:
    """Counts tokens with tiktoken, or estimates them from the words if it is not available."""

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name
        try:
            self.encoding = tiktoken.encoding_for_model(model_name)
        except Exception:
            try:
                self.encoding = tiktoken.get_encoding("cl100k_base")
            except Exception:
                self.encoding = None
                logger.warning("tiktoken not available, using word count fallback")

    def count(self, text: str) -> int:
        """Count tokens in text"""
        if self.encoding:
            return len(encode_document_text(self.encoding, text))
        else:
            # Assumes 1.3 tokens per word.
            return int(len(text.split()) * 1.3)


class Compressor:
    """Base class for message compressors"""

    def compress(self, content: str, target_tokens: int) -> str:
        """
        Compress message content to approximately target_tokens

        Args:
            content: Original message content
            target_tokens: Target token count

        Returns:
            Compressed summary
        """
        raise NotImplementedError


class HeuristicCompressor(Compressor):
    """Extractive compressor that runs locally."""

    def __init__(self, token_counter: TokenCounter):
        self.token_counter = token_counter

    def compress(self, content: str, target_tokens: int) -> str:
        """Keep the best sentences that fit the budget, in their original order.

        Sentences of medium length, at the beginning, or with certain keywords score higher.
        """
        sentences = []
        for chunk in content.split(". "):
            chunk = chunk.strip()
            if chunk:
                if not chunk.endswith("."):
                    chunk += "."
                sentences.append(chunk)

        if not sentences:
            return content[: target_tokens * 4]  # About 4 characters per token

        scored_sentences = []
        for i, sent in enumerate(sentences):
            tokens = self.token_counter.count(sent)

            # The score is highest at 15 tokens.
            length_score = 1.0 - abs(tokens - 15) / 30.0
            length_score = max(0.1, length_score)

            position_score = 1.0 - (i / len(sentences)) * 0.3

            keyword_boost = (
                1.2
                if any(
                    kw in sent.lower()
                    for kw in [
                        "critical",
                        "important",
                        "allergy",
                        "severe",
                        "warning",
                        "must",
                        "never",
                    ]
                )
                else 1.0
            )

            score = length_score * position_score * keyword_boost
            scored_sentences.append((score, i, sent, tokens))

        scored_sentences.sort(reverse=True, key=lambda x: x[0])

        selected = []
        current_tokens = 0
        for score, idx, sent, tokens in scored_sentences:
            if current_tokens + tokens <= target_tokens:
                selected.append((idx, sent))
                current_tokens += tokens
            if current_tokens >= target_tokens * 0.9:
                break

        selected.sort(key=lambda x: x[0])

        if not selected:
            # No sentence fits, so the first one is shortened.
            first = sentences[0]
            max_chars = target_tokens * 4
            return first[:max_chars] + "..." if len(first) > max_chars else first

        summary = " ".join(sent for _, sent in selected)

        # Joining the sentences can add tokens.
        actual_tokens = self.token_counter.count(summary)
        if actual_tokens > target_tokens:
            max_chars = target_tokens * 4
            summary = summary[:max_chars] + "..."

        return summary


class LLMCompressor(Compressor):
    """Placeholder for a compressor that uses a language model.

    It calls no model and returns the result of HeuristicCompressor.
    """

    def __init__(self, token_counter: TokenCounter, api_key: str, model: str = "gpt-4o-mini"):
        self.token_counter = token_counter
        self.api_key = api_key
        self.model = model
        logger.warning("LLMCompressor does not call a model and uses HeuristicCompressor")

    def compress(self, content: str, target_tokens: int) -> str:
        """Compress with HeuristicCompressor."""
        heuristic = HeuristicCompressor(self.token_counter)
        return heuristic.compress(content, target_tokens)


class Embedder:
    """Base class for embedding models"""

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts to embeddings"""
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    """Use sentence-transformers for embeddings"""

    def __init__(self, model_name: str = DEFAULT_TEXT_MODEL):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers not available")
        if "SentenceTransformer" not in globals():
            from sentence_transformers import SentenceTransformer as _ST  # noqa: F401
        embedding_manager = EmbeddingManager()
        self.model = embedding_manager.get_text_embedder(model_name)
        logger.info(f"Using cached SentenceTransformer: {model_name}")

    def encode(self, texts: List[str]) -> np.ndarray:
        """Return one embedding per text as an array of shape (len(texts), dimensions)."""
        return self.model.encode(texts, convert_to_numpy=True)


class HashingEmbedder(Embedder):
    """Embedder for offline use. Its vectors reflect shared words, not meaning."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        logger.warning("Using HashingEmbedder (not semantic, for offline operation only)")

    def encode(self, texts: List[str]) -> np.ndarray:
        """Return normalized word counts by hash value."""
        embeddings = []
        for text in texts:
            words = text.lower().split()
            vec = np.zeros(self.dim)
            for word in words:
                h = zlib.crc32(word.encode()) % self.dim
                vec[h] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            embeddings.append(vec)
        return np.array(embeddings)


_CRITICAL_KEYWORDS = [
    "allergy",
    "allergic",
    "severe",
    "life-threatening",
    "critical",
    "emergency",
    "danger",
    "fatal",
    "deadly",
    "poisonous",
    "toxic",
    "medical condition",
    "cannot eat",
    "cannot have",
    "avoid",
    "never",
    "must not",
    "forbidden",
]
_RELEVANT_KEYWORDS = [
    "important",
    "prefer",
    "like",
    "dislike",
    "want",
    "need",
    "requirement",
    "constraint",
    "limitation",
    "restriction",
]


def _keyword_pattern(keywords: List[str]) -> "re.Pattern[str]":
    """Match words that start with one of the keywords, for example "severely"."""
    return re.compile(r"\b(?:" + "|".join(map(re.escape, keywords)) + ")")


_CRITICAL_PATTERN = _keyword_pattern(_CRITICAL_KEYWORDS)
_RELEVANT_PATTERN = _keyword_pattern(_RELEVANT_KEYWORDS)

# Expressions that contain a critical keyword and say the opposite, or that are unrelated.
_NEGATED_KEYWORD = re.compile(
    r"\bnon[- ]?(?:critical|severe|fatal|toxic|poisonous)\b"
    r"|\bnot (?:critical|severe|fatal|deadly|toxic|poisonous|an emergency)\b"
    r"|\bnevertheless\b"
)

# Similarity from which a word counts as a misspelled keyword.
_MISSPELLING_SIMILARITY = 0.80

# English words that are this similar to a critical keyword and have another meaning, such as
# "topic" and "toxic". Found by comparing the keywords with a vocabulary of 20,000 words.
_ORDINARY_WORDS = frozenset("""
    alley anger avid critic critics dagger daly dancer dane david dead deal emerge emergence ever
    every factual fetal fever gallery lever natal nerve newer ranger ridden server severn tonic
    topic treating uncritical void voids
    """.split())


class ImportanceClassifier:
    """Classifies the importance of messages with keywords."""

    def __init__(self, use_llm: bool = False, api_key: Optional[str] = None):
        self.use_llm = use_llm
        self.api_key = api_key
        if use_llm and not api_key:
            logger.warning(
                "LLM importance classification requested but no API key, using heuristic"
            )
            self.use_llm = False

    def classify(self, message: Message) -> ImportanceLevel:
        """Return the importance of a message."""
        if self.use_llm:
            return self._classify_llm(message)
        else:
            return self._classify_heuristic(message)

    def _has_misspelled_keyword(self, words: List[str], keywords: List[str]) -> bool:
        """Find keywords despite typing errors, for example "alergy" for "allergy".

        The long parts of hyphenated keywords such as "life-threatening" are matched separately.
        Phrases are not matched.
        """
        candidates = {word for word in words if len(word) >= 4} - _ORDINARY_WORDS
        targets = [
            part
            for keyword in keywords
            if " " not in keyword
            for part in keyword.split("-")
            if len(part) >= 5
        ]
        return any(
            SequenceMatcher(None, word, target).ratio() >= _MISSPELLING_SIMILARITY
            for word in candidates
            for target in targets
        )

    def _classify_heuristic(self, message: Message) -> ImportanceLevel:
        """Classify by keywords, and by the role if no keyword matches."""
        text = _NEGATED_KEYWORD.sub(" ", message.content.lower())
        words = re.findall(r"[^\W\d_]+", text)

        if _CRITICAL_PATTERN.search(text):
            return ImportanceLevel.CRITICAL

        # Only critical keywords are matched despite typing errors, because this is slower.
        if self._has_misspelled_keyword(words, _CRITICAL_KEYWORDS):
            logger.info("Found a misspelled critical keyword in message %s", message.message_id)
            return ImportanceLevel.CRITICAL

        if _RELEVANT_PATTERN.search(text):
            return ImportanceLevel.RELEVANT

        if message.role == "system":
            return ImportanceLevel.RELEVANT

        if len(message.content.split()) < 5:
            return ImportanceLevel.TRIVIAL

        return ImportanceLevel.TRIVIAL

    def _classify_llm(self, message: Message) -> ImportanceLevel:
        """Classify with keywords, because no language model is called."""
        return self._classify_heuristic(message)


class FocusManager:
    """Keeps the history of a dialogue and builds a context from it within a token budget.

    Usage:
        manager = FocusManager(config)
        manager.add_message("user", "I have a peanut allergy")
        manager.add_message("assistant", "I will keep that in mind")
        context, stats = manager.build_context(
            current_query="What Thai food should I try?",
            budget_tokens=800
        )
    """

    def __init__(
        self,
        config: Optional[AFMConfig] = None,
        context_visibility: Optional[Any] = None,
    ):
        self.config = config or AFMConfig()
        self.context_visibility = context_visibility

        self.token_counter = TokenCounter(model_name="gpt-4o-mini")

        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.embedder = SentenceTransformerEmbedder(self.config.embedding_model_name)
            except (ImportError, OSError, RuntimeError) as exc:
                logger.warning(
                    "SentenceTransformer unavailable (%s); falling back to HashingEmbedder",
                    exc,
                )
                self.embedder = HashingEmbedder()
        else:
            self.embedder = HashingEmbedder()

        if self.config.use_llm_compression and self.config.llm_api_key:
            self.compressor = LLMCompressor(
                self.token_counter, self.config.llm_api_key, self.config.llm_model
            )
        else:
            self.compressor = HeuristicCompressor(self.token_counter)

        self.importance_classifier = ImportanceClassifier(
            use_llm=self.config.use_llm_importance, api_key=self.config.llm_api_key
        )

        self.messages: List[Message] = []
        self.turn_counter = 0

        self._lock = threading.Lock()

        logger.info(f"FocusManager initialized with config: {self.config}")

    def spawn_isolated(self) -> "FocusManager":
        """Create a FocusManager with an empty history that shares the models of this one."""
        clone = object.__new__(FocusManager)
        clone.config = self.config
        clone.context_visibility = self.context_visibility
        clone.token_counter = self.token_counter
        clone.embedder = self.embedder
        clone.compressor = self.compressor
        clone.importance_classifier = self.importance_classifier
        clone.messages = []
        clone.turn_counter = 0
        clone._lock = threading.Lock()
        return clone

    def add_message(
        self,
        role: str,
        content: str,
        metadata: Optional[Dict] = None,
        tool_key: Optional[str] = None,
        workspace_id: str = "default",
        session_id: str = "default",
    ) -> Message:
        """Add a message to the dialogue history. The method is thread-safe.

        Args:
            role: "user", "assistant", or "system"
            content: Message content
            metadata: Optional metadata dict

        Returns:
            Created Message object
        """
        if not content or not content.strip():
            raise ValueError("Message content cannot be empty or whitespace-only")
        if role not in ["user", "assistant", "system"]:
            raise ValueError(f"Invalid role: {role}. Must be 'user', 'assistant', or 'system'")

        with self._lock:
            msg = Message(
                role=role,
                content=content,
                turn_index=self.turn_counter,
                message_id=f"{role}_{self.turn_counter}",
                tool_key=tool_key,
                workspace_id=workspace_id,
                session_id=session_id,
            )

            msg.importance = self.importance_classifier.classify(msg)

            self.messages.append(msg)
            self.turn_counter += 1

            logger.debug(f"Added message {msg.message_id}: {msg.importance.value}")

            return msg

    def _embed_message(self, message: Message) -> np.ndarray:
        """Return the embedding of a message and cache it."""
        if message.embedding is None:
            message.embedding = self.embedder.encode([message.content])[0]
        return message.embedding

    def _calculate_recency_weight(self, message: Message, current_turn: int) -> float:
        """Return 0.5^(k / h) for k turns since the message and the half-life h (Section 3.2)."""
        k = current_turn - message.turn_index
        h = self.config.half_life
        weight = math.pow(0.5, k / h)
        return weight

    def _calculate_similarity(
        self, msg_embedding: np.ndarray, query_embedding: np.ndarray
    ) -> float:
        """Calculate cosine similarity between embeddings"""
        sim = cosine_similarity([msg_embedding], [query_embedding])[0][0]
        return float(sim)

    def _compute_centroid(self) -> np.ndarray:
        """Return the mean of all message embeddings."""
        embeddings = []
        for msg in self.messages:
            emb = self._embed_message(msg)
            if emb is not None:
                embeddings.append(emb)
        if not embeddings:
            return np.zeros(384)
        return np.mean(embeddings, axis=0)

    def _calculate_relevance_score(
        self,
        message: Message,
        query_embedding: np.ndarray,
        current_turn: int,
        centroid: Optional[np.ndarray] = None,
    ) -> float:
        """Score a message by uniqueness, relevance to the query and age.

            score = 0.4 * uniqueness + 0.3 * query similarity + 0.3 * recency

        Uniqueness is the cosine distance from the mean of all messages. Recency halves every
        ``config.half_life`` turns. Critical messages always score 1.0.

        Args:
            message: Message to score
            query_embedding: Embedding of current query
            current_turn: Current turn index
            centroid: Mean of all message embeddings, computed if it is not passed

        Returns:
            Relevance score in [0, 1]
        """
        if message.importance == ImportanceLevel.CRITICAL:
            return 1.0

        msg_embedding = self._embed_message(message)
        if centroid is None:
            centroid = self._compute_centroid()

        centroid_sim = self._calculate_similarity(msg_embedding, centroid)
        semantic_uniqueness = 1.0 - max(0.0, centroid_sim)

        query_sim = self._calculate_similarity(msg_embedding, query_embedding)
        query_sim = max(0.0, query_sim)

        recency = self._calculate_recency_weight(message, current_turn)

        lam_unique = 0.4
        lam_query = 0.3
        lam_recency = 0.3
        score = lam_unique * semantic_uniqueness + lam_query * query_sim + lam_recency * recency

        return min(1.0, max(0.0, score))

    def _assign_intended_fidelity(self, message: Message) -> FidelityLevel:
        """Choose the level of detail from the score and the thresholds (Section 3.3)."""
        score = message.relevance_score

        if score >= self.config.tau_high:
            return FidelityLevel.FULL
        elif score >= self.config.tau_mid:
            return FidelityLevel.COMPRESSED
        else:
            return FidelityLevel.PLACEHOLDER

    def _create_placeholder(self, message: Message) -> str:
        """Create a stub of about ``config.max_stub_tokens`` tokens with a short preview."""
        stub = f"[{message.role} turn {message.turn_index}]"

        tokens_used = self.token_counter.count(stub)
        tokens_left = self.config.max_stub_tokens - tokens_used

        if tokens_left > 3:
            preview_chars = tokens_left * 4  # About 4 characters per token
            preview = message.content[:preview_chars]
            if len(message.content) > preview_chars:
                preview += "..."
            stub += f" {preview}"

        return stub

    def _create_compressed(self, message: Message) -> str:
        """Return the summary of a message and cache it.

        The target length is the original length times ``config.target_compression_ratio``.
        """
        if message.compressed_summary is not None:
            return message.compressed_summary

        original_tokens = self.token_counter.count(message.content)
        target_tokens = max(10, int(original_tokens * self.config.target_compression_ratio))

        summary = self.compressor.compress(message.content, target_tokens)

        summary = f"[{message.role} summarized]: {summary}"

        message.compressed_summary = summary

        return summary

    def _try_add_system_preamble(
        self,
        preamble: str,
        budget_left: int,
        packed: List[Tuple[str, str]],
    ) -> int:
        """Add the system preamble to the packed messages if it fits.

        Args:
            preamble: System preamble text
            budget_left: Remaining token budget
            packed: List of packed messages (modified in-place)

        Returns:
            Remaining budget
        """
        preamble_tokens = self.token_counter.count(preamble)
        if preamble_tokens <= budget_left:
            packed.append(("system", preamble))
            return budget_left - preamble_tokens
        else:
            logger.warning("System preamble exceeds budget, skipping")
            return budget_left

    def _hidden_handle(self, message: Message) -> Optional[str]:
        """Return the short handle that stands in for a hidden tool output, if there is one."""
        if self.context_visibility is None or not message.tool_key:
            return None
        scope = {"workspace_id": message.workspace_id, "session_id": message.session_id}
        try:
            if self.context_visibility.get_handle(message.tool_key, **scope).visible:
                return None
            return self.context_visibility.render(message.tool_key, **scope)
        except (KeyError, PermissionError):
            # Nothing was registered under this key in this scope: use the message itself.
            return None

    def _try_pack_message_at_fidelity(
        self,
        message: Message,
        fidelity: FidelityLevel,
        budget_left: int,
    ) -> Tuple[Optional[Tuple[str, str]], int]:
        """Pack a message at the given level of detail if it fits.

        Args:
            message: Message to pack
            fidelity: Fidelity level to attempt (FULL, COMPRESSED, or PLACEHOLDER)
            budget_left: Remaining token budget

        Returns:
            (packed_message, tokens_used), or (None, 0) if the message does not fit.
            packed_message is a (role, content) tuple.
        """
        content = self._hidden_handle(message)
        if content is None:
            if fidelity == FidelityLevel.FULL:
                content = message.content
            elif fidelity == FidelityLevel.COMPRESSED:
                content = self._create_compressed(message)
            else:
                content = self._create_placeholder(message)

        tokens = self.token_counter.count(content)
        if tokens <= budget_left:
            return (message.role, content), tokens
        else:
            return None, 0

    def _build_packing_stats(
        self,
        messages_with_scores: List[Tuple[Message, float]],
        budget_tokens: int,
        budget_left: int,
        full_count: int,
        compressed_count: int,
        placeholder_count: int,
        dropped_count: int,
    ) -> PackingStats:
        """Create the PackingStats from the counters.

        Args:
            messages_with_scores: Original list of (Message, score) tuples
            budget_tokens: Original token budget
            budget_left: Remaining token budget after packing
            full_count: Number of messages packed at FULL fidelity
            compressed_count: Number of messages packed at COMPRESSED fidelity
            placeholder_count: Number of messages packed at PLACEHOLDER fidelity
            dropped_count: Number of messages dropped

        Returns:
            PackingStats with all values
        """
        total_tokens_used = budget_tokens - budget_left
        compression_ratio = total_tokens_used / budget_tokens if budget_tokens > 0 else 0.0

        return PackingStats(
            total_messages=len(messages_with_scores),
            full_count=full_count,
            compressed_count=compressed_count,
            placeholder_count=placeholder_count,
            dropped_count=dropped_count,
            total_tokens=total_tokens_used,
            budget_tokens=budget_tokens,
            compression_ratio=compression_ratio,
        )

    def _pack_messages(
        self,
        messages_with_scores: List[Tuple[Message, float]],
        budget_tokens: int,
        system_preamble: Optional[str] = None,
    ) -> Tuple[List[Tuple[str, str]], PackingStats]:
        """Pack messages under the token budget and return them in dialogue order.

        The budget goes to the system preamble, then the latest message, then critical
        messages, then the others by score (the newer one first when scores are equal).
        A message that does not fit at its intended level is tried at the lower levels. It is
        dropped when even the placeholder does not fit.

        Args:
            messages_with_scores: List of (Message, score) tuples
            budget_tokens: Maximum token budget
            system_preamble: Optional system message to include first

        Returns:
            (packed_messages, stats)
            packed_messages: List of (role, content) tuples
            stats: PackingStats with metrics
        """
        preamble: List[Tuple[str, str]] = []
        budget_left = budget_tokens
        if system_preamble:
            budget_left = self._try_add_system_preamble(system_preamble, budget_left, preamble)

        latest = max((message.turn_index for message, _ in messages_with_scores), default=None)

        def priority(item: Tuple[Message, float]) -> Tuple[bool, bool, float, int]:
            message, score = item
            return (
                message.turn_index != latest,
                message.importance != ImportanceLevel.CRITICAL,
                -score,
                -message.turn_index,
            )

        fallbacks = [FidelityLevel.FULL, FidelityLevel.COMPRESSED, FidelityLevel.PLACEHOLDER]
        counts = dict.fromkeys(fallbacks, 0)
        dropped_count = 0
        placed: List[Tuple[int, Tuple[str, str]]] = []
        for message, _ in sorted(messages_with_scores, key=priority):
            for fidelity in fallbacks[fallbacks.index(message.intended_fidelity) :]:
                packed_msg, tokens = self._try_pack_message_at_fidelity(
                    message, fidelity, budget_left
                )
                if packed_msg:
                    placed.append((message.turn_index, packed_msg))
                    budget_left -= tokens
                    counts[fidelity] += 1
                    break
            else:
                dropped_count += 1
                logger.debug(
                    f"Dropped message {message.message_id} (no space even for placeholder)"
                )
        placed.sort(key=lambda item: item[0])
        packed = preamble + [packed_msg for _, packed_msg in placed]

        stats = self._build_packing_stats(
            messages_with_scores,
            budget_tokens,
            budget_left,
            counts[FidelityLevel.FULL],
            counts[FidelityLevel.COMPRESSED],
            counts[FidelityLevel.PLACEHOLDER],
            dropped_count,
        )

        return packed, stats

    def build_context(
        self, current_query: str, budget_tokens: int, system_preamble: Optional[str] = None
    ) -> Tuple[List[Tuple[str, str]], PackingStats]:
        """Build the context for a query within a token budget. The method is thread-safe.

        Args:
            current_query: The current user query
            budget_tokens: Maximum tokens allowed in context
            system_preamble: Optional system message to include first

        Returns:
            (context_messages, stats)
            context_messages: List of (role, content) tuples
            stats: PackingStats
        """
        if budget_tokens <= 0:
            raise ValueError("Token budget must be positive")

        logger.info(f"Building context for query (budget: {budget_tokens} tokens)")

        # Encoding is slow and needs no shared state, so it happens outside the lock.
        query_embedding = self.embedder.encode([current_query])[0]

        with self._lock:
            current_turn = self.turn_counter
            messages_with_scores = []
            centroid = self._compute_centroid()

            for message in self.messages:
                score = self._calculate_relevance_score(
                    message, query_embedding, current_turn, centroid
                )
                message.relevance_score = score

                message.intended_fidelity = self._assign_intended_fidelity(message)

                messages_with_scores.append((message, score))

                logger.debug(
                    f"Message {message.message_id}: "
                    f"score={score:.3f}, "
                    f"importance={message.importance.value}, "
                    f"fidelity={message.intended_fidelity.value}"
                )

            context, stats = self._pack_messages(
                messages_with_scores, budget_tokens, system_preamble
            )

        logger.info(
            f"Context built: {stats.total_messages} messages → "
            f"{stats.full_count} full, {stats.compressed_count} compressed, "
            f"{stats.placeholder_count} placeholder, {stats.dropped_count} dropped | "
            f"Tokens: {stats.total_tokens}/{stats.budget_tokens} "
            f"({stats.compression_ratio:.1%} of budget used)"
        )

        return context, stats

    def clear_history(self):
        """Delete all messages of the dialogue. The method is thread-safe."""
        with self._lock:
            self.messages.clear()
            self.turn_counter = 0
        logger.info("Dialogue history cleared")

    def get_stats(self) -> Dict[str, Any]:
        """Return statistics of the dialogue. The method is thread-safe."""
        with self._lock:
            return {
                "total_messages": len(self.messages),
                "current_turn": self.turn_counter,
                "importance_breakdown": {
                    "critical": sum(
                        1 for m in self.messages if m.importance == ImportanceLevel.CRITICAL
                    ),
                    "relevant": sum(
                        1 for m in self.messages if m.importance == ImportanceLevel.RELEVANT
                    ),
                    "trivial": sum(
                        1 for m in self.messages if m.importance == ImportanceLevel.TRIVIAL
                    ),
                },
            }
