"""Playbooks of short guidelines that change with reported results.

A generator selects the guidelines (bullets) that match a task, a reflector derives insights
from the reported outcome, and a curator adds the insights to the playbook. All texts come from
fixed templates. The module does not call a language model.

The method is based on Agentic Context Engineering (arXiv:2510.04618v1).
"""

import logging
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import numpy as np
from .similarity import cosine_similarity

from .embeddings import EmbeddingManager

logger = logging.getLogger(__name__)

# Cosine similarity above which two bullets can be duplicates
DEDUPLICATION_THRESHOLD = 0.85

# Words that can reverse a guideline. One word of each pair is enough, for example "never" and not
# "always". For other languages than English, only the most common negations are listed.
_REVERSING_WORD_RE = re.compile(
    r"^(?:never|not|no|nor|cannot|\w+n['’]t|without|only|rarely|except|unless|after|less|fewer"
    r"|nicht|kein\w*|nie|niemals|ohne|pas|jamais|sans|nunca|sin|sem|senza|niet|geen|nooit"
    r"|(?:avoid|ban|block|decreas|delet|disabl|disallow|exclud|fail|forbid|ignor|lower|prohibit"
    r"|reduc|refus|reject|remov|skip|stop)\w*|den(?:y|ied))"
)


class BulletType(Enum):
    """Types of bullets in a playbook."""

    PRINCIPLE = "principle"  # General guidance, such as "Be concise"
    STRATEGY = "strategy"  # An approach, such as "Use examples"
    TACTIC = "tactic"  # A specific technique, such as "List pros and cons"
    CONSTRAINT = "constraint"  # A strict requirement, such as "Cite a source"
    PREFERENCE = "preference"  # A preference, such as "Prefer bullet points"
    LEARNED = "learned"  # An insight from a reported outcome


@dataclass
class ACEBullet:
    """A guideline in a playbook.

    Args:
        text: The content of the bullet
        bullet_type: The type of the bullet
        embedding: Embedding of the text
        confidence: Estimated usefulness from 0.0 to 1.0
        success_count: Number of reported successes
        failure_count: Number of reported failures
        created_at: Time of creation
        updated_at: Time of the last update
        source: Origin of the bullet, such as "manual" or "seed"
        metadata: Additional data
    """

    text: str
    bullet_type: BulletType
    embedding: np.ndarray
    confidence: float = 0.5
    success_count: int = 0
    failure_count: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    source: str = "manual"
    metadata: dict[str, Any] = field(default_factory=dict)
    bullet_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def update_performance(self, success: bool, confidence_boost: float = 0.05):
        """Record a success or a failure and change the confidence.

        Args:
            success: Whether the bullet helped
            confidence_boost: Amount added to the confidence, or subtracted after a failure
        """
        if success:
            self.success_count += 1
            self.confidence = min(1.0, self.confidence + confidence_boost)
        else:
            self.failure_count += 1
            self.confidence = max(0.0, self.confidence - confidence_boost)

        self.updated_at = time.time()

    @property
    def success_rate(self) -> float:
        """Return the share of reported successes, or 0.5 without reports."""
        total = self.success_count + self.failure_count
        return self.success_count / total if total > 0 else 0.5

    @property
    def total_usage(self) -> int:
        """Return the number of reported successes and failures."""
        return self.success_count + self.failure_count

    def to_dict(self) -> dict[str, Any]:
        """Return all fields as a dictionary for storage."""
        return {
            "bullet_id": self.bullet_id,
            "text": self.text,
            "bullet_type": self.bullet_type.value,
            "confidence": self.confidence,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "success_rate": self.success_rate,
            "total_usage": self.total_usage,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "source": self.source,
            "metadata": self.metadata,
        }

    def to_display_dict(self) -> dict[str, Any]:
        """Return the bullet as a dictionary for display.

        The IDs, timestamps and embedding are omitted. They would prevent prompt caching.
        """
        return {
            "text": self.text,
            "bullet_type": self.bullet_type.value,
            "confidence": self.confidence,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "success_rate": self.success_rate,
            "total_usage": self.total_usage,
            "source": self.source,
            "metadata": self.metadata,
        }


@dataclass
class ACEContext:
    """A playbook: bullets with a version number and a history of changes.

    Args:
        bullets: Bullets by their ID
        version: Version number, which increases with every change
        delta_history: Descriptions of the changes
        created_at: Time of creation
        updated_at: Time of the last change
        metadata: Additional data
    """

    bullets: dict[str, ACEBullet] = field(default_factory=dict)
    version: int = 1
    delta_history: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    context_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def add_bullet(self, bullet: ACEBullet, delta_description: str = ""):
        """Add a bullet.

        Args:
            bullet: Bullet to add
            delta_description: Description of the change for the history
        """
        self.bullets[bullet.bullet_id] = bullet
        self.version += 1
        self.updated_at = time.time()

        self.delta_history.append(
            {
                "version": self.version,
                "operation": "add",
                "bullet_id": bullet.bullet_id,
                "description": delta_description or f"Added bullet: {bullet.text[:50]}...",
                "timestamp": self.updated_at,
            }
        )

    def update_bullet(self, bullet_id: str, updated_bullet: ACEBullet, delta_description: str = ""):
        """Replace a bullet.

        Args:
            bullet_id: ID of the bullet
            updated_bullet: New version of the bullet
            delta_description: Description of the change for the history

        Raises:
            KeyError: If the playbook does not contain the bullet
        """
        if bullet_id not in self.bullets:
            raise KeyError(f"Bullet {bullet_id} not found in context")

        old_text = self.bullets[bullet_id].text
        self.bullets[bullet_id] = updated_bullet
        self.version += 1
        self.updated_at = time.time()

        self.delta_history.append(
            {
                "version": self.version,
                "operation": "update",
                "bullet_id": bullet_id,
                "old_text": old_text,
                "new_text": updated_bullet.text,
                "description": delta_description
                or f"Updated bullet: {old_text[:30]}... -> {updated_bullet.text[:30]}...",
                "timestamp": self.updated_at,
            }
        )

    def remove_bullet(self, bullet_id: str, delta_description: str = ""):
        """Remove a bullet.

        Args:
            bullet_id: ID of the bullet
            delta_description: Description of the change for the history

        Raises:
            KeyError: If the playbook does not contain the bullet
        """
        if bullet_id not in self.bullets:
            raise KeyError(f"Bullet {bullet_id} not found in context")

        removed_text = self.bullets[bullet_id].text
        del self.bullets[bullet_id]
        self.version += 1
        self.updated_at = time.time()

        self.delta_history.append(
            {
                "version": self.version,
                "operation": "remove",
                "bullet_id": bullet_id,
                "description": delta_description or f"Removed bullet: {removed_text[:50]}...",
                "timestamp": self.updated_at,
            }
        )

    def get_bullets_by_type(self, bullet_type: BulletType) -> list[ACEBullet]:
        """Return all bullets of a type."""
        return [b for b in self.bullets.values() if b.bullet_type == bullet_type]

    def get_top_bullets(self, k: int = 10, min_confidence: float = 0.3) -> list[ACEBullet]:
        """Return the bullets with the highest confidence.

        Args:
            k: Maximum number of bullets
            min_confidence: Lowest confidence to include
        """
        filtered = [b for b in self.bullets.values() if b.confidence >= min_confidence]
        return sorted(filtered, key=lambda b: b.confidence, reverse=True)[:k]

    def get_performance_stats(self) -> dict[str, Any]:
        """Return the number of bullets and averages of their confidence and success rate."""
        if not self.bullets:
            return {
                "total_bullets": 0,
                "avg_confidence": 0.0,
                "avg_success_rate": 0.0,
                "total_usage": 0,
            }

        bullets_list = list(self.bullets.values())
        return {
            "total_bullets": len(bullets_list),
            "avg_confidence": np.mean([b.confidence for b in bullets_list]),
            "avg_success_rate": np.mean([b.success_rate for b in bullets_list]),
            "total_usage": sum(b.total_usage for b in bullets_list),
            "by_type": {
                bt.value: len([b for b in bullets_list if b.bullet_type == bt]) for bt in BulletType
            },
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the playbook as a dictionary for storage."""
        return {
            "context_id": self.context_id,
            "version": self.version,
            "bullets": {bid: bullet.to_dict() for bid, bullet in self.bullets.items()},
            "delta_history": self.delta_history[-10:],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
            "stats": self.get_performance_stats(),
        }

    def to_display_dict(self) -> dict[str, Any]:
        """Return the playbook as a dictionary for display.

        IDs and timestamps are omitted. They would prevent prompt caching.
        """
        clean_deltas = []
        for delta in self.delta_history[-10:]:
            if isinstance(delta, dict):
                clean = {k: v for k, v in delta.items() if k not in ("timestamp", "bullet_id")}
                clean_deltas.append(clean)
            else:
                clean_deltas.append(delta)

        return {
            "version": self.version,
            "bullets": {bid: bullet.to_display_dict() for bid, bullet in self.bullets.items()},
            "delta_history": clean_deltas,
            "metadata": self.metadata,
            "stats": self.get_performance_stats(),
        }


class ACEGenerator:
    """Selects the bullets for a task and fills a text template with them.

    The generator does not call a language model.

    Args:
        embedding_manager: Provides the embedding model that compares tasks and bullets
    """

    def __init__(self, embedding_manager: EmbeddingManager | None = None):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.text_model = self.embedding_manager.get_text_embedder()
        logger.info("ACEGenerator fills text templates and does not call a language model.")

    def generate_trajectory(
        self,
        task: str,
        context: ACEContext,
        max_steps: int = 5,
        top_k_bullets: int = 5,
    ) -> list[dict[str, Any]]:
        """Return steps that apply bullets to a task.

        The same bullets are selected for every step, so the steps differ only in their number.

        Args:
            task: The task or query
            context: The playbook
            max_steps: Maximum number of steps
            top_k_bullets: Number of bullets per step

        Returns:
            Steps with these keys. The list is empty if the playbook has no bullets.
            - step_number: Number of the step
            - relevant_bullets: Bullets of the step
            - reasoning: Text from the template
            - confidence: Average confidence of the bullets
        """
        logger.info("Selecting guidelines for a task of %d characters", len(task))

        task_embedding = self.text_model.encode(task, convert_to_numpy=True)

        trajectory = []

        for step in range(max_steps):
            relevant_bullets = self._find_relevant_bullets(
                task_embedding, context, top_k=top_k_bullets
            )

            if not relevant_bullets:
                logger.warning(f"No relevant bullets found at step {step}")
                break

            reasoning = self._generate_step_reasoning(task, relevant_bullets, step)

            avg_confidence = np.mean([b.confidence for b in relevant_bullets])

            trajectory.append(
                {
                    "step_number": step + 1,
                    "relevant_bullets": [b.to_dict() for b in relevant_bullets],
                    "reasoning": reasoning,
                    "confidence": float(avg_confidence),
                }
            )

        logger.info(f"Generated trajectory with {len(trajectory)} steps")
        return trajectory

    def _find_relevant_bullets(
        self, task_embedding: np.ndarray, context: ACEContext, top_k: int = 5
    ) -> list[ACEBullet]:
        """Return the bullets with the highest similarity to the task, weighted by confidence."""
        if not context.bullets:
            return []

        bullets_list = list(context.bullets.values())

        similarities = []
        for bullet in bullets_list:
            sim = cosine_similarity(task_embedding.reshape(1, -1), bullet.embedding.reshape(1, -1))[
                0, 0
            ]
            weighted_score = sim * (0.5 + 0.5 * bullet.confidence)
            similarities.append((bullet, weighted_score))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return [bullet for bullet, _ in similarities[:top_k]]

    def _generate_step_reasoning(self, task: str, bullets: list[ACEBullet], step: int) -> str:
        """Return the template text for a step, without calling a language model."""
        reasoning_parts = [f"Step {step + 1}: Applying {len(bullets)} relevant guidelines"]

        for i, bullet in enumerate(bullets, 1):
            reasoning_parts.append(
                f"  {i}. [{bullet.bullet_type.value}] {bullet.text} "
                f"(confidence: {bullet.confidence:.2f})"
            )

        logger.debug("Filling the text template of a step without calling a language model.")
        reasoning_parts.append(
            f"\nBased on these guidelines, approaching the task: {task[:100]}..."
        )

        return "\n".join(reasoning_parts)


class ACEReflector:
    """Derives insights from the confidence of the steps and the reported outcome.

    The reflector does not call a language model. The texts of the insights are templates.

    Args:
        embedding_manager: Provides the embedding model
    """

    def __init__(self, embedding_manager: EmbeddingManager | None = None):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.text_model = self.embedding_manager.get_text_embedder()

    def reflect_on_trajectory(
        self,
        trajectory: list[dict[str, Any]],
        outcome: str,
        success: bool,
    ) -> list[dict[str, Any]]:
        """Return the insights for a reported outcome.

        Args:
            trajectory: Steps returned by the generator
            outcome: Description of what happened
            success: Whether the task succeeded

        Returns:
            At most one insight with these keys. The list is empty if no step has a high
            confidence after a success, or a low confidence after a failure.
            - text: The content of the insight
            - bullet_type: Type of the bullet for the playbook
            - confidence: Initial confidence from 0.0 to 1.0
            - source: "reflection_success" or "reflection_failure"
            - reasoning: Why the insight was created

        Raises:
            ValueError: If a step has no number as "confidence"
        """
        for number, step in enumerate(trajectory, 1):
            confidence = step.get("confidence") if isinstance(step, dict) else None
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                raise ValueError(
                    f"Step {number} of the trajectory has no number as 'confidence'. "
                    "Pass the steps that ace_generate returned."
                )

        logger.info(f"Reflecting on trajectory (success={success})")

        insights = []

        if success:
            insights.extend(self._extract_success_insights(trajectory, outcome))
        else:
            insights.extend(self._extract_failure_insights(trajectory, outcome))

        logger.info(f"Extracted {len(insights)} insights from reflection")
        return insights

    def _extract_success_insights(
        self, trajectory: list[dict[str, Any]], outcome: str
    ) -> list[dict[str, Any]]:
        """Return an insight if steps with a high confidence preceded a success."""
        insights = []

        high_confidence_steps = [s for s in trajectory if s["confidence"] > 0.7]

        if high_confidence_steps:
            insight = {
                "text": f"High-confidence bullets ({len(high_confidence_steps)} steps) led to success: {outcome[:100]}",
                "bullet_type": BulletType.LEARNED.value,
                "confidence": 0.7,
                "source": "reflection_success",
                "reasoning": "Identified successful pattern in trajectory",
                "metadata": {
                    "trajectory_length": len(trajectory),
                    "high_confidence_steps": len(high_confidence_steps),
                },
            }
            insights.append(insight)

        return insights

    def _extract_failure_insights(
        self, trajectory: list[dict[str, Any]], outcome: str
    ) -> list[dict[str, Any]]:
        """Return an insight if steps with a low confidence preceded a failure."""
        insights = []

        low_confidence_steps = [s for s in trajectory if s["confidence"] < 0.4]

        if low_confidence_steps:
            insight = {
                "text": f"Low-confidence bullets ({len(low_confidence_steps)} steps) may have caused failure: {outcome[:100]}",
                "bullet_type": BulletType.LEARNED.value,
                "confidence": 0.4,
                "source": "reflection_failure",
                "reasoning": "Identified potential failure pattern in trajectory",
                "metadata": {
                    "trajectory_length": len(trajectory),
                    "low_confidence_steps": len(low_confidence_steps),
                },
            }
            insights.append(insight)

        return insights


def _is_same_guideline(a: ACEBullet, b: ACEBullet) -> bool:
    """Return whether one of two similar bullets can replace the other.

    Embeddings of opposite guidelines are also similar. Bullets are therefore kept apart if they
    differ in the order of their words, in a reversing word or in a number. Numbers are not
    compared for two learned bullets, because these describe results. A word with characters
    outside ASCII counts as a reversing word, because its meaning is not known.
    """
    words_a, words_b = (re.findall(r"\w+(?:['’]\w+)?", bullet.text.lower()) for bullet in (a, b))
    if words_a == words_b:
        return True
    counts_a, counts_b = Counter(words_a), Counter(words_b)
    different = (counts_a - counts_b) + (counts_b - counts_a)
    learned = a.bullet_type is b.bullet_type is BulletType.LEARNED
    return bool(different) and not any(
        _REVERSING_WORD_RE.fullmatch(word)
        or not word.replace("’", "'").isascii()
        or (not learned and re.search(r"\d", word))
        for word in different
    )


def add_or_merge_bullet(
    context: ACEContext, bullet: ACEBullet, threshold: float, delta_description: str
) -> bool:
    """Add a bullet, or replace its most similar duplicate in the playbook.

    The replaced bullet passes on its ID, its use counts and its time of creation. The higher
    confidence is kept.

    Args:
        context: The playbook, which is changed in place
        bullet: The new bullet
        threshold: Cosine similarity above which two bullets can be duplicates
        delta_description: Description of an added bullet for the history

    Returns:
        True if the playbook has one more bullet, False if the bullet replaced another
    """
    existing = list(context.bullets.values())
    if existing:
        similarities = cosine_similarity(
            bullet.embedding.reshape(1, -1), np.stack([other.embedding for other in existing])
        )[0]
        for index in np.argsort(-similarities, kind="stable"):
            if similarities[index] <= threshold:
                break
            similar = existing[index]
            if _is_same_guideline(similar, bullet):
                logger.info(f"Replacing a similar bullet (similarity: {similarities[index]:.3f})")
                merged = replace(
                    bullet,
                    confidence=max(similar.confidence, bullet.confidence),
                    success_count=similar.success_count,
                    failure_count=similar.failure_count,
                    created_at=similar.created_at,
                    bullet_id=similar.bullet_id,
                )
                context.update_bullet(
                    similar.bullet_id,
                    merged,
                    delta_description=f"Refined bullet based on {bullet.source}",
                )
                return False

    logger.info("Adding new bullet to context")
    context.add_bullet(bullet, delta_description=delta_description)
    return True


class ACECurator:
    """Adds insights to a playbook and replaces similar bullets.

    Bullets that contradict each other are kept.

    Args:
        embedding_manager: Provides the embedding model that compares the bullets
        deduplication_threshold: Cosine similarity above which one bullet replaces another
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager | None = None,
        deduplication_threshold: float = DEDUPLICATION_THRESHOLD,
    ):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.text_model = self.embedding_manager.get_text_embedder()
        self.deduplication_threshold = deduplication_threshold

    def curate_insights(
        self,
        context: ACEContext,
        insights: list[dict[str, Any]],
        max_bullets: int | None = None,
    ) -> ACEContext:
        """Add insights to a playbook and replace similar bullets.

        Args:
            context: The playbook, which is changed in place
            insights: Insights returned by the reflector
            max_bullets: Optional maximum number of bullets. Bullets with the lowest confidence
                are removed when there are more.

        Returns:
            The same playbook
        """
        logger.info(f"Curating {len(insights)} insights into context (v{context.version})")

        for insight in insights:
            self._integrate_insight(context, insight)

        self._deduplicate_bullets(context)

        if max_bullets and len(context.bullets) > max_bullets:
            self._prune_low_confidence_bullets(context, target_count=max_bullets)

        logger.info(
            f"Curation complete: context v{context.version} has {len(context.bullets)} bullets"
        )
        return context

    def _integrate_insight(self, context: ACEContext, insight: dict[str, Any]) -> None:
        """Add an insight, or replace the bullet that is similar to it.

        Insights come from the caller and can be incomplete. An insight without a text or with
        an unknown type is skipped with a warning, so that the others are still added.
        """
        text = insight.get("text")
        raw_bullet_type = insight.get("bullet_type")
        if not text or raw_bullet_type is None:
            logger.warning(
                "Skipping malformed insight (missing text/bullet_type): keys=%s",
                sorted(insight.keys()),
            )
            return
        try:
            bullet_type = BulletType(raw_bullet_type)
        except ValueError:
            logger.warning("Skipping insight with unrecognized bullet_type %r", raw_bullet_type)
            return
        source = insight.get("source", "reflection")
        bullet = ACEBullet(
            text=text,
            bullet_type=bullet_type,
            embedding=self.text_model.encode(text, convert_to_numpy=True),
            confidence=insight.get("confidence", 0.5),
            source=source,
            metadata=insight.get("metadata", {}),
        )
        add_or_merge_bullet(
            context, bullet, self.deduplication_threshold, f"Added insight from {source}"
        )

    def _deduplicate_bullets(self, context: ACEContext) -> None:
        """Remove the bullet with the lower confidence from each pair of duplicates."""
        if len(context.bullets) < 2:
            return

        bullets_list = list(context.bullets.values())
        to_remove: set[str] = set()

        for i in range(len(bullets_list)):
            if bullets_list[i].bullet_id in to_remove:
                continue

            for j in range(i + 1, len(bullets_list)):
                if bullets_list[j].bullet_id in to_remove:
                    continue

                sim = cosine_similarity(
                    bullets_list[i].embedding.reshape(1, -1),
                    bullets_list[j].embedding.reshape(1, -1),
                )[0, 0]

                if sim > self.deduplication_threshold and _is_same_guideline(
                    bullets_list[i], bullets_list[j]
                ):
                    if bullets_list[i].confidence >= bullets_list[j].confidence:
                        to_remove.add(bullets_list[j].bullet_id)
                        logger.info(f"Deduplicating: removing similar bullet (sim={sim:.3f})")
                    else:
                        to_remove.add(bullets_list[i].bullet_id)
                        logger.info(f"Deduplicating: removing similar bullet (sim={sim:.3f})")
                        break

        for bullet_id in to_remove:
            context.remove_bullet(bullet_id, delta_description="Removed duplicate bullet")

    def _prune_low_confidence_bullets(self, context: ACEContext, target_count: int) -> None:
        """Remove the bullets with the lowest confidence until the target count is reached."""
        if len(context.bullets) <= target_count:
            return

        bullets_sorted = sorted(context.bullets.values(), key=lambda b: b.confidence)
        num_to_remove = len(context.bullets) - target_count

        for bullet in bullets_sorted[:num_to_remove]:
            context.remove_bullet(
                bullet.bullet_id,
                delta_description=f"Pruned low-confidence bullet ({bullet.confidence:.2f})",
            )


class ACEFramework:
    """Combines the generator, the reflector and the curator.

    All texts come from templates. The framework does not call a language model.

    Args:
        embedding_manager: Provides the embedding model
        deduplication_threshold: Cosine similarity above which one bullet replaces another
        max_bullets: Maximum number of bullets in a playbook
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager | None = None,
        deduplication_threshold: float = DEDUPLICATION_THRESHOLD,
        max_bullets: int = 100,
    ):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.text_model = self.embedding_manager.get_text_embedder()
        self.generator = ACEGenerator(self.embedding_manager)
        self.reflector = ACEReflector(self.embedding_manager)
        self.curator = ACECurator(self.embedding_manager, deduplication_threshold)
        self.max_bullets = max_bullets

    def execute_ace_cycle(
        self,
        task: str,
        context: ACEContext,
        outcome: str,
        success: bool,
        max_trajectory_steps: int = 5,
    ) -> tuple[ACEContext, list[dict[str, Any]]]:
        """Select bullets, derive insights and add them to the playbook.

        Args:
            task: The task or query
            context: The playbook, which is changed in place
            outcome: Description of what happened
            success: Whether the task succeeded
            max_trajectory_steps: Maximum number of steps

        Returns:
            The playbook and the steps
        """
        logger.info("Running an ACE cycle for a task of %d characters", len(task))
        previous_version = context.version

        trajectory = self.generator.generate_trajectory(
            task=task, context=context, max_steps=max_trajectory_steps
        )

        insights = self.reflector.reflect_on_trajectory(
            trajectory=trajectory, outcome=outcome, success=success
        )

        updated_context = self.curator.curate_insights(
            context=context, insights=insights, max_bullets=self.max_bullets
        )

        logger.info(f"ACE cycle complete: v{previous_version} -> v{updated_context.version}")
        return updated_context, trajectory

    def create_initial_context(
        self, initial_bullets: list[tuple[str, BulletType]] | None = None
    ) -> ACEContext:
        """Create a playbook.

        Args:
            initial_bullets: Optional pairs of text and type for the first bullets
        """
        context = ACEContext()

        if initial_bullets:
            for text, bullet_type in initial_bullets:
                embedding = self.text_model.encode(text, convert_to_numpy=True)
                bullet = ACEBullet(
                    text=text,
                    bullet_type=bullet_type,
                    embedding=embedding,
                    confidence=0.5,
                    source="seed",
                )
                context.add_bullet(bullet, delta_description="Added seed bullet")

        logger.info(f"Created new ACE context with {len(context.bullets)} seed bullets")
        return context
