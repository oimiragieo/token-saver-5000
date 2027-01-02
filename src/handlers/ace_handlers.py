"""Handlers for the ACE playbook tools.

A playbook is a list of short guidelines (bullets) with a confidence value. The handlers fill
fixed text templates with these bullets. They do not call a language model.

The method is based on Agentic Context Engineering (arXiv:2510.04618v1).
"""

import json
import logging
from collections.abc import MutableMapping
from typing import Any

from ..account_registry import (
    AccountMapping,
    account_digest,
    account_scope,
    full_scope,
    registry_account,
)
from ..semantic_modulator.app.ace_context_manager import ACEContextManager
from ..types import HandlerContext
from ..rate_limiter import RATE_LIMITERS
from ..error_types import RateLimitExceededError
from ..ace_framework import (
    DEDUPLICATION_THRESHOLD,
    ACEFramework,
    ACEContext,
    BulletType,
    ACEBullet,
    add_or_merge_bullet,
)

logger = logging.getLogger(__name__)


def _storage_key(ace_contexts: Any, context_id: str) -> str:
    """Return the key of a playbook in ``ace_contexts``.

    A plain dictionary does not separate accounts and scopes, so its keys contain their digest.
    """
    if isinstance(ace_contexts, (ACEContextManager, AccountMapping)):
        return context_id
    owner, scope = registry_account.get(), full_scope()
    account = "" if owner is None else f"__acct_{account_digest(owner)}__"
    return account + ("" if scope is None else f"__scope_{account_digest(scope)}__") + context_id


def _get_or_create_context(
    ace_contexts: MutableMapping[str, ACEContext],
    ace_framework: ACEFramework,
    context_id: str,
) -> ACEContext:
    """Return the playbook with this ID, and create an empty one if it does not exist."""
    key = _storage_key(ace_contexts, context_id)
    if key not in ace_contexts:
        logger.info(f"Creating new ACE context: {context_id}")
        ace_contexts[key] = ace_framework.create_initial_context()
    return ace_contexts[key]


def _calculate_avg_confidence(items: list[dict[str, Any]]) -> float:
    """Return the average of the ``confidence`` values, or 0.0 for an empty list."""
    if not items:
        return 0.0
    return sum(item["confidence"] for item in items) / len(items)


def _build_success_response(data: dict[str, Any]) -> str:
    """Return the data as JSON with the status "success"."""
    return json.dumps({"status": "success", **data}, indent=2)


def _build_error_response(error_msg: str, operation: str = "ACE operation") -> str:
    """Log the error and return it as JSON with the status "error"."""
    logger.error(f"Error in {operation}: {error_msg}", exc_info=True)
    return json.dumps({"status": "error", "message": error_msg})


def _add_bullet_to_context(
    ace_context: ACEContext,
    bullet_data: dict[str, Any],
    text_model: Any,
    threshold: float = DEDUPLICATION_THRESHOLD,
) -> bool:
    """Add a bullet to a playbook, or replace its duplicate.

    Args:
        ace_context: Playbook that receives the bullet
        bullet_data: Dictionary with ``text``, ``bullet_type`` and optionally ``confidence``
        text_model: Embedding model for the text of the bullet
        threshold: Cosine similarity above which two bullets can be duplicates

    Returns:
        True if the bullet was added, False if it replaced a duplicate

    Raises:
        KeyError: If ``text`` is missing
        ValueError: If ``bullet_type`` is missing or unknown
    """
    text = bullet_data["text"]
    raw_bullet_type = bullet_data.get("bullet_type")
    if not raw_bullet_type:
        raise ValueError("bullet_type is required for each bullet, but it is missing or empty")
    bullet_type = BulletType(raw_bullet_type)
    confidence = bullet_data.get("confidence", 0.5)

    embedding = text_model.encode(text, convert_to_numpy=True)

    bullet = ACEBullet(
        text=text,
        bullet_type=bullet_type,
        embedding=embedding,
        confidence=confidence,
        source="manual",
    )
    return add_or_merge_bullet(ace_context, bullet, threshold, f"Manually added: {text[:50]}...")


def _update_bullets_performance(
    ace_context: ACEContext,
    bullet_ids: list[str],
    success: bool,
    confidence_boost: float,
    context_id: str,
) -> tuple[int, list[float]]:
    """Record a success or a failure for several bullets.

    Args:
        ace_context: Playbook that contains the bullets
        bullet_ids: IDs of the bullets
        success: Whether the bullets helped
        confidence_boost: Amount added to the confidence, or subtracted after a failure
        context_id: Playbook ID for the log

    Returns:
        Number of updated bullets and their new confidence values
    """
    updated_count = 0
    confidences = []

    for bullet_id in bullet_ids:
        if bullet_id in ace_context.bullets:
            bullet = ace_context.bullets[bullet_id]
            bullet.update_performance(success=success, confidence_boost=confidence_boost)
            updated_count += 1
            confidences.append(bullet.confidence)
        else:
            logger.warning(f"Bullet {bullet_id} not found in context {context_id}")

    return updated_count, confidences


def _filter_and_serialize_bullets(
    ace_context: ACEContext,
    include_embeddings: bool,
    min_confidence: float | None,
    bullet_type_filter: str | None,
) -> list[dict[str, Any]]:
    """Return the bullets that match the filters as dictionaries.

    Args:
        ace_context: Playbook that contains the bullets
        include_embeddings: Whether to include the embeddings
        min_confidence: Lowest confidence to include (None = no filter)
        bullet_type_filter: Bullet type to include (None = no filter)
    """
    bullets = []
    for bullet_id, bullet in ace_context.bullets.items():
        if min_confidence and bullet.confidence < min_confidence:
            continue
        if bullet_type_filter and bullet.bullet_type.value != bullet_type_filter:
            continue

        bullet_dict = bullet.to_display_dict()
        # to_display_dict() omits the ID, but ace_refine_context needs it.
        bullet_dict["bullet_id"] = bullet_id

        if include_embeddings and hasattr(bullet, "embedding"):
            bullet_dict["embedding"] = bullet.embedding.tolist()

        bullets.append(bullet_dict)

    return bullets


async def handle_ace_generate(context: HandlerContext, args: dict[str, Any]) -> str:
    """Apply the bullets of a playbook to a task with a text template.

    No language model is called. Every step lists the same bullets: those most similar to the task,
    weighted by their confidence.

    Args:
        context: Handler context with ace_framework and ace_contexts
        args: Tool arguments:
            - task (str): The task or query
            - context_id (str, optional): Playbook ID (default: "default")
            - max_steps (int, optional): Maximum number of steps (default: 5)
            - top_k_bullets (int, optional): Number of bullets per step (default: 5)

    Returns:
        JSON string with the steps in "trajectory" and their average confidence in "stats"
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for ACE operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    try:
        task = args["task"]
        context_id = args.get("context_id", "default")
        max_steps = args.get("max_steps", 5)
        top_k_bullets = args.get("top_k_bullets", 5)

        with account_scope(context):
            ace_framework = context["ace_framework"]
            ace_contexts = context["ace_contexts"]
            ace_context = _get_or_create_context(ace_contexts, ace_framework, context_id)

            trajectory = ace_framework.generator.generate_trajectory(
                task=task,
                context=ace_context,
                max_steps=max_steps,
                top_k_bullets=top_k_bullets,
            )

        return _build_success_response(
            {
                "trajectory": trajectory,
                "context_id": context_id,
                "stats": {
                    "total_steps": len(trajectory),
                    "avg_confidence": _calculate_avg_confidence(trajectory),
                },
            }
        )

    except Exception as e:
        return _build_error_response(str(e), "ACE trajectory generation")


async def handle_ace_reflect(context: HandlerContext, args: dict[str, Any]) -> str:
    """Derive insights from the confidence of the steps and the reported outcome.

    No language model is called. The text of an insight comes from a template.

    Args:
        context: Handler context with ace_framework and ace_contexts
        args: Tool arguments:
            - trajectory (list): Steps returned by ace_generate
            - outcome (str): Description of what happened
            - success (bool): Whether the task succeeded
            - context_id (str, optional): Playbook ID (default: "default")

    Returns:
        JSON string with the insights. The list is empty if no step has a high confidence
        after a success, or a low confidence after a failure.
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for ACE operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    try:
        trajectory = args["trajectory"]
        outcome = args["outcome"]
        success = args["success"]
        context_id = args.get("context_id", "default")

        ace_framework = context["ace_framework"]
        insights = ace_framework.reflector.reflect_on_trajectory(
            trajectory=trajectory, outcome=outcome, success=success
        )

        return _build_success_response(
            {
                "insights": insights,
                "context_id": context_id,
                "stats": {
                    "total_insights": len(insights),
                    "avg_confidence": _calculate_avg_confidence(insights),
                },
            }
        )

    except Exception as e:
        return _build_error_response(str(e), "ACE trajectory reflection")


async def handle_ace_curate(context: HandlerContext, args: dict[str, Any]) -> str:
    """Add insights to a playbook and merge bullets that are similar.

    Args:
        context: Handler context with ace_framework and ace_contexts
        args: Tool arguments:
            - insights (list): Insights returned by ace_reflect
            - context_id (str, optional): Playbook ID (default: "default")
            - max_bullets (int, optional): Maximum number of bullets. Bullets with the lowest
              confidence are removed when there are more.

    Returns:
        JSON string with the version and the number of bullets of the playbook
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for ACE operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    try:
        insights = args["insights"]
        context_id = args.get("context_id", "default")
        max_bullets = args.get("max_bullets")

        with account_scope(context):
            ace_framework = context["ace_framework"]
            ace_contexts = context["ace_contexts"]
            ace_context = _get_or_create_context(ace_contexts, ace_framework, context_id)
            initial_version = ace_context.version

            updated_context = ace_framework.curator.curate_insights(
                context=ace_context, insights=insights, max_bullets=max_bullets
            )
            ace_contexts[_storage_key(ace_contexts, context_id)] = updated_context

        return _build_success_response(
            {
                "context_id": context_id,
                "version": updated_context.version,
                "total_bullets": len(updated_context.bullets),
                "deltas_applied": updated_context.version - initial_version,
                "stats": updated_context.get_performance_stats(),
            }
        )

    except Exception as e:
        return _build_error_response(str(e), "ACE insight curation")


async def handle_ace_grow_context(context: HandlerContext, args: dict[str, Any]) -> str:
    """Add bullets to a playbook.

    Args:
        context: Handler context with ace_framework and ace_contexts
        args: Tool arguments:
            - bullets (list): Bullet dictionaries with:
                - text (str): Content of the bullet
                - bullet_type (str): principle, strategy, tactic, constraint, preference or
                  learned
                - confidence (float, optional): Initial confidence (default: 0.5)
            - context_id (str, optional): Playbook ID (default: "default")

    Returns:
        JSON string with the number of added bullets, the number of bullets that replaced a
        duplicate, and the size and version of the playbook
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for ACE operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    try:
        bullets_data = args["bullets"]
        context_id = args.get("context_id", "default")

        with account_scope(context):
            ace_framework = context["ace_framework"]
            ace_contexts = context["ace_contexts"]
            ace_context = _get_or_create_context(ace_contexts, ace_framework, context_id)
            threshold = ace_framework.curator.deduplication_threshold

            added = sum(
                _add_bullet_to_context(
                    ace_context, bullet_data, ace_framework.text_model, threshold
                )
                for bullet_data in bullets_data
            )

        return _build_success_response(
            {
                "context_id": context_id,
                "bullets_added": added,
                "bullets_merged": len(bullets_data) - added,
                "total_bullets": len(ace_context.bullets),
                "version": ace_context.version,
            }
        )

    except Exception as e:
        return _build_error_response(str(e), "ACE context growth")


async def handle_ace_refine_context(context: HandlerContext, args: dict[str, Any]) -> str:
    """Raise or lower the confidence of bullets after they were used.

    Args:
        context: Handler context with ace_framework and ace_contexts
        args: Tool arguments:
            - bullet_ids (list): IDs of the bullets
            - success (bool): Whether the bullets helped
            - confidence_boost (float, optional): Amount of the change (default: 0.05)
            - context_id (str, optional): Playbook ID (default: "default")

    Returns:
        JSON string with the number of updated bullets and their average confidence
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for ACE operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    try:
        bullet_ids = args["bullet_ids"]
        success = args["success"]
        confidence_boost = args.get("confidence_boost", 0.05)
        context_id = args.get("context_id", "default")

        with account_scope(context):
            ace_contexts = context["ace_contexts"]
            key = _storage_key(ace_contexts, context_id)
            if key not in ace_contexts:
                return _build_error_response(
                    f"Context '{context_id}' not found", "ACE context refinement"
                )

            ace_context = ace_contexts[key]
            updated_count, confidences = _update_bullets_performance(
                ace_context, bullet_ids, success, confidence_boost, context_id
            )
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return _build_success_response(
            {
                "context_id": context_id,
                "bullets_updated": updated_count,
                "avg_confidence_after": avg_confidence,
                "success_rate": (
                    ace_context.get_performance_stats()["avg_success_rate"]
                    if ace_context.bullets
                    else 0.0
                ),
            }
        )

    except Exception as e:
        return _build_error_response(str(e), "ACE context refinement")


async def handle_ace_get_playbook(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return the bullets, the statistics and the last five changes of a playbook.

    Args:
        context: Handler context with ace_framework and ace_contexts
        args: Tool arguments:
            - context_id (str, optional): Playbook ID (default: "default")
            - include_embeddings (bool, optional): Include the embeddings (default: false)
            - min_confidence (float, optional): Lowest confidence to include
            - bullet_type (str, optional): Bullet type to include

    Returns:
        JSON string with the matching bullets and the version of the playbook
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for ACE operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    try:
        context_id = args.get("context_id", "default")
        include_embeddings = args.get("include_embeddings", False)
        min_confidence = args.get("min_confidence")
        bullet_type_filter = args.get("bullet_type")

        with account_scope(context):
            ace_framework = context["ace_framework"]
            ace_contexts = context["ace_contexts"]
            ace_context = _get_or_create_context(ace_contexts, ace_framework, context_id)
            bullets = _filter_and_serialize_bullets(
                ace_context, include_embeddings, min_confidence, bullet_type_filter
            )

        # Timestamps and IDs change between calls and would prevent prompt caching.
        clean_deltas = []
        for delta in ace_context.delta_history[-5:]:
            if isinstance(delta, dict):
                clean = {k: v for k, v in delta.items() if k not in ("timestamp", "bullet_id")}
                clean_deltas.append(clean)
            else:
                clean_deltas.append(delta)

        return _build_success_response(
            {
                "context_id": context_id,
                "version": ace_context.version,
                "total_bullets": len(ace_context.bullets),
                "filtered_bullets": len(bullets),
                "bullets": bullets,
                "stats": ace_context.get_performance_stats(),
                "delta_history": clean_deltas,
            }
        )

    except Exception as e:
        return _build_error_response(str(e), "ACE playbook retrieval")


async def handle_ace_execute_cycle(context: HandlerContext, args: dict[str, Any]) -> str:
    """Run ace_generate, ace_reflect and ace_curate in one call.

    No language model is called. The steps and the insights come from text templates.

    Args:
        context: Handler context with ace_framework and ace_contexts
        args: Tool arguments:
            - task (str): The task or query
            - outcome (str): Description of what happened
            - success (bool): Whether the task succeeded
            - context_id (str, optional): Playbook ID (default: "default")
            - max_trajectory_steps (int, optional): Maximum number of steps (default: 5)

    Returns:
        JSON string with the steps and the playbook version before and after the call
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for ACE operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    try:
        task = args["task"]
        outcome = args["outcome"]
        success = args["success"]
        context_id = args.get("context_id", "default")
        max_trajectory_steps = args.get("max_trajectory_steps", 5)

        with account_scope(context):
            ace_framework = context["ace_framework"]
            ace_contexts = context["ace_contexts"]
            ace_context = _get_or_create_context(ace_contexts, ace_framework, context_id)
            version_before = ace_context.version

            updated_context, trajectory = ace_framework.execute_ace_cycle(
                task=task,
                context=ace_context,
                outcome=outcome,
                success=success,
                max_trajectory_steps=max_trajectory_steps,
            )
            ace_contexts[_storage_key(ace_contexts, context_id)] = updated_context

        return _build_success_response(
            {
                "context_id": context_id,
                "trajectory": trajectory,
                "version_before": version_before,
                "version_after": updated_context.version,
                "deltas_applied": updated_context.version - version_before,
                "stats": updated_context.get_performance_stats(),
            }
        )

    except Exception as e:
        return _build_error_response(str(e), "ACE cycle execution")
