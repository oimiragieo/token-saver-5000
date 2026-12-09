"""
AFM (Adaptive Focus Memory) Handler Functions

This module contains handler functions for AFM-related MCP tools:
- afm_add_message: Add messages to dialogue history
- afm_build_context: Build optimized context for current query
- afm_get_stats: Get dialogue statistics
- afm_clear_history: Clear dialogue history
- afm_export_history: Export dialogue history to JSON
- afm_import_history: Import dialogue history from JSON

These handlers implement the AFM system (arXiv:2511.12712v1) which manages
multi-turn conversations with adaptive fidelity based on recency, semantic
relevance, and importance classification.

Version: 0.7.0 - Added rate limiting
"""

from collections import OrderedDict
from contextlib import contextmanager
import logging
from typing import Any, Dict
from weakref import WeakKeyDictionary

from ..account_registry import registry_account
from ..afm import FocusManager
from ..types import HandlerContext  # TypedDict for handler context
from ..rate_limiter import RATE_LIMITERS
from ..error_types import RateLimitExceededError

logger = logging.getLogger("semantic-modulator")

_MAX_ACCOUNT_MANAGERS = 10_000
_ACCOUNT_FOCUS_MANAGERS: WeakKeyDictionary[Any, OrderedDict[Any, FocusManager]] = (
    WeakKeyDictionary()
)


def _resolve_afm_owner(context: Dict[str, Any], args: Dict[str, Any]) -> Any:
    """Resolve the isolation owner for AFM memory and persistence.

    Uses only trusted server-bound account context (``context['_registry_account']``
    or ``registry_account.get()``) and never trusts caller-supplied ``args['user_id']``.
    Returns ``None`` when no account scope is active so legacy single-tenant callers
    and unit tests keep using ``context['focus_manager']`` and the root AFM
    persistence directory directly.
    """
    return (
        context.get("_registry_account")
        if "_registry_account" in context
        else registry_account.get()
    )


def _get_focus_manager(context: HandlerContext, args: Dict[str, Any]) -> Any:
    """Return an account-isolated FocusManager when tenant/account scope is active."""
    base = context["focus_manager"]
    owner = _resolve_afm_owner(context, args)
    if owner is None:
        return base

    bucket = _ACCOUNT_FOCUS_MANAGERS.get(base)
    if bucket is None:
        bucket = OrderedDict()
        _ACCOUNT_FOCUS_MANAGERS[base] = bucket

    manager = bucket.get(owner)
    if manager is None:
        if isinstance(base, FocusManager):
            manager = base.spawn_isolated()
        else:
            manager = FocusManager()
        bucket[owner] = manager
        while len(bucket) > _MAX_ACCOUNT_MANAGERS:
            bucket.popitem(last=False)
    else:
        bucket.move_to_end(owner)
    return manager


@contextmanager
def _afm_persistence_scope(context: HandlerContext, args: Dict[str, Any]):
    """Bind ``registry_account`` for AFM disk persistence when account/user scope is active."""
    owner = _resolve_afm_owner(context, args)
    if owner is None:
        yield
        return
    token = registry_account.set(owner)
    try:
        yield
    finally:
        registry_account.reset(token)


async def handle_afm_add_message(context: HandlerContext, args: Dict[str, Any]) -> str:
    """
    Handle afm_add_message tool call.

    Adds a message to the AFM dialogue history with automatic importance
    classification (CRITICAL/RELEVANT/TRIVIAL).

    Args:
        context: Server context containing focus_manager
        args: Tool arguments with 'role' and 'content'

    Returns:
        Formatted confirmation message with dialogue stats

    Raises:
        ValueError: If role is invalid
    """
    # Rate limiting (v0.7.0 security hardening)
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Please retry in a moment.\n"
            "Tip: The server allows ~5 AFM operations/second to prevent resource exhaustion."
        )

    role = args["role"]
    content = args["content"]
    focus_manager = _get_focus_manager(context, args)

    # Validation
    if role not in ["user", "assistant", "system"]:
        raise ValueError(f"Invalid role: {role}. Must be 'user', 'assistant', or 'system'")

    extra_kwargs: Dict[str, Any] = {}
    if "tool_key" in args and args["tool_key"] is not None:
        extra_kwargs["tool_key"] = args["tool_key"]
    if "workspace_id" in args and args["workspace_id"]:
        extra_kwargs["workspace_id"] = args["workspace_id"]
    if "session_id" in args and args["session_id"]:
        extra_kwargs["session_id"] = args["session_id"]

    logger.info(f"AFM: Adding {role} message (turn {focus_manager.turn_counter})")

    # Add message
    msg = focus_manager.add_message(
        role,
        content,
        **extra_kwargs,
    )

    # Return confirmation with importance classification
    return f"""
[MSG] Message Added to Dialogue History

Turn: {msg.turn_index}
Role: {msg.role}
Importance: {msg.importance.value.upper()}
Content: {content[:100]}{'...' if len(content) > 100 else ''}

Dialogue Stats:
  Total messages: {len(focus_manager.messages)}
  Current turn: {focus_manager.turn_counter}

[TIP] Use afm_build_context(query, budget_tokens) to build optimized context
"""


async def handle_afm_build_context(context: HandlerContext, args: Dict[str, Any]) -> str:
    """
    Handle afm_build_context tool call.

    Builds optimized context for current query using semantic similarity,
    recency weighting, and importance classification. Achieves ~66% token
    reduction while preserving safety-critical information.

    Args:
        context: Server context containing focus_manager
        args: Tool arguments with 'current_query', 'budget_tokens', and optional 'system_preamble'

    Returns:
        Formatted context with packing statistics

    Raises:
        ValueError: If budget_tokens is invalid
    """
    # Rate limiting (v0.7.0 security hardening)
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Please retry in a moment.\n"
            "Tip: The server allows ~5 AFM operations/second to prevent resource exhaustion."
        )

    current_query = args["current_query"]
    budget_tokens = args["budget_tokens"]
    system_preamble = args.get("system_preamble")
    focus_manager = _get_focus_manager(context, args)

    # Validation
    if budget_tokens <= 0:
        raise ValueError(f"budget_tokens must be positive, got {budget_tokens}")

    logger.info(f"AFM: Building context for query (budget: {budget_tokens} tokens)")

    # Build context
    ctx, stats = focus_manager.build_context(
        current_query=current_query,
        budget_tokens=budget_tokens,
        system_preamble=system_preamble,
    )

    # Format context for display
    context_display = []
    for i, (role, content) in enumerate(ctx):
        preview = content[:150] + "..." if len(content) > 150 else content
        context_display.append(f"  [{i + 1}] {role}: {preview}")

    context_display_text = "\n".join(context_display)

    result = f"""
[AFM] AFM Context Built Successfully

Query: {current_query[:100]}{'...' if len(current_query) > 100 else ''}

[STATS] Packing Statistics:
  Total messages processed: {stats.total_messages}
  |- FULL fidelity:         {stats.full_count}
  |- COMPRESSED:            {stats.compressed_count}
  |- PLACEHOLDER:           {stats.placeholder_count}
  +- DROPPED:               {stats.dropped_count}

  Tokens used:              {stats.total_tokens} / {stats.budget_tokens}
  Budget utilization:       {stats.compression_ratio:.1%}

[TEXT] Context Messages ({len(ctx)} total):
{context_display_text}

[OK] Ready to send to LLM
[TIP] AFM achieved ~{100 * (1 - stats.compression_ratio):.0f}% token savings vs naive replay

---
Paper: Adaptive Focus Memory (arXiv:2511.12712v1)
"""

    return result


async def handle_afm_get_stats(context: HandlerContext, args: Dict[str, Any]) -> str:
    """
    Handle afm_get_stats tool call.

    Returns dialogue statistics including total messages, current turn,
    and importance breakdown (critical/relevant/trivial counts).

    Args:
        context: Server context containing focus_manager
        args: Tool arguments (unused)

    Returns:
        Formatted statistics report
    """
    # Rate limiting (v0.7.0 security hardening)
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Please retry in a moment.\n"
            "Tip: The server allows ~5 AFM operations/second to prevent resource exhaustion."
        )

    focus_manager = _get_focus_manager(context, args)
    stats = focus_manager.get_stats()

    return f"""
[STATS] AFM Dialogue Statistics

Total messages: {stats['total_messages']}
Current turn:   {stats['current_turn']}

Importance Breakdown:
  [WARN]  CRITICAL:  {stats['importance_breakdown']['critical']} messages
  [PIN] RELEVANT:  {stats['importance_breakdown']['relevant']} messages
  [TEXT] TRIVIAL:   {stats['importance_breakdown']['trivial']} messages

[TIP] CRITICAL messages (e.g., allergies) are always preserved at full fidelity
"""


async def handle_afm_clear_history(context: HandlerContext, args: Dict[str, Any]) -> str:
    """
    Handle afm_clear_history tool call.

    Clears all dialogue history and resets turn counter.

    Args:
        context: Server context containing focus_manager
        args: Tool arguments (unused)

    Returns:
        Confirmation message with previous state
    """
    # Rate limiting (v0.7.0 security hardening)
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Please retry in a moment.\n"
            "Tip: The server allows ~5 AFM operations/second to prevent resource exhaustion."
        )

    focus_manager = _get_focus_manager(context, args)
    prev_count = len(focus_manager.messages)
    prev_turn = focus_manager.turn_counter

    focus_manager.clear_history()

    logger.info(f"AFM: Cleared dialogue history ({prev_count} messages)")

    return f"""
[DELETED] AFM Dialogue History Cleared

Previous state:
  Messages: {prev_count}
  Turns:    {prev_turn}

Current state:
  Messages: 0
  Turns:    0

[OK] Ready for new conversation
"""


async def handle_afm_export_history(context: HandlerContext, args: Dict[str, Any]) -> str:
    """
    Handle afm_export_history tool call.

    Exports dialogue history to persistent storage with session ID.
    Saves current conversation state including all messages, turn counter,
    and metadata for later resume.

    Args:
        context: Server context containing focus_manager and persistence
        args: Tool arguments with optional 'session_id'

    Returns:
        Export confirmation or error message
    """
    # Rate limiting (v0.7.0 security hardening)
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Please retry in a moment.\n"
            "Tip: The server allows ~5 AFM operations/second to prevent resource exhaustion."
        )

    session_id = args.get("session_id", "default")
    focus_manager = _get_focus_manager(context, args)
    persistence = context["persistence"]

    logger.info(f"Exporting AFM history to session: {session_id}")

    # Get current state
    messages = focus_manager.messages
    turn_counter = focus_manager.turn_counter

    if not messages:
        return """
[SAVE] AFM Export

No dialogue history to export.

Tip: Add messages with afm_add_message() first.
"""

    # Save to persistence
    metadata = {
        "exported_at": __import__("datetime").datetime.now().isoformat(),
        "message_count": len(messages),
        "turn_counter": turn_counter,
    }

    with _afm_persistence_scope(context, args):
        success = persistence.save_afm_history(
            session_id=session_id, messages=messages, turn_counter=turn_counter, metadata=metadata
        )
        available_sessions = persistence.list_afm_sessions() if success else []

    if success:
        return f"""
[SAVE] AFM Export Complete

Session ID: {session_id}
Messages exported: {len(messages)}
Current turn: {turn_counter}

[TIP] This conversation can be restored later with:
   afm_import_history(session_id="{session_id}")

Available sessions: {', '.join(available_sessions)}
"""
    else:
        return """
[ERROR] AFM Export Failed

Could not save dialogue history to persistent storage.

[TIP] Check logs for details.
"""


async def handle_afm_import_history(context: HandlerContext, args: Dict[str, Any]) -> str:
    """
    Handle afm_import_history tool call.

    Imports dialogue history from persistent storage and restores
    conversation state. This replaces the current dialogue history.

    Args:
        context: Server context containing focus_manager and persistence
        args: Tool arguments with optional 'session_id'

    Returns:
        Import confirmation or error message
    """
    # Rate limiting (v0.7.0 security hardening)
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Please retry in a moment.\n"
            "Tip: The server allows ~5 AFM operations/second to prevent resource exhaustion."
        )

    session_id = args.get("session_id", "default")
    focus_manager = _get_focus_manager(context, args)
    persistence = context["persistence"]

    logger.info(f"Importing AFM history from session: {session_id}")

    # Load from persistence (scoped to active account/user)
    with _afm_persistence_scope(context, args):
        data = persistence.load_afm_history(session_id)
        available_sessions = persistence.list_afm_sessions() if not data else []

    if not data:
        return f"""
[ERROR] AFM Import Failed

Session '{session_id}' not found.

Available sessions: {', '.join(available_sessions) if available_sessions else '(none)'}

Tip: Use afm_export_history() to save conversations first.
"""

    # Validate data structure before importing
    try:
        # Required fields
        if "messages" not in data:
            raise ValueError("Missing 'messages' field in AFM export")
        if "turn_counter" not in data:
            raise ValueError("Missing 'turn_counter' field in AFM export")

        # Validate messages structure
        if not isinstance(data["messages"], list):
            raise ValueError("'messages' must be a list")

        # Validate each message has required fields
        for i, msg in enumerate(data["messages"]):
            if not hasattr(msg, "role"):
                raise ValueError(f"Message {i} missing 'role' field")
            if not hasattr(msg, "content"):
                raise ValueError(f"Message {i} missing 'content' field")
            if msg.role not in ["user", "assistant", "system"]:
                raise ValueError(f"Message {i} has invalid role: {msg.role}")

        # Validate turn_counter is a number
        if not isinstance(data["turn_counter"], int):
            raise ValueError("'turn_counter' must be an integer")

    except Exception as e:
        logger.error(f"AFM import validation failed: {e}")
        return f"""
[ERROR] AFM Import Validation Failed

Session '{session_id}' contains invalid data: {str(e)}

This may be due to:
  -Corrupted export file
  -Incompatible version
  -Manual editing of export file

[TIP] Try re-exporting from the source session.
"""

    # Restore to focus manager
    focus_manager.messages = data["messages"]
    focus_manager.turn_counter = data["turn_counter"]

    metadata = data.get("metadata", {})

    logger.info(f"[OK] Imported {len(data['messages'])} messages from {session_id}")

    return f"""
[LOAD] AFM Import Complete

Session ID: {session_id}
Messages restored: {len(data['messages'])}
Turn counter restored: {data['turn_counter']}
Exported at: {metadata.get('exported_at', 'unknown')}

[OK] Conversation state has been restored.

[TIP] Use afm_get_stats() to see current state.
"""
