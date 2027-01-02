"""Handlers for the adaptive focus memory (AFM) tools.

AFM keeps the messages of a dialogue and builds a context for a query within a token budget
(arXiv:2511.12712). See ``src/afm.py`` for the method.
"""

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
import logging
from typing import Any
from weakref import WeakKeyDictionary

from ..account_registry import registry_account
from ..afm import FocusManager
from ..types import HandlerContext
from ..rate_limiter import RATE_LIMITERS
from ..error_types import RateLimitExceededError

logger = logging.getLogger("semantic-modulator")

_MAX_ACCOUNT_MANAGERS = 10_000
_ACCOUNT_FOCUS_MANAGERS: WeakKeyDictionary[Any, OrderedDict[Any, FocusManager]] = (
    WeakKeyDictionary()
)


def _resolve_afm_owner(context: Mapping[str, Any], args: dict[str, Any]) -> Any:
    """Return the account that owns the dialogue, or None when no account is active.

    Only the account that the server set counts. ``args['user_id']`` comes from the caller and
    is ignored. Without an account, callers share ``context['focus_manager']`` and the root
    directory for saved dialogues.
    """
    return (
        context.get("_registry_account")
        if "_registry_account" in context
        else registry_account.get()
    )


def _get_focus_manager(context: HandlerContext, args: dict[str, Any]) -> Any:
    """Return the FocusManager of the active account, or the shared one without an account."""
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
def _afm_persistence_scope(context: HandlerContext, args: dict[str, Any]):
    """Save and load dialogues in the directory of the active account."""
    owner = _resolve_afm_owner(context, args)
    if owner is None:
        yield
        return
    token = registry_account.set(owner)
    try:
        yield
    finally:
        registry_account.reset(token)


async def handle_afm_add_message(context: HandlerContext, args: dict[str, Any]) -> str:
    """Add a message to the dialogue history and classify its importance.

    Args:
        context: Server context with the focus_manager
        args: Tool arguments ``role`` and ``content``, and optionally ``tool_key``,
            ``workspace_id`` and ``session_id``

    Returns:
        Text with the importance (CRITICAL, RELEVANT or TRIVIAL) and the size of the history

    Raises:
        ValueError: If the role is invalid, the content is empty or the rate limit is exceeded
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    role = args["role"]
    content = args["content"]
    focus_manager = _get_focus_manager(context, args)

    if role not in ["user", "assistant", "system"]:
        raise ValueError(f"Invalid role: {role}. Must be 'user', 'assistant', or 'system'")

    extra_kwargs: dict[str, Any] = {}
    if "tool_key" in args and args["tool_key"] is not None:
        extra_kwargs["tool_key"] = args["tool_key"]
    if "workspace_id" in args and args["workspace_id"]:
        extra_kwargs["workspace_id"] = args["workspace_id"]
    if "session_id" in args and args["session_id"]:
        extra_kwargs["session_id"] = args["session_id"]

    logger.info(f"AFM: Adding {role} message (turn {focus_manager.turn_counter})")

    msg = focus_manager.add_message(
        role,
        content,
        **extra_kwargs,
    )

    return f"""
Message Added to Dialogue History

Turn: {msg.turn_index}
Role: {msg.role}
Importance: {msg.importance.value.upper()}
Content: {content[:100]}{'...' if len(content) > 100 else ''}

Dialogue Stats:
  Total messages: {len(focus_manager.messages)}
  Current turn: {focus_manager.turn_counter}

Call afm_build_context(current_query, budget_tokens) to build a context from the history.
"""


async def handle_afm_build_context(context: HandlerContext, args: dict[str, Any]) -> str:
    """Build a context for a query within a token budget.

    The uniqueness, the similarity to the query, the age and the importance of a message decide how
    much of it is included.

    Args:
        context: Server context with the focus_manager
        args: Tool arguments ``current_query``, ``budget_tokens`` and optionally
            ``system_preamble``

    Returns:
        Text with the packing statistics and the first 150 characters of each message

    Raises:
        ValueError: If ``budget_tokens`` is not positive or the rate limit is exceeded
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    current_query = args["current_query"]
    budget_tokens = args["budget_tokens"]
    system_preamble = args.get("system_preamble")
    focus_manager = _get_focus_manager(context, args)

    if budget_tokens <= 0:
        raise ValueError(f"budget_tokens must be positive, got {budget_tokens}")

    logger.info(f"AFM: Building context for query (budget: {budget_tokens} tokens)")

    ctx, stats = focus_manager.build_context(
        current_query=current_query,
        budget_tokens=budget_tokens,
        system_preamble=system_preamble,
    )

    context_display = []
    for i, (role, content) in enumerate(ctx):
        preview = content[:150] + "..." if len(content) > 150 else content
        context_display.append(f"  [{i + 1}] {role}: {preview}")

    context_display_text = "\n".join(context_display)

    result = f"""
AFM Context Built Successfully

Query: {current_query[:100]}{'...' if len(current_query) > 100 else ''}

Packing Statistics:
  Total messages processed: {stats.total_messages}
  |- FULL fidelity:         {stats.full_count}
  |- COMPRESSED:            {stats.compressed_count}
  |- PLACEHOLDER:           {stats.placeholder_count}
  +- DROPPED:               {stats.dropped_count}

  Tokens used:              {stats.total_tokens} / {stats.budget_tokens}
  Budget utilization:       {stats.compression_ratio:.1%}

Context Messages ({len(ctx)} total):
{context_display_text}

Ready to send to LLM
{stats.budget_tokens - stats.total_tokens} tokens of the budget are unused.

---
Paper: Adaptive Focus Memory (arXiv:2511.12712v1)
"""

    return result


async def handle_afm_get_stats(context: HandlerContext, args: dict[str, Any]) -> str:
    """Report the number of messages, the current turn and the messages per importance level."""
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    focus_manager = _get_focus_manager(context, args)
    stats = focus_manager.get_stats()

    return f"""
AFM Dialogue Statistics

Total messages: {stats['total_messages']}
Current turn:   {stats['current_turn']}

Importance Breakdown:
  CRITICAL:  {stats['importance_breakdown']['critical']} messages
  RELEVANT:  {stats['importance_breakdown']['relevant']} messages
  TRIVIAL:   {stats['importance_breakdown']['trivial']} messages

CRITICAL messages, such as allergies, are always packed before RELEVANT and TRIVIAL messages.
Only the latest message has a higher priority. Messages that do not fit the budget are dropped.
"""


async def handle_afm_clear_history(context: HandlerContext, args: dict[str, Any]) -> str:
    """Delete all messages of the dialogue and reset the turn counter."""
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    focus_manager = _get_focus_manager(context, args)
    prev_count = len(focus_manager.messages)
    prev_turn = focus_manager.turn_counter

    focus_manager.clear_history()

    logger.info(f"AFM: Deleted the dialogue history ({prev_count} messages)")

    return f"""
AFM Dialogue History Cleared

Previous state:
  Messages: {prev_count}
  Turns:    {prev_turn}

Current state:
  Messages: 0
  Turns:    0

Ready for new conversation
"""


async def handle_afm_export_history(context: HandlerContext, args: dict[str, Any]) -> str:
    """Save the messages and the turn counter under a session ID.

    Args:
        context: Server context with the focus_manager and the persistence
        args: Tool argument ``session_id`` (default: "default")

    Returns:
        Confirmation with the saved sessions, or an error message
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    session_id = args.get("session_id", "default")
    focus_manager = _get_focus_manager(context, args)
    persistence = context["persistence"]

    logger.info(f"Exporting AFM history to session: {session_id}")

    messages = focus_manager.messages
    turn_counter = focus_manager.turn_counter

    if not messages:
        return """
AFM Export

No dialogue history to export.

Add messages with afm_add_message() first.
"""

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
AFM Export Complete

Session ID: {session_id}
Messages exported: {len(messages)}
Current turn: {turn_counter}

Restore this conversation with:
   afm_import_history(session_id="{session_id}")

Available sessions: {', '.join(available_sessions)}
"""
    else:
        return """
[ERROR] AFM Export Failed

Could not save dialogue history to persistent storage.

Check the server log for the reason.
"""


async def handle_afm_import_history(context: HandlerContext, args: dict[str, Any]) -> str:
    """Load a saved dialogue and replace the current one with it.

    Args:
        context: Server context with the focus_manager and the persistence
        args: Tool argument ``session_id`` (default: "default")

    Returns:
        Confirmation, or an error message that lists the saved sessions. The current dialogue stays
        unchanged when the import fails.
    """
    try:
        await RATE_LIMITERS["compression"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for AFM operations. Retry in a moment.\n"
            "RATE_LIMIT_COMPRESSION sets the number of operations per second."
        ) from error

    session_id = args.get("session_id", "default")
    focus_manager = _get_focus_manager(context, args)
    persistence = context["persistence"]

    logger.info(f"Importing AFM history from session: {session_id}")

    with _afm_persistence_scope(context, args):
        data = persistence.load_afm_history(session_id)
        available_sessions = persistence.list_afm_sessions() if not data else []

    if not data:
        return f"""
[ERROR] AFM Import Failed

Session '{session_id}' not found.

Available sessions: {', '.join(available_sessions) if available_sessions else '(none)'}

Save a dialogue with afm_export_history() first.
"""

    try:
        if "messages" not in data:
            raise ValueError("Missing 'messages' field in AFM export")
        if "turn_counter" not in data:
            raise ValueError("Missing 'turn_counter' field in AFM export")

        if not isinstance(data["messages"], list):
            raise ValueError("'messages' must be a list")

        for i, msg in enumerate(data["messages"]):
            if not hasattr(msg, "role"):
                raise ValueError(f"Message {i} missing 'role' field")
            if not hasattr(msg, "content"):
                raise ValueError(f"Message {i} missing 'content' field")
            if msg.role not in ["user", "assistant", "system"]:
                raise ValueError(f"Message {i} has invalid role: {msg.role}")

        if not isinstance(data["turn_counter"], int):
            raise ValueError("'turn_counter' must be an integer")

    except Exception as e:
        logger.error(f"AFM import validation failed: {e}")
        return f"""
[ERROR] AFM Import Validation Failed

Session '{session_id}' contains invalid data: {str(e)}

Possible causes:
  - The export file is damaged
  - Another version of the server wrote the export file
  - The export file was edited

Export the dialogue again from the original session.
"""

    focus_manager.messages = data["messages"]
    focus_manager.turn_counter = data["turn_counter"]

    metadata = data.get("metadata", {})

    logger.info(f"Imported {len(data['messages'])} messages from {session_id}")

    return f"""
AFM Import Complete

Session ID: {session_id}
Messages restored: {len(data['messages'])}
Turn counter restored: {data['turn_counter']}
Exported at: {metadata.get('exported_at', 'unknown')}

Conversation state has been restored.

Use afm_get_stats() to see the current state.
"""
