"""Tests for the MCP handlers of the dialogue memory (AFM)."""

import pytest
from unittest.mock import Mock
from dataclasses import dataclass
from src.afm import Message, ImportanceLevel
from src.handlers.afm_handlers import (
    handle_afm_add_message,
    handle_afm_build_context,
    handle_afm_get_stats,
    handle_afm_clear_history,
    handle_afm_export_history,
    handle_afm_import_history,
)


@dataclass
class MockPackingStats:
    total_messages: int
    full_count: int
    compressed_count: int
    placeholder_count: int
    dropped_count: int
    total_tokens: int
    budget_tokens: int
    compression_ratio: float


@pytest.fixture
def mock_context():
    context = {}

    mock_focus_manager = Mock()
    mock_focus_manager.turn_counter = 5
    mock_focus_manager.messages = []
    context["focus_manager"] = mock_focus_manager

    mock_persistence = Mock()
    context["persistence"] = mock_persistence

    return context


@pytest.fixture
def mock_message():
    msg = Mock(spec=Message)
    msg.turn_index = 5
    msg.role = "user"
    msg.importance = ImportanceLevel.RELEVANT
    msg.content = "Test message content"
    return msg


class TestHandleAfmAddMessage:
    @pytest.mark.asyncio
    async def test_add_message_user_role(self, mock_context, mock_message):
        mock_context["focus_manager"].add_message.return_value = mock_message
        mock_context["focus_manager"].messages = [mock_message]

        args = {"role": "user", "content": "Hello, I need help with something"}

        result = await handle_afm_add_message(mock_context, args)

        assert "Message Added to Dialogue History" in result
        assert "Turn: 5" in result
        assert "Role: user" in result
        assert "Importance: RELEVANT" in result
        assert "Hello, I need help" in result
        assert "Total messages: 1" in result
        assert "Current turn: 5" in result
        mock_context["focus_manager"].add_message.assert_called_once_with(
            "user", "Hello, I need help with something"
        )

    @pytest.mark.asyncio
    async def test_add_message_assistant_role(self, mock_context, mock_message):
        mock_message.role = "assistant"
        mock_message.importance = ImportanceLevel.RELEVANT
        mock_context["focus_manager"].add_message.return_value = mock_message
        mock_context["focus_manager"].messages = [mock_message]

        args = {"role": "assistant", "content": "I can help you with that!"}

        result = await handle_afm_add_message(mock_context, args)

        assert "Message Added" in result
        assert "Role: assistant" in result
        mock_context["focus_manager"].add_message.assert_called_once_with(
            "assistant", "I can help you with that!"
        )

    @pytest.mark.asyncio
    async def test_add_message_system_role(self, mock_context, mock_message):
        mock_message.role = "system"
        mock_message.importance = ImportanceLevel.CRITICAL
        mock_context["focus_manager"].add_message.return_value = mock_message
        mock_context["focus_manager"].messages = [mock_message]

        args = {"role": "system", "content": "You are a helpful assistant"}

        result = await handle_afm_add_message(mock_context, args)

        assert "Message Added" in result
        assert "Role: system" in result
        assert "Importance: CRITICAL" in result

    @pytest.mark.asyncio
    async def test_add_message_critical_importance(self, mock_context, mock_message):
        mock_message.importance = ImportanceLevel.CRITICAL
        mock_context["focus_manager"].add_message.return_value = mock_message
        mock_context["focus_manager"].messages = [mock_message]

        args = {"role": "user", "content": "I have a severe peanut allergy"}

        result = await handle_afm_add_message(mock_context, args)

        assert "Importance: CRITICAL" in result

    @pytest.mark.asyncio
    async def test_add_message_truncates_long_content(self, mock_context, mock_message):
        long_content = "A" * 200
        mock_context["focus_manager"].add_message.return_value = mock_message
        mock_context["focus_manager"].messages = [mock_message]

        args = {"role": "user", "content": long_content}

        result = await handle_afm_add_message(mock_context, args)

        # The output shows the first 100 characters.
        assert "..." in result
        assert "A" * 100 in result
        assert "A" * 200 not in result

    @pytest.mark.asyncio
    async def test_add_message_invalid_role(self, mock_context):
        args = {"role": "invalid_role", "content": "Test content"}

        with pytest.raises(ValueError) as exc_info:
            await handle_afm_add_message(mock_context, args)

        assert "Invalid role" in str(exc_info.value)
        assert "invalid_role" in str(exc_info.value)
        assert "user" in str(exc_info.value)
        assert "assistant" in str(exc_info.value)
        assert "system" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_add_message_shows_stats(self, mock_context, mock_message):
        mock_context["focus_manager"].add_message.return_value = mock_message
        mock_context["focus_manager"].messages = [mock_message] * 10
        mock_context["focus_manager"].turn_counter = 15

        args = {"role": "user", "content": "Test"}

        result = await handle_afm_add_message(mock_context, args)

        assert "Total messages: 10" in result
        assert "Current turn: 15" in result
        assert "afm_build_context" in result


class TestHandleAfmBuildContext:
    @pytest.mark.asyncio
    async def test_build_context_success(self, mock_context):
        ctx = [
            ("system", "You are a helpful assistant"),
            ("user", "Hello"),
            ("assistant", "Hi there!"),
        ]
        stats = MockPackingStats(
            total_messages=10,
            full_count=3,
            compressed_count=5,
            placeholder_count=2,
            dropped_count=0,
            total_tokens=450,
            budget_tokens=500,
            compression_ratio=0.45,
        )
        mock_context["focus_manager"].build_context.return_value = (ctx, stats)

        args = {
            "current_query": "What is the weather today?",
            "budget_tokens": 500,
        }

        result = await handle_afm_build_context(mock_context, args)

        assert "AFM Context Built Successfully" in result
        assert "Query: What is the weather today?" in result
        assert "Total messages processed: 10" in result
        assert "FULL fidelity:         3" in result
        assert "COMPRESSED:            5" in result
        assert "PLACEHOLDER:           2" in result
        assert "DROPPED:               0" in result
        assert "Tokens used:              450 / 500" in result
        assert "Budget utilization:       45" in result
        assert "Context Messages (3 total)" in result
        assert "[1] system:" in result
        assert "[2] user:" in result
        assert "[3] assistant:" in result
        mock_context["focus_manager"].build_context.assert_called_once()

    @pytest.mark.asyncio
    async def test_build_context_with_system_preamble(self, mock_context):
        ctx = [("system", "Custom preamble"), ("user", "Hello")]
        stats = MockPackingStats(
            total_messages=5,
            full_count=2,
            compressed_count=3,
            placeholder_count=0,
            dropped_count=0,
            total_tokens=100,
            budget_tokens=200,
            compression_ratio=0.5,
        )
        mock_context["focus_manager"].build_context.return_value = (ctx, stats)

        args = {
            "current_query": "Test query",
            "budget_tokens": 200,
            "system_preamble": "Custom preamble for this task",
        }

        result = await handle_afm_build_context(mock_context, args)

        assert "AFM Context Built Successfully" in result
        mock_context["focus_manager"].build_context.assert_called_once_with(
            current_query="Test query",
            budget_tokens=200,
            system_preamble="Custom preamble for this task",
        )

    @pytest.mark.asyncio
    async def test_build_context_truncates_long_messages(self, mock_context):
        long_message = "A" * 200
        ctx = [("user", long_message)]
        stats = MockPackingStats(
            total_messages=1,
            full_count=1,
            compressed_count=0,
            placeholder_count=0,
            dropped_count=0,
            total_tokens=50,
            budget_tokens=100,
            compression_ratio=0.5,
        )
        mock_context["focus_manager"].build_context.return_value = (ctx, stats)

        args = {"current_query": "Test", "budget_tokens": 100}

        result = await handle_afm_build_context(mock_context, args)

        # The output shows the first 150 characters.
        assert "..." in result
        assert "A" * 150 in result
        assert "A" * 200 not in result

    @pytest.mark.asyncio
    async def test_build_context_truncates_long_query(self, mock_context):
        long_query = "Q" * 200
        ctx = []
        stats = MockPackingStats(
            total_messages=0,
            full_count=0,
            compressed_count=0,
            placeholder_count=0,
            dropped_count=0,
            total_tokens=0,
            budget_tokens=100,
            compression_ratio=0.0,
        )
        mock_context["focus_manager"].build_context.return_value = (ctx, stats)

        args = {"current_query": long_query, "budget_tokens": 100}

        result = await handle_afm_build_context(mock_context, args)

        # The output shows the first 100 characters.
        assert "..." in result
        assert "Q" * 100 in result
        assert "Q" * 200 not in result

    @pytest.mark.asyncio
    async def test_build_context_negative_budget_raises_error(self, mock_context):
        args = {"current_query": "Test", "budget_tokens": -100}

        with pytest.raises(ValueError) as exc_info:
            await handle_afm_build_context(mock_context, args)

        assert "budget_tokens must be positive" in str(exc_info.value)
        assert "-100" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_build_context_zero_budget_raises_error(self, mock_context):
        args = {"current_query": "Test", "budget_tokens": 0}

        with pytest.raises(ValueError) as exc_info:
            await handle_afm_build_context(mock_context, args)

        assert "budget_tokens must be positive" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_build_context_shows_compression_stats(self, mock_context):
        ctx = [("user", "Test")]
        stats = MockPackingStats(
            total_messages=10,
            full_count=3,
            compressed_count=7,
            placeholder_count=0,
            dropped_count=0,
            total_tokens=200,
            budget_tokens=500,
            compression_ratio=0.4,
        )
        mock_context["focus_manager"].build_context.return_value = (ctx, stats)

        args = {"current_query": "Test", "budget_tokens": 500}

        result = await handle_afm_build_context(mock_context, args)

        assert (
            "300 tokens of the budget are unused" in result
        )  # The budget of 500 minus the 200 used tokens.
        assert "savings" not in result
        assert "Ready to send to LLM" in result
        assert "arXiv:2511.12712v1" in result


class TestHandleAfmGetStats:
    @pytest.mark.asyncio
    async def test_get_stats_basic(self, mock_context):
        mock_context["focus_manager"].get_stats.return_value = {
            "total_messages": 15,
            "current_turn": 20,
            "importance_breakdown": {"critical": 2, "relevant": 10, "trivial": 3},
        }

        args = {}

        result = await handle_afm_get_stats(mock_context, args)

        assert "AFM Dialogue Statistics" in result
        assert "Total messages: 15" in result
        assert "Current turn:   20" in result
        assert "CRITICAL:  2 messages" in result
        assert "RELEVANT:  10 messages" in result
        assert "TRIVIAL:   3 messages" in result
        assert "CRITICAL messages" in result
        assert "always packed" in result

    @pytest.mark.asyncio
    async def test_get_stats_empty_dialogue(self, mock_context):
        mock_context["focus_manager"].get_stats.return_value = {
            "total_messages": 0,
            "current_turn": 0,
            "importance_breakdown": {"critical": 0, "relevant": 0, "trivial": 0},
        }

        args = {}

        result = await handle_afm_get_stats(mock_context, args)

        assert "Total messages: 0" in result
        assert "Current turn:   0" in result
        assert "CRITICAL:  0 messages" in result

    @pytest.mark.asyncio
    async def test_get_stats_all_critical(self, mock_context):
        mock_context["focus_manager"].get_stats.return_value = {
            "total_messages": 5,
            "current_turn": 5,
            "importance_breakdown": {"critical": 5, "relevant": 0, "trivial": 0},
        }

        args = {}

        result = await handle_afm_get_stats(mock_context, args)

        assert "CRITICAL:  5 messages" in result
        assert "RELEVANT:  0 messages" in result
        assert "TRIVIAL:   0 messages" in result


class TestHandleAfmClearHistory:
    @pytest.mark.asyncio
    async def test_clear_history_with_messages(self, mock_context):
        mock_context["focus_manager"].messages = [Mock()] * 10
        mock_context["focus_manager"].turn_counter = 15

        args = {}

        result = await handle_afm_clear_history(mock_context, args)

        assert "AFM Dialogue History Cleared" in result
        assert "Previous state:" in result
        assert "Messages: 10" in result
        assert "Turns:    15" in result
        assert "Current state:" in result
        assert "Messages: 0" in result
        assert "Turns:    0" in result
        assert "Ready for new conversation" in result
        mock_context["focus_manager"].clear_history.assert_called_once()

    @pytest.mark.asyncio
    async def test_clear_history_already_empty(self, mock_context):
        mock_context["focus_manager"].messages = []
        mock_context["focus_manager"].turn_counter = 0

        args = {}

        result = await handle_afm_clear_history(mock_context, args)

        assert "Previous state:" in result
        assert "Messages: 0" in result
        assert "Turns:    0" in result
        mock_context["focus_manager"].clear_history.assert_called_once()


class TestHandleAfmExportHistory:
    @pytest.mark.asyncio
    async def test_export_history_success(self, mock_context, mock_message):
        mock_context["focus_manager"].messages = [mock_message] * 5
        mock_context["focus_manager"].turn_counter = 10
        mock_context["persistence"].save_afm_history.return_value = True
        mock_context["persistence"].list_afm_sessions.return_value = [
            "session1",
            "session2",
        ]

        args = {"session_id": "test_session"}

        result = await handle_afm_export_history(mock_context, args)

        assert "AFM Export Complete" in result
        assert "Session ID: test_session" in result
        assert "Messages exported: 5" in result
        assert "Current turn: 10" in result
        assert 'afm_import_history(session_id="test_session")' in result
        assert "Available sessions: session1, session2" in result
        mock_context["persistence"].save_afm_history.assert_called_once()

    @pytest.mark.asyncio
    async def test_export_history_default_session_id(self, mock_context, mock_message):
        mock_context["focus_manager"].messages = [mock_message]
        mock_context["focus_manager"].turn_counter = 1
        mock_context["persistence"].save_afm_history.return_value = True
        mock_context["persistence"].list_afm_sessions.return_value = []

        args = {}

        result = await handle_afm_export_history(mock_context, args)

        assert "Session ID: default" in result
        call_args = mock_context["persistence"].save_afm_history.call_args
        assert call_args[1]["session_id"] == "default"

    @pytest.mark.asyncio
    async def test_export_history_empty_dialogue(self, mock_context):
        mock_context["focus_manager"].messages = []

        args = {"session_id": "test"}

        result = await handle_afm_export_history(mock_context, args)

        assert "No dialogue history to export" in result
        assert "Add messages with afm_add_message()" in result
        mock_context["persistence"].save_afm_history.assert_not_called()

    @pytest.mark.asyncio
    async def test_export_history_persistence_failure(self, mock_context, mock_message):
        mock_context["focus_manager"].messages = [mock_message]
        mock_context["focus_manager"].turn_counter = 1
        mock_context["persistence"].save_afm_history.return_value = False

        args = {"session_id": "test"}

        result = await handle_afm_export_history(mock_context, args)

        assert "AFM Export Failed" in result
        assert "Could not save dialogue history" in result
        assert "Check the server log" in result


class TestHandleAfmImportHistory:
    @pytest.mark.asyncio
    async def test_import_history_success(self, mock_context, mock_message):
        import_data = {
            "messages": [mock_message] * 3,
            "turn_counter": 5,
            "metadata": {"exported_at": "2024-01-15T10:00:00"},
        }
        mock_context["persistence"].load_afm_history.return_value = import_data

        args = {"session_id": "test_session"}

        result = await handle_afm_import_history(mock_context, args)

        assert "AFM Import Complete" in result
        assert "Session ID: test_session" in result
        assert "Messages restored: 3" in result
        assert "Turn counter restored: 5" in result
        assert "Exported at: 2024-01-15T10:00:00" in result
        assert "Conversation state has been restored" in result
        assert mock_context["focus_manager"].messages == [mock_message] * 3
        assert mock_context["focus_manager"].turn_counter == 5

    @pytest.mark.asyncio
    async def test_import_history_default_session_id(self, mock_context, mock_message):
        import_data = {
            "messages": [mock_message],
            "turn_counter": 1,
            "metadata": {},
        }
        mock_context["persistence"].load_afm_history.return_value = import_data

        args = {}

        result = await handle_afm_import_history(mock_context, args)

        assert "Session ID: default" in result
        mock_context["persistence"].load_afm_history.assert_called_once_with("default")

    @pytest.mark.asyncio
    async def test_import_history_session_not_found(self, mock_context):
        mock_context["persistence"].load_afm_history.return_value = None
        mock_context["persistence"].list_afm_sessions.return_value = [
            "session1",
            "session2",
        ]

        args = {"session_id": "nonexistent"}

        result = await handle_afm_import_history(mock_context, args)

        assert "AFM Import Failed" in result
        assert "Session 'nonexistent' not found" in result
        assert "Available sessions: session1, session2" in result

    @pytest.mark.asyncio
    async def test_import_history_no_available_sessions(self, mock_context):
        mock_context["persistence"].load_afm_history.return_value = None
        mock_context["persistence"].list_afm_sessions.return_value = []

        args = {"session_id": "test"}

        result = await handle_afm_import_history(mock_context, args)

        assert "AFM Import Failed" in result
        assert "Available sessions: (none)" in result

    @pytest.mark.asyncio
    async def test_import_history_missing_messages_field(self, mock_context):
        import_data = {
            "turn_counter": 5,
        }
        mock_context["persistence"].load_afm_history.return_value = import_data

        args = {"session_id": "test"}

        result = await handle_afm_import_history(mock_context, args)

        assert "AFM Import Validation Failed" in result
        assert "Missing 'messages' field" in result

    @pytest.mark.asyncio
    async def test_import_history_missing_turn_counter_field(self, mock_context):
        import_data = {
            "messages": [],
        }
        mock_context["persistence"].load_afm_history.return_value = import_data

        args = {"session_id": "test"}

        result = await handle_afm_import_history(mock_context, args)

        assert "AFM Import Validation Failed" in result
        assert "Missing 'turn_counter' field" in result

    @pytest.mark.asyncio
    async def test_import_history_messages_not_list(self, mock_context):
        import_data = {
            "messages": "not a list",
            "turn_counter": 5,
        }
        mock_context["persistence"].load_afm_history.return_value = import_data

        args = {"session_id": "test"}

        result = await handle_afm_import_history(mock_context, args)

        assert "AFM Import Validation Failed" in result
        assert "'messages' must be a list" in result

    @pytest.mark.asyncio
    async def test_import_history_message_missing_role(self, mock_context):
        invalid_msg = Mock()
        del invalid_msg.role
        import_data = {
            "messages": [invalid_msg],
            "turn_counter": 1,
        }
        mock_context["persistence"].load_afm_history.return_value = import_data

        args = {"session_id": "test"}

        result = await handle_afm_import_history(mock_context, args)

        assert "AFM Import Validation Failed" in result
        assert "Message 0 missing 'role' field" in result

    @pytest.mark.asyncio
    async def test_import_history_message_missing_content(self, mock_context):
        invalid_msg = Mock()
        invalid_msg.role = "user"
        del invalid_msg.content
        import_data = {
            "messages": [invalid_msg],
            "turn_counter": 1,
        }
        mock_context["persistence"].load_afm_history.return_value = import_data

        args = {"session_id": "test"}

        result = await handle_afm_import_history(mock_context, args)

        assert "AFM Import Validation Failed" in result
        assert "Message 0 missing 'content' field" in result

    @pytest.mark.asyncio
    async def test_import_history_message_invalid_role(self, mock_context):
        invalid_msg = Mock()
        invalid_msg.role = "invalid_role"
        invalid_msg.content = "Test"
        import_data = {
            "messages": [invalid_msg],
            "turn_counter": 1,
        }
        mock_context["persistence"].load_afm_history.return_value = import_data

        args = {"session_id": "test"}

        result = await handle_afm_import_history(mock_context, args)

        assert "AFM Import Validation Failed" in result
        assert "Message 0 has invalid role: invalid_role" in result

    @pytest.mark.asyncio
    async def test_import_history_turn_counter_not_int(self, mock_context, mock_message):
        import_data = {
            "messages": [mock_message],
            "turn_counter": "not an int",
        }
        mock_context["persistence"].load_afm_history.return_value = import_data

        args = {"session_id": "test"}

        result = await handle_afm_import_history(mock_context, args)

        assert "AFM Import Validation Failed" in result
        assert "'turn_counter' must be an integer" in result

    @pytest.mark.asyncio
    async def test_import_history_metadata_default_unknown(self, mock_context, mock_message):
        """Without metadata the time of the export is unknown."""
        import_data = {
            "messages": [mock_message],
            "turn_counter": 1,
        }
        mock_context["persistence"].load_afm_history.return_value = import_data

        args = {"session_id": "test"}

        result = await handle_afm_import_history(mock_context, args)

        assert "Exported at: unknown" in result
