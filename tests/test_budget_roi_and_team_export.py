"""Tests for the ROI calculator, the budget monitor and the team export."""

from __future__ import annotations

import calendar
import csv
import io
import json

import pytest

from src.budget_monitor import BudgetLimit, TokenBudgetMonitor, create_budget_monitor
from src.team_export import TeamExporter, TeamMemberStats


@pytest.mark.asyncio
async def test_calculate_roi_defaults():
    from src.handlers.token_optimization_handlers import handle_calculate_roi

    result = json.loads(await handle_calculate_roi({}, {}))
    assert result["status"] == "success"
    assert result["model"] == "claude-sonnet-4-6"
    assert result["tokens_per_day"] == 500_000
    assert result["team_size"] == 1
    assert result["compression_ratio"] == 0.85
    assert result["cost_without_monthly"] > 0
    assert result["cost_with_monthly"] < result["cost_without_monthly"]
    assert result["dollars_saved_monthly"] > 0
    assert result["roi_multiplier"] > 0
    assert "comparison" in result
    assert result["model"] in result["available_models"]
    assert result["price_is_known"] is True


@pytest.mark.asyncio
async def test_calculate_roi_says_when_the_price_of_a_model_is_unknown():
    from src.handlers.token_optimization_handlers import handle_calculate_roi

    result = json.loads(await handle_calculate_roi({}, {"model": "unknown-model"}))
    assert result["price_is_known"] is False
    assert result["price_per_million_tokens"] == 3.0


@pytest.mark.asyncio
async def test_calculate_roi_custom_params():
    from src.handlers.token_optimization_handlers import handle_calculate_roi

    result = json.loads(
        await handle_calculate_roi(
            {},
            {
                "model": "gpt-4o",
                "tokens_per_day": 1_000_000,
                "team_size": 10,
                "compression_ratio": 0.90,
            },
        )
    )
    assert result["model"] == "gpt-4o"
    assert result["team_size"] == 10
    assert result["compression_ratio"] == 0.90
    # 10 users at $49 each
    assert result["pro_plan_cost_monthly"] == 490.0
    assert result["monthly_tokens"] == 1_000_000 * 22 * 10


@pytest.mark.asyncio
async def test_calculate_roi_reports_when_savings_cover_the_price():
    from src.handlers.token_optimization_handlers import handle_calculate_roi

    # 10 million tokens at $3 per million and a reduction of 50 % save $15 on each working day.
    args = {"tokens_per_day": 10_000_000, "compression_ratio": 0.5}
    result = json.loads(await handle_calculate_roi({}, args))
    assert result["payback_working_days"] == 4
    assert "4 working days" in result["comparison"]

    result = json.loads(await handle_calculate_roi({}, {**args, "tokens_per_day": 10_000}))
    assert result["payback_working_days"] is None
    assert result["net_savings_monthly"] < 0
    assert "do not cover" in result["comparison"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"compression_ratio": 1.5},
        {"compression_ratio": -0.1},
        {"tokens_per_day": -1},
        {"team_size": 0},
        {"compression_ratio": "high"},
    ],
)
async def test_calculate_roi_rejects_values_out_of_range(arguments):
    from src.handlers.token_optimization_handlers import handle_calculate_roi

    with pytest.raises(ValueError, match=next(iter(arguments))):
        await handle_calculate_roi({}, arguments)


@pytest.mark.asyncio
async def test_calculate_roi_unknown_model_uses_default():
    from src.handlers.token_optimization_handlers import handle_calculate_roi

    result = json.loads(await handle_calculate_roi({}, {"model": "unknown-model-xyz"}))
    assert result["status"] == "success"
    assert result["cost_without_monthly"] > 0


@pytest.mark.asyncio
async def test_calculate_roi_zero_compression():
    """Without a reduction of tokens the cost stays the same."""
    from src.handlers.token_optimization_handlers import handle_calculate_roi

    result = json.loads(await handle_calculate_roi({}, {"compression_ratio": 0.0}))
    assert result["dollars_saved_monthly"] == 0
    assert result["cost_with_monthly"] == result["cost_without_monthly"]


@pytest.mark.asyncio
async def test_calculate_roi_full_compression():
    from src.handlers.token_optimization_handlers import handle_calculate_roi

    result = json.loads(await handle_calculate_roi({}, {"compression_ratio": 1.0}))
    assert result["cost_with_monthly"] == 0
    assert result["dollars_saved_monthly"] == result["cost_without_monthly"]


@pytest.mark.asyncio
async def test_calculate_roi_comparison_format():
    from src.handlers.token_optimization_handlers import handle_calculate_roi

    result = json.loads(await handle_calculate_roi({}, {}))
    comp = result["comparison"]
    for label in ("Without compression:", "With compression:", "Pro plan:", "Net savings:"):
        assert label in comp


class TestBudgetLimit:
    def test_usage_pct(self):
        limit = BudgetLimit("test", 1000, 500)
        assert limit.usage_pct == 50.0

    def test_remaining_tokens(self):
        limit = BudgetLimit("test", 1000, 750)
        assert limit.remaining_tokens == 250

    def test_remaining_clamped_to_zero(self):
        limit = BudgetLimit("test", 1000, 1500)
        assert limit.remaining_tokens == 0

    def test_alert_level_ok(self):
        limit = BudgetLimit("test", 1000, 100)
        assert limit.alert_level == "ok"

    def test_alert_level_info(self):
        limit = BudgetLimit("test", 1000, 550)
        assert limit.alert_level == "info"

    def test_alert_level_warning(self):
        limit = BudgetLimit("test", 1000, 800)
        assert limit.alert_level == "warning"

    def test_alert_level_critical(self):
        limit = BudgetLimit("test", 1000, 950)
        assert limit.alert_level == "critical"

    def test_to_dict(self):
        limit = BudgetLimit("session", 1000, 500)
        d = limit.to_dict()
        assert d["name"] == "session"
        assert d["usage_pct"] == 50.0
        assert d["alert_level"] == "info"


class TestTokenBudgetMonitor:
    def test_no_limits_configured(self):
        monitor = TokenBudgetMonitor()
        assert monitor.active_limits == []
        result = monitor.check_budget()
        assert result.overall_status == "ok"

    def test_session_limit(self):
        monitor = TokenBudgetMonitor(session_limit=10000)
        assert "session" in monitor.active_limits
        monitor.record_usage(5000, "ingest_context")
        result = monitor.check_budget()
        assert result.limits[0].current_tokens == 5000

    def test_multiple_limits(self):
        monitor = TokenBudgetMonitor(session_limit=10000, daily_limit=50000)
        monitor.record_usage(8000)
        for limit in monitor.check_budget().limits:
            assert limit.current_tokens == 8000

    def test_critical_status_propagates(self):
        monitor = TokenBudgetMonitor(session_limit=1000)
        monitor.record_usage(950)
        result = monitor.check_budget()
        assert result.overall_status == "critical"

    def test_reset_specific_limit(self):
        monitor = TokenBudgetMonitor(session_limit=1000, daily_limit=5000)
        monitor.record_usage(500)
        monitor.reset("session")
        session = monitor.get_limit("session")
        daily = monitor.get_limit("daily")
        assert session.current_tokens == 0
        assert daily.current_tokens == 500

    def test_reset_all(self):
        monitor = TokenBudgetMonitor(session_limit=1000, daily_limit=5000)
        monitor.record_usage(500)
        monitor.reset()
        for limit in monitor.check_budget().limits:
            assert limit.current_tokens == 0

    def test_zero_max_tokens(self):
        limit = BudgetLimit("test", 0, 0)
        assert limit.usage_pct == 0.0
        assert limit.alert_level == "ok"


class TestCreateBudgetMonitor:
    def test_from_env(self, monkeypatch):
        monkeypatch.setenv("TOKEN_BUDGET_SESSION", "50000")
        monkeypatch.setenv("TOKEN_BUDGET_DAILY", "200000")
        monitor = create_budget_monitor()
        assert "session" in monitor.active_limits
        assert "daily" in monitor.active_limits


@pytest.mark.asyncio
async def test_check_budget_handler_no_limits():
    from src.handlers.token_optimization_handlers import handle_check_budget

    result = json.loads(await handle_check_budget({}, {"workspace_id": "test_no_limits_unique_1"}))
    assert result["status"] == "success"
    assert result["overall_status"] == "ok"


@pytest.mark.asyncio
async def test_check_budget_handler_with_recording():
    from src.handlers.token_optimization_handlers import handle_check_budget

    result = json.loads(
        await handle_check_budget(
            {},
            {
                "workspace_id": "test_budget_record_unique_1",
                "session_limit": 10000,
                "record_tokens": 5000,
                "tool_name": "ingest_context",
            },
        )
    )
    assert result["status"] == "success"
    assert any(lim["current_tokens"] == 5000 for lim in result["limits"])


class TestTeamMemberStats:
    def test_tokens_saved(self):
        stats = TeamMemberStats("alice", 5, 100000, 15000, 50)
        assert stats.tokens_saved == 85000

    def test_savings_pct(self):
        stats = TeamMemberStats("alice", 5, 100000, 15000, 50)
        assert stats.savings_pct == 85.0

    def test_zero_original(self):
        stats = TeamMemberStats("bob", 1, 0, 0, 0)
        assert stats.savings_pct == 0.0

    def test_to_dict(self):
        stats = TeamMemberStats("alice", 5, 100000, 15000, 50)
        d = stats.to_dict()
        assert d["user_id"] == "alice"
        assert d["tokens_saved"] == 85000
        assert d["savings_pct"] == 85.0


class TestTeamExporter:
    def _sample_exporter(self) -> TeamExporter:
        exporter = TeamExporter()
        exporter.add_member_stats("alice", 10, 500000, 75000, 100)
        exporter.add_member_stats("bob", 5, 200000, 40000, 40)
        return exporter

    def test_build_report(self):
        exporter = self._sample_exporter()
        report = exporter.build_report()
        assert report.total_original_tokens == 700000
        assert report.total_compressed_tokens == 115000
        assert report.total_tokens_saved == 585000
        assert report.total_sessions == 15
        assert len(report.members) == 2

    def test_accumulate_member_stats(self):
        exporter = TeamExporter()
        exporter.add_member_stats("alice", 5, 100000, 15000, 20)
        exporter.add_member_stats("alice", 5, 100000, 15000, 20)
        report = exporter.build_report()
        assert len(report.members) == 1
        assert report.members[0].sessions == 10
        assert report.members[0].total_original_tokens == 200000

    def test_export_json(self):
        exporter = self._sample_exporter()
        data = json.loads(exporter.export_json())
        assert data["total_tokens_saved"] == 585000
        assert len(data["members"]) == 2

    def test_export_csv(self):
        exporter = self._sample_exporter()
        csv_text = exporter.export_csv()
        reader = csv.reader(io.StringIO(csv_text))
        rows = list(reader)
        assert rows[0][0] == "user_id"
        assert rows[-1][0] == "TOTAL"
        assert len(rows) == 4  # Header, two members and the total

    def test_export_prometheus(self):
        exporter = self._sample_exporter()
        prom = exporter.export_prometheus()
        assert "gotcontext_tokens_saved_total 585000" in prom
        assert 'gotcontext_member_tokens_saved{user_id="alice"}' in prom
        assert "# TYPE gotcontext_tokens_saved_total counter" in prom

    def test_empty_report(self):
        exporter = TeamExporter()
        report = exporter.build_report()
        assert report.total_tokens_saved == 0
        assert report.overall_savings_pct == 0.0

    def test_members_sorted_by_savings(self):
        exporter = TeamExporter()
        exporter.add_member_stats("low_saver", 1, 1000, 800, 5)
        exporter.add_member_stats("high_saver", 1, 10000, 1000, 50)
        report = exporter.build_report()
        assert report.members[0].user_id == "high_saver"


@pytest.mark.asyncio
async def test_export_team_data_json():
    from src.handlers.token_optimization_handlers import handle_export_team_data

    result = json.loads(
        await handle_export_team_data(
            {},
            {
                "members": [
                    {
                        "user_id": "alice",
                        "sessions": 10,
                        "original_tokens": 100000,
                        "compressed_tokens": 15000,
                        "operations": 50,
                    },
                ],
                "format": "json",
            },
        )
    )
    assert result["status"] == "success"
    assert result["format"] == "json"
    assert result["summary"]["total_tokens_saved"] == 85000


@pytest.mark.asyncio
async def test_export_team_data_csv():
    from src.handlers.token_optimization_handlers import handle_export_team_data

    result = json.loads(
        await handle_export_team_data(
            {},
            {
                "members": [
                    {"user_id": "alice", "original_tokens": 50000, "compressed_tokens": 10000},
                ],
                "format": "csv",
            },
        )
    )
    assert "user_id" in result["data"]
    assert "TOTAL" in result["data"]


@pytest.mark.asyncio
async def test_export_team_data_prometheus():
    from src.handlers.token_optimization_handlers import handle_export_team_data

    result = json.loads(
        await handle_export_team_data(
            {},
            {
                "members": [
                    {
                        "user_id": "bob",
                        "original_tokens": 200000,
                        "compressed_tokens": 30000,
                        "operations": 20,
                    },
                ],
                "format": "prometheus",
            },
        )
    )
    assert "gotcontext_tokens_saved_total" in result["data"]
    assert "bob" in result["data"]


@pytest.mark.asyncio
async def test_export_team_data_empty():
    from src.handlers.token_optimization_handlers import handle_export_team_data

    result = json.loads(await handle_export_team_data({}, {"members": [], "format": "json"}))
    assert result["status"] == "success"
    assert result["summary"]["total_tokens_saved"] == 0


def test_daily_and_monthly_rollover_use_utc_on_reads_and_writes(monkeypatch):
    from datetime import datetime, timezone

    def at(day):
        instant = datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()
        monkeypatch.setattr("time.time", lambda: instant)

    at("2026-12-30T23:59:59")
    monitor = TokenBudgetMonitor(session_limit=100, daily_limit=100, monthly_limit=300)
    monitor.record_usage(99)
    at("2026-12-31T00:00:00")
    assert [lim.current_tokens for lim in monitor.check_budget().limits] == [99, 0, 99]
    monitor.record_usage(1)
    at("2027-01-01T00:01:00")
    monitor.record_usage(3)
    assert [lim.current_tokens for lim in monitor.check_budget().limits] == [103, 3, 3]
    assert monitor.get_limit("daily").usage_pct == 3


@pytest.mark.asyncio
async def test_budget_handler_defaults_reconfiguration_and_scopes(monkeypatch):
    from src.handlers.token_optimization_handlers import handle_check_budget

    monkeypatch.setenv("TOKEN_BUDGET_SESSION", "10")
    monkeypatch.setenv("TOKEN_BUDGET_DAILY", "100")
    monkeypatch.setenv("TOKEN_BUDGET_MONTHLY", "0")

    async def check(session_id, **kwargs):
        args = {"workspace_id": "budget-scenarios", "session_id": session_id, **kwargs}
        response = json.loads(await handle_check_budget({}, args))
        return {
            lim["name"]: (lim["max_tokens"], lim["current_tokens"]) for lim in response["limits"]
        }

    assert await check("one", record_tokens=9) == {"session": (10, 9), "daily": (100, 9)}
    assert await check("two", record_tokens=4) == {"session": (10, 4), "daily": (100, 13)}
    assert await check("one", session_limit=20, monthly_limit=500) == {
        "session": (20, 9),
        "daily": (100, 13),
        "monthly": (500, 13),
    }
    assert await check("one", session_limit=0) == {"daily": (100, 13), "monthly": (500, 13)}
    assert await check("two") == {"session": (10, 4), "daily": (100, 13), "monthly": (500, 13)}
    assert await check("two", user_id="other") == {"session": (10, 0), "daily": (100, 0)}


@pytest.mark.asyncio
async def test_budget_reports_the_tokens_of_each_tool_in_the_session():
    from src.handlers.token_optimization_handlers import handle_check_budget

    async def record(session, **arguments):
        scope = {"workspace_id": "budget-by-tool", "session_id": session}
        result = json.loads(await handle_check_budget({}, {**scope, **arguments}))
        return result["tokens_by_tool"]

    await record("first", record_tokens=100, tool_name="search_semantic")
    await record("first", record_tokens=50)
    await record("first", record_tokens=300, tool_name="ingest_context")
    by_tool = await record("first", record_tokens=20, tool_name="search_semantic")

    assert list(by_tool.items()) == [("ingest_context", 300), ("search_semantic", 120)]
    assert await record("second") == {}


def test_reset_clears_the_tokens_of_each_tool():
    monitor = TokenBudgetMonitor()
    monitor.record_usage(10, "ingest_context")
    monitor.reset("daily")
    assert monitor.check_budget().tokens_by_tool == {"ingest_context": 10}
    monitor.reset("session")
    assert monitor.check_budget().tokens_by_tool == {}


def test_the_projection_includes_nights_and_is_never_below_the_recorded_usage(monkeypatch):
    now = [calendar.timegm((2027, 1, 4, 9, 0, 0))]
    monkeypatch.setattr("src.budget_monitor.time.time", lambda: now[0])
    monitor = TokenBudgetMonitor(monthly_limit=40_000_000)

    def work(hours: int) -> tuple[int, int]:
        """Use 125,000 tokens per hour and return the projection for a day and a month."""
        for _ in range(hours):
            now[0] += 3600
            monitor.record_usage(125_000)
        result = monitor.check_budget()
        return result.projected_daily_tokens, result.projected_monthly_tokens

    assert work(4) == (1_000_000, 22_000_000)
    assert work(4) == (1_000_000, 22_000_000)
    now[0] += 6 * 3600  # 23:00 on the first day
    assert work(0) == (1_000_000, 22_000_000)

    for _ in range(9):
        now[0] += 10 * 3600  # 09:00 on the next day
        work(8)
        now[0] += 6 * 3600
    daily, monthly = work(0)
    assert 1_000_000 <= daily < 1_100_000
    assert monthly == daily * 30

    now[0] += 10 * 3600
    monitor.record_usage(50_000_000)
    assert monitor.check_budget().projected_daily_tokens == 50_000_000
