"""Compare the token usage with limits for the session, the day and the month."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, replace
from typing import Any

from .bounded_registry import BoundedDict
from .constants import MAX_SAVINGS_TRACKERS

# Maximum number of tool names per session
_MAX_TOOLS = 200


@dataclass
class BudgetLimit:
    """A limit and the tokens used so far."""

    name: str  # "session", "daily", "monthly"
    max_tokens: int
    current_tokens: int = 0
    alert_thresholds: list[float] = field(default_factory=lambda: [0.5, 0.75, 0.9])

    @property
    def usage_pct(self) -> float:
        if self.max_tokens <= 0:
            return 0.0
        return min(self.current_tokens / self.max_tokens * 100, 100.0)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_tokens - self.current_tokens)

    @property
    def alert_level(self) -> str:
        """Return "ok", "info", "warning" or "critical", depending on the thresholds."""
        ratio = self.current_tokens / self.max_tokens if self.max_tokens > 0 else 0
        if ratio >= self.alert_thresholds[-1]:
            return "critical"
        if len(self.alert_thresholds) >= 2 and ratio >= self.alert_thresholds[-2]:
            return "warning"
        if len(self.alert_thresholds) >= 3 and ratio >= self.alert_thresholds[-3]:
            return "info"
        return "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_tokens": self.max_tokens,
            "current_tokens": self.current_tokens,
            "remaining_tokens": self.remaining_tokens,
            "usage_pct": round(self.usage_pct, 1),
            "alert_level": self.alert_level,
        }


@dataclass
class BudgetCheckResult:
    """Usage of all limits and the projected usage."""

    limits: list[BudgetLimit]
    overall_status: str = "ok"
    projected_daily_tokens: int = 0
    projected_monthly_tokens: int = 0
    tokens_by_tool: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "limits": [lim.to_dict() for lim in self.limits],
            "projected_daily_tokens": self.projected_daily_tokens,
            "projected_monthly_tokens": self.projected_monthly_tokens,
            "tokens_by_tool": self.tokens_by_tool,
        }


class TokenBudgetMonitor:
    """Records token usage and compares it with the limits."""

    def __init__(
        self,
        session_limit: int = 0,
        daily_limit: int = 0,
        monthly_limit: int = 0,
        alert_thresholds: list[float] | None = None,
    ):
        self._thresholds = alert_thresholds or [0.5, 0.75, 0.9]
        self._session_default = session_limit
        self._sessions = BoundedDict(MAX_SAVINGS_TRACKERS)
        self._tools = BoundedDict(MAX_SAVINGS_TRACKERS)
        self._daily = BudgetLimit("daily", daily_limit, 0, self._thresholds)
        self._monthly = BudgetLimit("monthly", monthly_limit, 0, self._thresholds)
        self._start_time = time.time()
        self._date = time.gmtime(self._start_time)[:3]
        self._total_tokens = 0

    def _limits_for(self, session_id: str) -> tuple[BudgetLimit, BudgetLimit, BudgetLimit]:
        today = time.gmtime(time.time())[:3]
        if today != self._date:
            self._daily.current_tokens = 0
            if today[:2] != self._date[:2]:
                self._monthly.current_tokens = 0
            self._date = today
        if session_id not in self._sessions:
            self._sessions[session_id] = BudgetLimit(
                "session", self._session_default, 0, self._thresholds
            )
        return self._sessions[session_id], self._daily, self._monthly

    def configure(
        self,
        session_id: str,
        *,
        session_limit: int | None = None,
        daily_limit: int | None = None,
        monthly_limit: int | None = None,
    ) -> None:
        """Change the limits that are passed and keep the recorded usage."""
        for limit, maximum in zip(
            self._limits_for(session_id), (session_limit, daily_limit, monthly_limit), strict=True
        ):
            if maximum is not None:
                limit.max_tokens = maximum

    def record_usage(
        self, tokens: int, tool_name: str = "", *, session_id: str = "default"
    ) -> None:
        """Add tokens to the session, the day and the month.

        Usage is also recorded without a limit, because a limit can be set later.

        Args:
            tokens: Number of used tokens
            tool_name: Tool that used them. The session keeps a total for each named tool.
            session_id: Session that used them
        """
        if tokens < 0:
            raise ValueError("Token usage cannot be negative")
        for limit in self._limits_for(session_id):
            limit.current_tokens += tokens
        self._total_tokens += tokens
        if tool_name:
            tools = self._tools.setdefault(session_id, BoundedDict(_MAX_TOOLS))
            tools[tool_name] = tools.get(tool_name, 0) + tokens

    def check_budget(self, *, session_id: str = "default") -> BudgetCheckResult:
        """Return the active limits of a session, the day and the month with their usage."""
        session, daily, monthly = self._limits_for(session_id)
        limits = [replace(limit) for limit in (session, daily, monthly) if limit.max_tokens > 0]
        statuses = [lim.alert_level for lim in limits]

        if "critical" in statuses:
            overall = "critical"
        elif "warning" in statuses:
            overall = "warning"
        elif "info" in statuses:
            overall = "info"
        else:
            overall = "ok"

        projected_daily = 0
        projected_monthly = 0
        elapsed_hours = (time.time() - self._start_time) / 3600
        if elapsed_hours > 1 / 60:
            # On the first day, the projection assumes 8 working hours per day and 22 working days
            # per month. After that, the average includes nights and days off.
            days = max(elapsed_hours / 24, min(elapsed_hours, 8) / 8)
            average = int(self._total_tokens / days)
            projected_daily = max(average, daily.current_tokens)
            projected_monthly = max(
                average * (30 if elapsed_hours > 24 else 22), monthly.current_tokens
            )

        return BudgetCheckResult(
            limits=limits,
            overall_status=overall,
            projected_daily_tokens=projected_daily,
            projected_monthly_tokens=projected_monthly,
            tokens_by_tool=dict(
                sorted(self._tools.get(session_id, {}).items(), key=lambda item: -item[1])
            ),
        )

    def get_limit(self, name: str, *, session_id: str = "default") -> BudgetLimit | None:
        return next(
            (
                limit
                for limit in self._limits_for(session_id)
                if limit.name == name and limit.max_tokens > 0
            ),
            None,
        )

    @property
    def active_limits(self) -> list[str]:
        return [limit.name for limit in self._limits_for("default") if limit.max_tokens > 0]

    def reset(self, name: str | None = None) -> None:
        """Reset the usage of one limit, or of all limits if no name is passed."""
        if name is None or name == "session":
            for limit in self._sessions.values():
                limit.current_tokens = 0
            self._tools.clear()
        for limit in (self._daily, self._monthly):
            if name is None or name == limit.name:
                limit.current_tokens = 0
        if name is None:
            self._start_time = time.time()
            self._total_tokens = 0


def create_budget_monitor() -> TokenBudgetMonitor:
    """Create a monitor with the limits from the TOKEN_BUDGET_* environment variables."""
    return TokenBudgetMonitor(
        session_limit=int(os.getenv("TOKEN_BUDGET_SESSION", "0")),
        daily_limit=int(os.getenv("TOKEN_BUDGET_DAILY", "0")),
        monthly_limit=int(os.getenv("TOKEN_BUDGET_MONTHLY", "0")),
    )
