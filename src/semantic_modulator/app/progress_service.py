"""Progress bars as text."""


class ProgressRenderService:
    """Create progress bars as text."""

    @staticmethod
    def create_progress_bar(percentage: float, width: int = 40) -> str:
        """Return a bar with a status label: OK below 80%, WARN from 80% and CRIT from 100%."""
        if percentage >= 100:
            return f"[{'█' * width}] [CRIT] FULL"
        filled = int((percentage / 100) * width)
        bar = "█" * filled + "░" * (width - filled)
        status = "WARN" if percentage >= 80 else "OK"
        return f"[{bar}] [{status}] {percentage:.0f}%"
