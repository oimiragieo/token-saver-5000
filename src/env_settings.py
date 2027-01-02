"""Numbers that the server reads from environment variables."""

from __future__ import annotations

import math
import os


def env_int(name: str, default: int) -> int:
    """Return a whole number, or ``default`` if the variable is missing or empty.

    Raises:
        ValueError: If the value is not a whole number. The message names the variable.
    """
    value = os.getenv(name, "").strip()
    try:
        return int(value) if value else default
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got {value!r}") from None


def env_float(name: str, default: float) -> float:
    """Return a number, or ``default`` if the variable is missing or empty.

    Raises:
        ValueError: If the value is not a finite number. The message names the variable.
    """
    value = os.getenv(name, "").strip()
    try:
        number = float(value) if value else default
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return number
