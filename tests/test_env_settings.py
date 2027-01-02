"""Numbers from environment variables."""

import pytest

from src.env_settings import env_float, env_int


@pytest.mark.parametrize("value", [None, "", "  "])
def test_a_missing_or_empty_variable_has_the_default(monkeypatch, value):
    monkeypatch.delenv("LIMIT", raising=False)
    if value is not None:
        monkeypatch.setenv("LIMIT", value)
    assert (env_int("LIMIT", 5), env_float("LIMIT", 0.5)) == (5, 0.5)


def test_values_are_converted(monkeypatch):
    monkeypatch.setenv("LIMIT", " 12 ")
    assert (env_int("LIMIT", 5), env_float("LIMIT", 0.5)) == (12, 12.0)


@pytest.mark.parametrize(
    ("read", "value"),
    [(env_int, "1.5"), (env_int, "many"), (env_float, "many"), (env_float, "nan")],
)
def test_an_error_names_the_variable(monkeypatch, read, value):
    monkeypatch.setenv("LIMIT", value)
    with pytest.raises(ValueError, match=f"LIMIT must be a .*number, got '{value}'"):
        read("LIMIT", 5)
