"""Checks that a dictionary has exactly the keys of its type.

Python does not check a ``TypedDict`` at run time. The services use these functions, so that a
missing or misspelled key raises an error where the dictionary is created.
"""

from typing import Any


def contract_key_mismatch_message(
    *,
    contract_name: str,
    missing: list[str],
    extra: list[str],
) -> str:
    """Return the error message for missing and unexpected keys."""
    return f"{contract_name} keys mismatch: missing={missing} extra={extra}"


def validate_contract_keys(
    *,
    contract_name: str,
    payload: dict[str, Any],
    expected_keys: frozenset[str],
) -> None:
    """Raise ValueError unless ``payload`` has exactly the expected keys."""
    actual_keys = set(payload.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing or extra:
        raise ValueError(
            contract_key_mismatch_message(
                contract_name=contract_name,
                missing=missing,
                extra=extra,
            )
        )
