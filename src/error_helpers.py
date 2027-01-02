"""Error messages that suggest similar values.

The suggestions come from ``difflib.get_close_matches``, for example "Did you mean 'quantum_paper'?"
for a misspelled file ID, node ID or option.
"""

import difflib
from typing import List, Optional, Any


class SmartError:
    """Create ``ValueError`` objects whose messages list similar and available values.

    The methods return the exception. The caller raises it.

    Example:
        >>> valid_ids = ["quantum_paper", "neural_nets", "blockchain_intro"]
        >>> raise SmartError.file_id_not_found("quantum_papper", valid_ids)
        ValueError: file_id 'quantum_papper' not found
        Tip: Did you mean 'quantum_paper'?
           Available: quantum_paper, neural_nets, blockchain_intro
    """

    @staticmethod
    def file_id_not_found(
        invalid_id: str,
        available_ids: List[str],
        n_suggestions: int = 3,
        cutoff: float = 0.6,
    ) -> ValueError:
        """Return an error for an unknown ``file_id``.

        Args:
            invalid_id: The ``file_id`` that was not found
            available_ids: The known values. The message lists at most five of them
            n_suggestions: Maximum number of suggestions
            cutoff: Minimum ``difflib`` similarity of a suggestion, from 0 to 1
        """
        matches = difflib.get_close_matches(
            invalid_id, available_ids, n=n_suggestions, cutoff=cutoff
        )
        msg = f"file_id '{invalid_id}' not found"

        if matches:
            if len(matches) == 1:
                msg += f"\nTip: Did you mean '{matches[0]}'?"
            else:
                suggestions = "', '".join(matches)
                msg += f"\nTip: Did you mean one of: '{suggestions}'?"

        if len(available_ids) <= 5:
            available_str = ", ".join(available_ids)
            msg += f"\n   Available: {available_str}"
        else:
            available_str = ", ".join(available_ids[:5])
            msg += f"\n   Available ({len(available_ids)} total): {available_str}, ..."

        return ValueError(msg)

    @staticmethod
    def node_id_not_found(
        invalid_id: str,
        available_ids: List[str],
        file_id: str,
        n_suggestions: int = 3,
        cutoff: float = 0.6,
    ) -> ValueError:
        """Return an error for an unknown ``node_id``.

        Args:
            invalid_id: The ``node_id`` that was not found
            available_ids: The node identifiers of the file. The message shows their format
            file_id: The file that was searched
            n_suggestions: Maximum number of suggestions
            cutoff: Minimum ``difflib`` similarity of a suggestion, from 0 to 1
        """
        matches = difflib.get_close_matches(
            invalid_id, available_ids, n=n_suggestions, cutoff=cutoff
        )

        msg = f"node_id '{invalid_id}' not found in file '{file_id}'"

        if matches:
            if len(matches) == 1:
                msg += f"\nTip: Did you mean '{matches[0]}'?"
            else:
                suggestions = "', '".join(matches)
                msg += f"\nTip: Did you mean one of: '{suggestions}'?"

        msg += f"\n   File '{file_id}' has {len(available_ids)} nodes"
        if available_ids:
            msg += f"\n   Format: '{available_ids[0].rsplit('_n', 1)[0]}_nX' where X = 0 to {len(available_ids)-1}"

        return ValueError(msg)

    @staticmethod
    def invalid_enum_value(
        invalid_value: str,
        valid_values: List[str],
        enum_name: str = "value",
        n_suggestions: int = 3,
        cutoff: float = 0.6,
    ) -> ValueError:
        """Return an error for a value that is not one of the valid options.

        Args:
            invalid_value: The value that was not recognized
            valid_values: All valid options. The message lists them
            enum_name: Name of the parameter, for example "fidelity_level"
            n_suggestions: Maximum number of suggestions
            cutoff: Minimum ``difflib`` similarity of a suggestion, from 0 to 1
        """
        matches = difflib.get_close_matches(
            invalid_value, valid_values, n=n_suggestions, cutoff=cutoff
        )

        msg = f"Invalid {enum_name}: '{invalid_value}'"

        if matches:
            if len(matches) == 1:
                msg += f"\nTip: Did you mean '{matches[0]}'?"
            else:
                suggestions = "', '".join(matches)
                msg += f"\nTip: Did you mean one of: '{suggestions}'?"

        valid_str = ", ".join(valid_values)
        msg += f"\n   Valid options: {valid_str}"

        return ValueError(msg)

    @staticmethod
    def invalid_parameter(
        param_name: str,
        param_value: Any,
        expected_type: str,
        constraints: Optional[str] = None,
    ) -> ValueError:
        """Return an error for a parameter value of the wrong type or range.

        Args:
            param_name: Name of the parameter
            param_value: The rejected value. The message contains it
            expected_type: Description of the expected type, for example "positive integer"
            constraints: Description of further limits, for example "between 1 and 1000"
        """
        msg = f"Invalid {param_name}: {param_value}"
        msg += f"\nTip: Expected {expected_type}"

        if constraints:
            msg += f" ({constraints})"

        return ValueError(msg)

    @staticmethod
    def missing_required_field(field_name: str, parent_object: str = "input") -> ValueError:
        """Return an error for a required field that the caller omitted.

        Args:
            field_name: Name of the missing field
            parent_object: Name of the tool or object that requires the field
        """
        msg = f"Missing required field '{field_name}' in {parent_object}"
        msg += "\nTip: Provide a value for this field"
        return ValueError(msg)


def suggest_file_id(invalid_id: str, available_ids: List[str]) -> str:
    """Return a "Did you mean" question for a file ID, or an empty string without a close match."""
    matches = difflib.get_close_matches(invalid_id, available_ids, n=1, cutoff=0.6)
    if matches:
        return f"Did you mean '{matches[0]}'?"
    return ""


def suggest_node_id(invalid_id: str, available_ids: List[str]) -> str:
    """Return a "Did you mean" question for a node ID, or an empty string without a close match."""
    matches = difflib.get_close_matches(invalid_id, available_ids, n=1, cutoff=0.6)
    if matches:
        return f"Did you mean '{matches[0]}'?"
    return ""


def suggest_enum(invalid_value: str, valid_values: List[str]) -> str:
    """Return a "Did you mean" question for an option, or an empty string without a close match."""
    matches = difflib.get_close_matches(invalid_value, valid_values, n=1, cutoff=0.6)
    if matches:
        return f"Did you mean '{matches[0]}'?"
    return ""
