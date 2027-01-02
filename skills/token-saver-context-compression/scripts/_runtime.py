#!/usr/bin/env python3
"""Input functions that the scripts of the skill share."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from _external_adapters import adapt_input_to_text


def read_text_input(args: argparse.Namespace) -> str:
    """Return the text from ``--text``, ``--file`` or standard input."""
    if getattr(args, "text", ""):
        return args.text
    if getattr(args, "file", None):
        return Path(args.file).read_text(encoding="utf-8")
    return sys.stdin.read()


def read_json_input(args: argparse.Namespace) -> Any:
    """Return the JSON payload from ``--json``, ``--json-file`` or standard input."""
    if getattr(args, "json", ""):
        return json.loads(args.json)
    if getattr(args, "json_file", None):
        return json.loads(Path(args.json_file).read_text(encoding="utf-8"))
    raw = sys.stdin.read().strip()
    if not raw:
        raise ValueError("The JSON input is empty")
    return json.loads(raw)


def read_text_or_adapted_input(args: argparse.Namespace) -> tuple[str, dict[str, Any] | None]:
    """Return the input text. A JSON payload is converted to text first.

    Input that cannot be read ends the script with exit code 2, because exit code 1 means that the
    evidence is not sufficient.
    """
    try:
        return _read_input(args)
    except (OSError, ValueError) as error:
        print(f"The input cannot be read: {error}", file=sys.stderr)
        raise SystemExit(2) from None


def _read_input(args: argparse.Namespace) -> tuple[str, dict[str, Any] | None]:
    if getattr(args, "json", "") or getattr(args, "json_file", None):
        payload = read_json_input(args)
        adapter = getattr(args, "input_adapter", "raw_json")
        text, metadata = adapt_input_to_text(payload, adapter=adapter)
        return text, metadata
    return read_text_input(args), None
