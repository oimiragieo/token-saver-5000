"""Checks of tool arguments that run before the handlers."""

import math
from collections.abc import Callable
from typing import Any

from .safe_identifier import (
    new_document_id_error,
    reserved_prefix_error,
    validate_safe_storage_id,
)
from .text_files import without_byte_order_mark

_VALIDATORS: dict[str, Callable[[dict[str, Any]], list[str]]] = {}


def _register(tool_name: str):
    """Register the decorated function as the check of a tool."""

    def decorator(func):
        _VALIDATORS[tool_name] = func
        return func

    return decorator


def clean_arguments(args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return the arguments with valid text, and the errors in their numbers.

    JSON allows values that later steps cannot store or calculate with. Half of an emoji, which is
    the result of cutting a text in JavaScript, becomes the replacement character U+FFFD. A byte
    order mark at the start is removed. Node.js leaves it in the text of a file.
    """
    cleaned: dict[str, Any] = {}
    errors = []
    for name, value in args.items():
        try:
            cleaned[name] = _clean_value(value)
        except RecursionError:
            errors.append(f"{name} is nested too deeply")
        except ValueError as error:
            errors.append(f"{name} {error}")
    return cleaned, errors


def _clean_value(value: Any) -> Any:
    if isinstance(value, str):
        return _valid_text(value)
    if isinstance(value, dict):
        return {_clean_value(key): _clean_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("must contain only finite numbers")
    if isinstance(value, int) and abs(value) >= 2**64:
        raise ValueError("contains a number with more than 64 bits")
    return value


def _valid_text(text: str) -> str:
    """Remove a byte order mark and replace surrogates that are not part of a pair."""
    text = without_byte_order_mark(text)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return text


def validate_tool_input(tool_name: str, args: dict[str, Any]) -> list[str]:
    """Return the errors in the arguments of a tool. The list is empty for valid arguments."""
    validator = _VALIDATORS.get(tool_name)
    if validator is None:
        return []
    return validator(args)


@_register("search_semantic")
def _validate_search(args: dict[str, Any]) -> list[str]:
    errors = []
    query = args.get("query", "")
    if len(query.strip()) < 3:
        errors.append("query must be at least 3 characters for meaningful search")
    top_k = args.get("top_k")
    if top_k is not None and (top_k < 1 or top_k > 100):
        errors.append("top_k must be between 1 and 100")
    return errors


@_register("ingest_context")
def _validate_ingest(args: dict[str, Any]) -> list[str]:
    errors = []
    text = args.get("text", "")
    file_url = args.get("file_url")
    # With file_url, the handler loads the text and checks that only one of them is given.
    if not file_url and (not text or len(text.strip()) == 0):
        errors.append("text cannot be empty or whitespace-only")
    file_id = args.get("file_id", "")
    if file_id:
        error = new_document_id_error(file_id)
        if error:
            errors.append(error)
    return errors


@_register("modulate_region")
def _validate_modulate(args: dict[str, Any]) -> list[str]:
    errors = []
    # node_id is a short form for a list with one node.
    node_ids = args.get("node_ids") or ([args["node_id"]] if args.get("node_id") else [])
    if not node_ids:
        errors.append("node_ids (or node_id) must not be empty")
    return errors


@_register("ingest_multimodal")
def _validate_multimodal(args: dict[str, Any]) -> list[str]:
    error = reserved_prefix_error(str(args.get("doc_id", "")), "doc_id")
    return [error] if error else []


@_register("delete_document")
def _validate_delete(args: dict[str, Any]) -> list[str]:
    errors = []
    file_id = args.get("file_id", "")
    if not file_id or len(file_id.strip()) == 0:
        errors.append("file_id is required for deletion")
    else:
        error = validate_safe_storage_id(
            file_id, "file_id", allow_subdirs=True, allow_reserved_prefix=False
        )
        if error:
            errors.append(error)
    return errors


@_register("batch_ingest_documents")
def _validate_batch_ingest(args: dict[str, Any]) -> list[str]:
    errors = []
    documents = args.get("documents", [])
    if not documents:
        errors.append("documents list cannot be empty")
    if len(documents) > 100:
        errors.append("batch size must not exceed 100 documents")
    for doc in documents:
        if not isinstance(doc, dict):
            continue
        doc_file_id = doc.get("file_id", "")
        if doc_file_id:
            error = new_document_id_error(doc_file_id)
            if error:
                errors.append(f"documents[].{error}")
    return errors
