"""Tools that read caller-supplied paths must stay inside the allowed directories (CWE-22)."""

import json
import threading

import pytest

from src.dataset_registry import DatasetRegistry
from src.handlers.experiment_handlers import handle_create_dataset
from src.handlers.token_optimization_handlers import (
    handle_detect_dead_code,
    handle_discover_savings,
)
from src.path_validator import PathValidator

CASE = {
    "case_id": "c1",
    "name": "case",
    "text": "private text",
    "min_compression_ratio": 1.0,
    "min_token_savings_pct": 0.0,
}


@pytest.fixture
def allowed(tmp_path):
    directory = tmp_path / "allowed"
    directory.mkdir()
    return directory


@pytest.fixture
def context(allowed):
    return {
        "path_validator": PathValidator([str(allowed)]),
        "dataset_registry": DatasetRegistry(seed_defaults=False),
    }


def _dataset_args(path):
    return {"name": "d", "description": "d", "source_path": str(path)}


@pytest.mark.asyncio
async def test_create_dataset_reads_allowed_files(context, allowed):
    corpus = allowed / "corpus.json"
    corpus.write_text(json.dumps({"cases": [CASE]}), encoding="utf-8")
    result = json.loads(await handle_create_dataset(context, _dataset_args(corpus)))
    assert result["dataset"]["cases"][0]["text"] == "private text"


@pytest.mark.asyncio
async def test_create_dataset_rejects_outside_paths_without_revealing_existence(context, tmp_path):
    present = tmp_path / "present.json"
    present.write_text(json.dumps({"cases": [CASE]}), encoding="utf-8")
    not_json = tmp_path / "passwd"
    not_json.write_text("root:x:0:0", encoding="utf-8")

    messages = set()
    for path in (present, not_json, tmp_path / "absent.json"):
        with pytest.raises(ValueError) as error:
            await handle_create_dataset(context, _dataset_args(path))
        messages.add(str(error.value))
    assert len(messages) == 1, messages
    assert str(tmp_path) not in messages.pop()


@pytest.mark.asyncio
async def test_create_dataset_caps_the_file_size(context, allowed, monkeypatch):
    monkeypatch.setattr("src.handlers.experiment_handlers.MAX_TEXT_LENGTH_BYTES", 64)
    corpus = allowed / "big.json"
    corpus.write_text(json.dumps({"cases": [{**CASE, "text": "x" * 100}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="too large"):
        await handle_create_dataset(context, _dataset_args(corpus))


@pytest.mark.asyncio
async def test_create_dataset_fails_closed_without_a_validator(context, allowed):
    corpus = allowed / "corpus.json"
    corpus.write_text(json.dumps({"cases": [CASE]}), encoding="utf-8")
    del context["path_validator"]
    with pytest.raises(ValueError):
        await handle_create_dataset(context, _dataset_args(corpus))


@pytest.mark.asyncio
async def test_detect_dead_code_scans_only_allowed_directories(context, allowed, tmp_path):
    (allowed / "main.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "secret_module.py").write_text("x = 1\n", encoding="utf-8")

    inside = json.loads(await handle_detect_dead_code(context, {"directory": str(allowed)}))
    assert inside["total_files"] == 1

    replies = {
        await handle_detect_dead_code(context, {"directory": str(path)})
        for path in (tmp_path, tmp_path / "absent")
    }
    assert len(replies) == 1, "existing and missing directories must look the same"
    reply = replies.pop()
    assert "error" in json.loads(reply)
    assert "secret_module" not in reply and str(tmp_path) not in reply


@pytest.mark.asyncio
async def test_detect_dead_code_fails_closed_without_a_validator(allowed):
    assert "error" in json.loads(await handle_detect_dead_code({}, {"directory": str(allowed)}))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "function"),
    [
        (handle_detect_dead_code, "src.dead_code_detector.detect_dead_files"),
        (handle_discover_savings, "src.savings_discover.ContextAnalyzer.scan_directory"),
    ],
)
async def test_directory_scans_do_not_block_other_calls(
    context, allowed, monkeypatch, handler, function
):
    threads = []

    def scan(*args, **kwargs):
        threads.append(threading.current_thread())
        raise InterruptedError

    monkeypatch.setattr(function, scan)
    with pytest.raises(InterruptedError):
        await handler(context, {"directory": str(allowed)})
    assert threads and threads[0] is not threading.main_thread()
