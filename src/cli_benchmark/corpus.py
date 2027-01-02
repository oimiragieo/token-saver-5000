"""Load the documents and the prompt of the CLI benchmark."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "corpus"


@dataclass
class CorpusEntry:
    name: str
    file_path: Path
    description: str
    content: str
    line_count: int


def load_manifest(corpus_dir: Path = CORPUS_DIR) -> dict:
    """Return the content of manifest.json."""
    manifest_path = corpus_dir / "manifest.json"
    with open(manifest_path) as f:
        return json.load(f)


def load_corpus(name: str, corpus_dir: Path = CORPUS_DIR) -> CorpusEntry:
    """Return the document with the given name (small, medium or large)."""
    manifest = load_manifest(corpus_dir)
    entry = next((f for f in manifest["files"] if f["name"] == name), None)
    if entry is None:
        valid = [f["name"] for f in manifest["files"]]
        raise ValueError(f"Unknown corpus {name!r}. Available: {valid}")
    file_path = corpus_dir / entry["file"]
    content = file_path.read_text(encoding="utf-8")
    return CorpusEntry(
        name=entry["name"],
        file_path=file_path,
        description=entry["description"],
        content=content,
        line_count=len(content.splitlines()),
    )


def load_all_corpus(corpus_dir: Path = CORPUS_DIR) -> list[CorpusEntry]:
    """Return all documents."""
    manifest = load_manifest(corpus_dir)
    return [load_corpus(f["name"], corpus_dir) for f in manifest["files"]]


def build_prompt(context: str, corpus_dir: Path = CORPUS_DIR) -> str:
    """Return the benchmark prompt with the given context."""
    manifest = load_manifest(corpus_dir)
    template = manifest["prompt_template"]
    return template.replace("{context}", context)
