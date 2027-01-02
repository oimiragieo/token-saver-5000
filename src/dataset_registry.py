"""Registry of the named datasets for experiment runs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import sys
from datetime import datetime, timezone

if sys.version_info >= (3, 11):
    from datetime import UTC
else:
    UTC = timezone.utc
from pathlib import Path
from threading import RLock
from typing import Any
from collections.abc import Iterable

from .account_registry import AccountMapping, registry_account
from .benchmark_harness import BenchmarkCase, default_corpus_path, load_benchmark_cases
from .bounded_registry import BoundedDict
from .constants import MAX_DATASETS


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _case_from_mapping(raw: dict[str, Any]) -> BenchmarkCase:
    return BenchmarkCase(
        case_id=raw["case_id"],
        name=raw["name"],
        text=raw["text"],
        min_compression_ratio=float(raw["min_compression_ratio"]),
        min_token_savings_pct=float(raw["min_token_savings_pct"]),
        query=raw.get("query"),
    )


@dataclass
class DatasetRecord:
    """A dataset and its benchmark cases."""

    name: str
    description: str
    created_at: str
    source: str
    cases: list[BenchmarkCase]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_cases: bool = False) -> dict[str, Any]:
        payload = {
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at,
            "source": self.source,
            "case_count": len(self.cases),
            "metadata": deepcopy(self.metadata),
        }
        if include_cases:
            payload["cases"] = [case.__dict__.copy() for case in self.cases]
        return payload


class DatasetRegistry:
    """Stores named datasets in memory, separately for each account. The registry is thread-safe."""

    _instance: DatasetRegistry | None = None

    def __init__(self, seed_defaults: bool = True, max_datasets: int = MAX_DATASETS):
        if max_datasets < 1:
            raise ValueError("max_datasets must be at least 1")
        self._lock = RLock()
        self._datasets: AccountMapping = AccountMapping(lambda: BoundedDict(max_items=max_datasets))
        self._defaults: dict[str, DatasetRecord] = {}
        if seed_defaults:
            token = registry_account.set(None)
            try:
                self._seed_default_benchmark_dataset()
                self._defaults = deepcopy(dict(self._datasets))
            finally:
                registry_account.reset(token)

    @classmethod
    def get_registry(cls) -> DatasetRegistry:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_singleton(cls) -> None:
        cls._instance = None

    def _seed_default_benchmark_dataset(self) -> None:
        name = "benchmark-corpus"
        if name in self._datasets:
            return
        cases = load_benchmark_cases(default_corpus_path())
        self._datasets[name] = DatasetRecord(
            name=name,
            description="Benchmark corpus of the repository.",
            created_at=_utc_now(),
            source=str(default_corpus_path()),
            cases=cases,
            metadata={"seeded": True},
        )

    def create_dataset(
        self,
        *,
        name: str,
        description: str,
        cases: Iterable[dict[str, Any]] | None = None,
        source_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if name in self._datasets or (
                registry_account.get() is not None and name in self._defaults
            ):
                raise ValueError(f"Dataset '{name}' already exists")

            if source_path:
                normalized_cases = load_benchmark_cases(Path(source_path))
                source = source_path
            else:
                if not cases:
                    raise ValueError("create_dataset requires a non-empty 'cases' or 'source_path'")
                normalized_cases = [_case_from_mapping(case) for case in cases]
                source = "inline"

            record = DatasetRecord(
                name=name,
                description=description,
                created_at=_utc_now(),
                source=source,
                cases=normalized_cases,
                metadata=deepcopy(metadata or {}),
            )
            self._datasets[name] = record
            return record.to_dict(include_cases=True)

    def _require_dataset(self, name: str) -> DatasetRecord:
        if name in self._datasets:
            return self._datasets[name]
        if registry_account.get() is not None and name in self._defaults:
            return deepcopy(self._defaults[name])
        raise ValueError(f"Unknown dataset '{name}'")

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._lock:
            names = sorted(
                set(self._datasets)
                | (set(self._defaults) if registry_account.get() is not None else set())
            )
            return [self._require_dataset(name).to_dict() for name in names]

    def get_dataset(self, name: str) -> DatasetRecord:
        with self._lock:
            return self._require_dataset(name)
