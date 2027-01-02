"""Contract checks and quality metrics of evidence bundles."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ContractStatus(Enum):
    """Outcome of a contract check. ERROR means that the check itself failed to run."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    ERROR = "error"


@dataclass
class ContractCheck:
    """Outcome of one contract check."""

    name: str
    status: ContractStatus
    message: Optional[str] = None
    details: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "message": self.message,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ContractCheck":
        return cls(
            name=data["name"],
            status=ContractStatus(data["status"]),
            message=data.get("message"),
            details=data.get("details"),
        )


@dataclass
class ContractResult:
    """Outcome of all preconditions or all postconditions of an operation.

    Attributes:
        checks: Outcome of each check
        overall_passed: False if a check failed or could not run
        timestamp: Time of the verification in seconds since the Unix epoch
    """

    checks: List[ContractCheck] = field(default_factory=list)
    overall_passed: bool = True
    timestamp: float = field(default_factory=time.time)

    def add_check(self, name: str, passed: bool, message: Optional[str] = None) -> None:
        """Add the outcome of a check that ran."""
        status = ContractStatus.PASSED if passed else ContractStatus.FAILED
        self.checks.append(ContractCheck(name=name, status=status, message=message))
        if not passed:
            self.overall_passed = False

    def add_error(self, name: str, error: str) -> None:
        """Add a check that could not run, with the error message."""
        self.checks.append(ContractCheck(name=name, status=ContractStatus.ERROR, message=error))
        self.overall_passed = False

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.checks if c.status == ContractStatus.PASSED)

    @property
    def failed_count(self) -> int:
        return sum(1 for c in self.checks if c.status == ContractStatus.FAILED)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checks": [c.to_dict() for c in self.checks],
            "overall_passed": self.overall_passed,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ContractResult":
        """Read a result. A missing ``overall_passed`` is derived from the checks."""
        checks = [ContractCheck.from_dict(c) for c in data.get("checks", [])]
        passed = all(c.status not in (ContractStatus.FAILED, ContractStatus.ERROR) for c in checks)
        return cls(
            checks=checks,
            overall_passed=data.get("overall_passed", passed),
            timestamp=data.get("timestamp", time.time()),
        )


@dataclass
class QualityMetrics:
    """Quality measurements of a compression. A value is None when it was not measured.

    Attributes:
        ssim_score: Structural similarity of the semantic graphs
        embedding_similarity: Cosine similarity of the embeddings
        compression_ratio: Input tokens divided by output tokens
        token_reduction: Saved tokens in percent, from 0 to 100
        structure_score: Share of the graph connections that were kept
        custom_metrics: Further values by name
    """

    ssim_score: Optional[float] = None
    embedding_similarity: Optional[float] = None
    compression_ratio: Optional[float] = None
    token_reduction: Optional[float] = None
    structure_score: Optional[float] = None
    custom_metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        result = {}
        if self.ssim_score is not None:
            result["ssim_score"] = self.ssim_score
        if self.embedding_similarity is not None:
            result["embedding_similarity"] = self.embedding_similarity
        if self.compression_ratio is not None:
            result["compression_ratio"] = self.compression_ratio
        if self.token_reduction is not None:
            result["token_reduction"] = self.token_reduction
        if self.structure_score is not None:
            result["structure_score"] = self.structure_score
        if self.custom_metrics:
            result["custom_metrics"] = self.custom_metrics
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QualityMetrics":
        return cls(
            ssim_score=data.get("ssim_score"),
            embedding_similarity=data.get("embedding_similarity"),
            compression_ratio=data.get("compression_ratio"),
            token_reduction=data.get("token_reduction"),
            structure_score=data.get("structure_score"),
            custom_metrics=data.get("custom_metrics", {}),
        )
