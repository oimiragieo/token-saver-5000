"""Shared contract checks and quality metrics for evidence bundles."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ContractStatus(Enum):
    """Status of a contract check"""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    ERROR = "error"


@dataclass
class ContractCheck:
    """Individual contract check result"""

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
    """
    Result of contract verification (preconditions or postconditions).

    Attributes:
        checks: List of individual check results
        overall_passed: Whether all required checks passed
        timestamp: When verification was performed
    """

    checks: List[ContractCheck] = field(default_factory=list)
    overall_passed: bool = True
    timestamp: float = field(default_factory=time.time)

    def add_check(self, name: str, passed: bool, message: Optional[str] = None) -> None:
        """Add a check result"""
        status = ContractStatus.PASSED if passed else ContractStatus.FAILED
        self.checks.append(ContractCheck(name=name, status=status, message=message))
        if not passed:
            self.overall_passed = False

    def add_error(self, name: str, error: str) -> None:
        """Add an error check"""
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
        result = cls(
            overall_passed=data["overall_passed"], timestamp=data.get("timestamp", time.time())
        )
        result.checks = [ContractCheck.from_dict(c) for c in data.get("checks", [])]
        return result


@dataclass
class QualityMetrics:
    """
    Quality metrics for compression operation.

    Tracks multiple dimensions of compression quality:
    - ssim_score: Semantic SSIM (structure preservation)
    - embedding_similarity: Cosine similarity of embeddings
    - compression_ratio: Achieved compression ratio
    - token_reduction: Percentage of tokens saved
    - structure_score: Graph connectivity preservation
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
