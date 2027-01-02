"""Records of compression operations.

An evidence bundle holds the hashes, token counts, parameters and check results of one operation.
Each bundle contains the hash of the previous one, so ``EvidenceStore.verify_chain`` finds records
that were changed or removed from the middle. The hashes are not signed: somebody who can write
the store can also calculate a new chain.

Usage:
    store = EvidenceStore()
    bundle = EvidenceBundle.create(
        operation="ingest",
        input_data=document,
        output_data=skeleton,
        parameters={"fidelity": "STRUCTURE"},
        quality_metrics={"ssim": 0.92},
    )
    store.append(bundle)
    is_valid = store.verify_chain()
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.atomic_io import write_json
from src.constants import MAX_EVIDENCE_BUNDLES
from src.evidence_types import (
    ContractCheck as ContractCheck,
    ContractResult as ContractResult,
    ContractStatus as ContractStatus,
    QualityMetrics as QualityMetrics,
)

logger = logging.getLogger(__name__)


@dataclass
class EvidenceBundle:
    """Record of one compression operation.

    Attributes:
        bundle_id: Random UUID of the record
        operation: Name of the operation, for example "ingest"
        timestamp: Creation time in seconds since the Unix epoch
        input_hash: SHA-256 hash of the input. The input itself is not stored
        input_token_count: Number of tokens before compression
        output_hash: SHA-256 hash of the output. The output itself is not stored
        output_token_count: Number of tokens after compression
        parameters: Arguments of the operation, for example the fidelity level
        quality_metrics: Measured quality of the output
        preconditions: Results of the checks before the operation
        postconditions: Results of the checks after the operation
        verifier_version: Version of the checks
        previous_bundle_hash: Hash of the previous bundle in the store, or None for the first one
        bundle_hash: SHA-256 hash of all other fields except ``metadata``
        metadata: Additional values. A change of them is not detected
    """

    bundle_id: str
    operation: str
    timestamp: float
    input_hash: str
    input_token_count: int
    output_hash: str
    output_token_count: int
    parameters: Dict[str, Any]
    quality_metrics: QualityMetrics
    preconditions: ContractResult
    postconditions: ContractResult
    verifier_version: str = "1.0.0"
    previous_bundle_hash: Optional[str] = None
    bundle_hash: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Calculate the hash unless the caller provided one."""
        if self.bundle_hash is None:
            self.bundle_hash = self._compute_hash()

    def _compute_hash(self) -> str:
        """Return the SHA-256 hash of the fields, serialized as JSON with sorted keys."""
        data = {
            "bundle_id": self.bundle_id,
            "operation": self.operation,
            "timestamp": self.timestamp,
            "input_hash": self.input_hash,
            "input_token_count": self.input_token_count,
            "output_hash": self.output_hash,
            "output_token_count": self.output_token_count,
            "parameters": self.parameters,
            "quality_metrics": self.quality_metrics.to_dict(),
            "preconditions": self.preconditions.to_dict(),
            "postconditions": self.postconditions.to_dict(),
            "verifier_version": self.verifier_version,
            "previous_bundle_hash": self.previous_bundle_hash,
        }
        serialized = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode()).hexdigest()

    def verify_integrity(self) -> bool:
        """Tell whether the stored hash matches the contents."""
        expected = self._compute_hash()
        return self.bundle_hash == expected

    def audit_summary(self) -> Dict[str, Any]:
        """Return the identifiers, hash and results that a client needs to refer to the bundle."""
        return {
            "bundle_id": self.bundle_id,
            "operation": self.operation,
            "timestamp": self.timestamp,
            "bundle_hash": self.bundle_hash,
            "contracts_satisfied": self.contracts_satisfied,
            "compression_achieved": round(self.compression_achieved, 3),
        }

    @property
    def compression_achieved(self) -> float:
        """Return input tokens divided by output tokens, or 0.0 for an empty input."""
        if self.input_token_count == 0:
            return 0.0
        return self.input_token_count / max(self.output_token_count, 1)

    @property
    def contracts_satisfied(self) -> bool:
        """Tell whether all preconditions and postconditions passed."""
        return self.preconditions.overall_passed and self.postconditions.overall_passed

    @classmethod
    def create(
        cls,
        operation: str,
        input_data: Union[str, bytes],
        output_data: Union[str, bytes],
        input_token_count: int,
        output_token_count: int,
        parameters: Dict[str, Any],
        quality_metrics: Optional[QualityMetrics] = None,
        preconditions: Optional[ContractResult] = None,
        postconditions: Optional[ContractResult] = None,
        previous_bundle_hash: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "EvidenceBundle":
        """Create a bundle for an operation that finished.

        The bundle stores the hashes of ``input_data`` and ``output_data``, not the data. Leave
        ``previous_bundle_hash`` empty to let ``EvidenceStore.append`` set it.
        """
        if isinstance(input_data, str):
            input_data = input_data.encode()
        if isinstance(output_data, str):
            output_data = output_data.encode()

        input_hash = hashlib.sha256(input_data).hexdigest()
        output_hash = hashlib.sha256(output_data).hexdigest()

        return cls(
            bundle_id=str(uuid.uuid4()),
            operation=operation,
            timestamp=time.time(),
            input_hash=input_hash,
            input_token_count=input_token_count,
            output_hash=output_hash,
            output_token_count=output_token_count,
            parameters=parameters,
            quality_metrics=quality_metrics or QualityMetrics(),
            preconditions=preconditions or ContractResult(),
            postconditions=postconditions or ContractResult(),
            previous_bundle_hash=previous_bundle_hash,
            metadata=metadata or {},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return the bundle as a dictionary that can be written as JSON."""
        return {
            "bundle_id": self.bundle_id,
            "operation": self.operation,
            "timestamp": self.timestamp,
            "input_hash": self.input_hash,
            "input_token_count": self.input_token_count,
            "output_hash": self.output_hash,
            "output_token_count": self.output_token_count,
            "parameters": self.parameters,
            "quality_metrics": self.quality_metrics.to_dict(),
            "preconditions": self.preconditions.to_dict(),
            "postconditions": self.postconditions.to_dict(),
            "verifier_version": self.verifier_version,
            "previous_bundle_hash": self.previous_bundle_hash,
            "bundle_hash": self.bundle_hash,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceBundle":
        """Create a bundle from the result of ``to_dict``. The stored hash is not checked."""
        return cls(
            bundle_id=data["bundle_id"],
            operation=data["operation"],
            timestamp=data["timestamp"],
            input_hash=data["input_hash"],
            input_token_count=data["input_token_count"],
            output_hash=data["output_hash"],
            output_token_count=data["output_token_count"],
            parameters=data["parameters"],
            quality_metrics=QualityMetrics.from_dict(data.get("quality_metrics", {})),
            preconditions=ContractResult.from_dict(data.get("preconditions", {})),
            postconditions=ContractResult.from_dict(data.get("postconditions", {})),
            verifier_version=data.get("verifier_version", "1.0.0"),
            previous_bundle_hash=data.get("previous_bundle_hash"),
            bundle_hash=data.get("bundle_hash"),
            metadata=data.get("metadata", {}),
        )


class EvidenceStore:
    """Stores evidence bundles in a hash chain and optionally in a JSON file.

    The store keeps the latest ``MAX_EVIDENCE_BUNDLES`` bundles.
    """

    def __init__(self, storage_path: Optional[Path] = None):
        """Create a store and load the bundles of an earlier session.

        Args:
            storage_path: JSON file for the bundles. Without it they are kept in memory only
        """
        # The oldest bundles are removed when the limit is reached. The chain stays valid,
        # because each bundle refers only to its predecessor.
        self._bundles: "deque[EvidenceBundle]" = deque(maxlen=MAX_EVIDENCE_BUNDLES)
        self._storage_path = storage_path
        self._chain_valid = True

        if storage_path and storage_path.exists():
            self._load()

    @property
    def chain_valid(self) -> bool:
        """Tell whether the last verification or load succeeded. No bundle is checked again."""
        return self._chain_valid

    def __len__(self) -> int:
        return len(self._bundles)

    def __iter__(self):
        return iter(self._bundles)

    def __getitem__(self, index: int) -> EvidenceBundle:
        return self._bundles[index]

    def append(self, bundle: EvidenceBundle) -> None:
        """Add a bundle, link it to the last one and write the file.

        Raises:
            ValueError: If the bundle already refers to a different previous bundle
        """
        if self._bundles:
            expected_prev = self._bundles[-1].bundle_hash
            if bundle.previous_bundle_hash is None:
                bundle.previous_bundle_hash = expected_prev
                bundle.bundle_hash = bundle._compute_hash()
            elif bundle.previous_bundle_hash != expected_prev:
                raise ValueError(
                    f"Chain integrity violation: expected previous_hash={expected_prev}, "
                    f"got {bundle.previous_bundle_hash}"
                )

        self._bundles.append(bundle)

        if self._storage_path:
            self._save()

    def verify_chain(self) -> Tuple[bool, List[str]]:
        """Check the hash of every bundle and its link to the previous one.

        Returns:
            Whether the chain is valid, and a description of each error
        """
        errors = []

        for i, bundle in enumerate(self._bundles):
            if not bundle.verify_integrity():
                errors.append(f"Bundle {i} ({bundle.bundle_id}): hash mismatch")

            if i > 0:
                expected_prev = self._bundles[i - 1].bundle_hash
                if bundle.previous_bundle_hash != expected_prev:
                    errors.append(
                        f"Bundle {i} ({bundle.bundle_id}): chain link broken "
                        f"(expected {expected_prev[:16]}..., got {bundle.previous_bundle_hash[:16] if bundle.previous_bundle_hash else 'None'}...)"
                    )

        self._chain_valid = len(errors) == 0
        return self._chain_valid, errors

    def get_by_operation(self, operation: str) -> List[EvidenceBundle]:
        """Return the bundles of an operation."""
        return [b for b in self._bundles if b.operation == operation]

    def get_by_time_range(
        self, start_time: Optional[float] = None, end_time: Optional[float] = None
    ) -> List[EvidenceBundle]:
        """Return the bundles between two Unix timestamps. Both limits are inclusive."""
        result = self._bundles
        if start_time is not None:
            result = [b for b in result if b.timestamp >= start_time]
        if end_time is not None:
            result = [b for b in result if b.timestamp <= end_time]
        return result

    def get_failed_contracts(self) -> List[EvidenceBundle]:
        """Return the bundles with a failed precondition or postcondition."""
        return [b for b in self._bundles if not b.contracts_satisfied]

    def get_bundle(self, bundle_id: str) -> EvidenceBundle:
        """Return a bundle by its identifier.

        Raises:
            ValueError: If the store does not contain the bundle
        """
        for bundle in self._bundles:
            if bundle.bundle_id == bundle_id:
                return bundle
        raise ValueError(f"Evidence bundle '{bundle_id}' not found")

    def get_statistics(self) -> Dict[str, Any]:
        """Return bundle counts, average compression ratios and the share of passed contracts."""
        if not self._bundles:
            return {
                "total_bundles": 0,
                "chain_valid": True,
                "operations": {},
            }

        operations = {}
        total_compression = 0.0
        contracts_passed = 0

        for bundle in self._bundles:
            op = bundle.operation
            if op not in operations:
                operations[op] = {"count": 0, "avg_compression": 0.0}
            operations[op]["count"] += 1
            total_compression += bundle.compression_achieved
            if bundle.contracts_satisfied:
                contracts_passed += 1

        for op in operations:
            count = operations[op]["count"]
            op_bundles = [b for b in self._bundles if b.operation == op]
            operations[op]["avg_compression"] = (
                sum(b.compression_achieved for b in op_bundles) / count
            )

        return {
            "total_bundles": len(self._bundles),
            "chain_valid": self._chain_valid,
            "operations": operations,
            "avg_compression": total_compression / len(self._bundles),
            "contracts_pass_rate": contracts_passed / len(self._bundles),
            "first_bundle_time": self._bundles[0].timestamp,
            "last_bundle_time": self._bundles[-1].timestamp,
        }

    def _save(self) -> None:
        """Write all bundles to the file."""
        if not self._storage_path:
            return

        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": "1.0.0", "bundles": [b.to_dict() for b in self._bundles]}
        # Values without a JSON form are stored as text, as in the calculation of the hash.
        write_json(self._storage_path, data, indent=2, default=str)

    def _load(self) -> None:
        """Read the file and verify the chain.

        If the file cannot be read, the store is empty and ``chain_valid`` is False.
        """
        if not self._storage_path or not self._storage_path.exists():
            return

        try:
            with open(self._storage_path, "r") as f:
                data = json.load(f)

            self._bundles = deque(
                (EvidenceBundle.from_dict(b) for b in data.get("bundles", [])),
                maxlen=MAX_EVIDENCE_BUNDLES,
            )

            self.verify_chain()

        except Exception as e:
            logger.error(f"Could not load the evidence store: {e}")
            self._bundles = deque(maxlen=MAX_EVIDENCE_BUNDLES)
            self._chain_valid = False

    def clear(self) -> None:
        """Remove all bundles and delete the file. Used by tests."""
        self._bundles = deque(maxlen=MAX_EVIDENCE_BUNDLES)
        self._chain_valid = True
        if self._storage_path and self._storage_path.exists():
            self._storage_path.unlink()


_global_store: Optional[EvidenceStore] = None


def get_evidence_store(storage_path: Optional[Path] = None) -> EvidenceStore:
    """Return the shared store. ``storage_path`` is used only by the first call."""
    global _global_store
    if _global_store is None:
        _global_store = EvidenceStore(storage_path)
    return _global_store


def reset_evidence_store() -> None:
    """Discard the shared store, so that the next call creates a new one. Used by tests."""
    global _global_store
    _global_store = None
