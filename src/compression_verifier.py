"""Check the input and output of a compression against a contract.

A contract lists the conditions for the input (preconditions) and for the output (postconditions).
Recorded operations can be checked later from their evidence bundles.

Usage:
    verifier = CompressionVerifier()

    before = verifier.check_preconditions(document, fidelity_level)
    if not before.overall_passed:
        raise ValueError(f"Precondition failed: {before}")
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING


from .evidence_bundle import ContractResult, ContractStatus, EvidenceBundle

if TYPE_CHECKING:
    from .semantic_compressor import SemanticCompressor

logger = logging.getLogger(__name__)


MAX_DOCUMENT_TOKENS = 100_000
MAX_DOCUMENT_SIZE_MB = 100
MIN_COMPRESSION_RATIO = 0.5  # Share of the target ratio that a compression must reach
MAX_SKELETON_TOKENS = 50_000


class ContractType(Enum):
    """Point at which a condition must hold."""

    PRECONDITION = "precondition"
    POSTCONDITION = "postcondition"
    INVARIANT = "invariant"


@dataclass
class ContractViolation:
    """A condition that was not met."""

    contract_name: str
    contract_type: ContractType
    expected: str
    actual: str
    severity: str = "error"  # error, warning, info
    remediation: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_name": self.contract_name,
            "contract_type": self.contract_type.value,
            "expected": self.expected,
            "actual": self.actual,
            "severity": self.severity,
            "remediation": self.remediation,
        }


@dataclass
class VerificationResult:
    """Result of the verification of one compression."""

    verified: bool
    timestamp: float = field(default_factory=time.time)
    preconditions: Optional[ContractResult] = None
    postconditions: Optional[ContractResult] = None
    violations: List[ContractViolation] = field(default_factory=list)
    replay_hash: Optional[str] = None
    original_hash: Optional[str] = None
    hashes_match: bool = True
    verification_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def all_contracts_passed(self) -> bool:
        pre_passed = self.preconditions.overall_passed if self.preconditions else True
        post_passed = self.postconditions.overall_passed if self.postconditions else True
        return pre_passed and post_passed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verified": self.verified,
            "timestamp": self.timestamp,
            "all_contracts_passed": self.all_contracts_passed,
            "preconditions": self.preconditions.to_dict() if self.preconditions else None,
            "postconditions": self.postconditions.to_dict() if self.postconditions else None,
            "violations": [v.to_dict() for v in self.violations],
            "hashes_match": self.hashes_match,
            "verification_time_ms": self.verification_time_ms,
            "metadata": self.metadata,
        }


class CompressionContract:
    """Conditions for the input, the output and the graph of a compression."""

    @staticmethod
    def check_preconditions(
        document: str,
        fidelity_level: str,
        file_path: Optional[str] = None,
    ) -> ContractResult:
        """Check the input of a compression.

        - The document is a string that is not empty.
        - The document can be encoded as UTF-8 and contains no null bytes.
        - The document has at most ``MAX_DOCUMENT_SIZE_MB`` megabytes.
        - The fidelity level is known.
        - The file path, if there is one, contains no ``..`` or system directory.
        """
        result = ContractResult()

        is_string = isinstance(document, str)
        result.add_check("document_is_string", is_string, "The document must be a string")
        if not is_string:
            return result

        result.add_check("non_empty_document", len(document) > 0, "The document must not be empty")

        try:
            document.encode("utf-8")
            result.add_check("valid_utf8", True)
        except UnicodeEncodeError as e:
            result.add_check("valid_utf8", False, f"The document cannot be encoded as UTF-8: {e}")

        doc_size_mb = len(document.encode("utf-8", errors="surrogatepass")) / (1024 * 1024)
        result.add_check(
            "document_size_limit",
            doc_size_mb <= MAX_DOCUMENT_SIZE_MB,
            f"The document has {doc_size_mb:.2f} MB. The limit is {MAX_DOCUMENT_SIZE_MB} MB.",
        )

        valid_levels = {"ABSTRACT", "OUTLINE", "STRUCTURE", "DETAILED", "RAW", "BALANCED"}
        result.add_check(
            "valid_fidelity_level",
            fidelity_level.upper() in valid_levels,
            f"The fidelity level must be one of {valid_levels}",
        )

        result.add_check(
            "no_null_bytes",
            "\x00" not in document,
            "The document must not contain null bytes, which indicate binary data",
        )

        if file_path:
            path_safe = not any(seq in file_path for seq in ["../", "..\\", "/etc/", "C:\\Windows"])
            result.add_check(
                "safe_file_path",
                path_safe,
                "The file path must not contain a parent directory or a system directory",
            )

        return result

    @staticmethod
    def check_postconditions(
        skeleton_text: str,
        node_map: Dict[str, str],
        original_tokens: int,
        skeleton_tokens: int,
        fidelity_level: str,
        compression_ratio: float,
    ) -> ContractResult:
        """Check the output of a compression.

        - The skeleton is not empty and has at most ``MAX_SKELETON_TOKENS`` tokens.
        - The node map is a dictionary of strings. Except for RAW, it is not empty if the document
          has more than 50 tokens.
        - Except for RAW, the compression ratio reaches at least half of the target for the fidelity
          level, and the skeleton has fewer tokens than the document.
        """
        result = ContractResult()

        result.add_check(
            "skeleton_non_empty", len(skeleton_text) > 0, "The skeleton must not be empty"
        )

        result.add_check(
            "skeleton_token_limit",
            skeleton_tokens <= MAX_SKELETON_TOKENS,
            f"The skeleton has {skeleton_tokens} tokens. The limit is {MAX_SKELETON_TOKENS}.",
        )

        result.add_check(
            "valid_node_map", isinstance(node_map, dict), "The node map must be a dictionary"
        )

        if fidelity_level.upper() == "RAW":
            result.add_check("node_map_populated", True, "Not required for the fidelity level RAW")
        elif original_tokens > 50:
            result.add_check(
                "node_map_populated",
                len(node_map) > 0,
                "The node map must not be empty for a document of more than 50 tokens",
            )
        else:
            result.add_check(
                "node_map_populated", True, "Not required for a document of at most 50 tokens"
            )

        target_ratios = {
            "ABSTRACT": 10.0,
            "OUTLINE": 5.0,
            "STRUCTURE": 3.0,
            "DETAILED": 2.0,
            "BALANCED": 3.0,
            "RAW": 1.0,
        }
        target = target_ratios.get(fidelity_level.upper(), 3.0)

        if fidelity_level.upper() != "RAW":
            result.add_check(
                "compression_achieved",
                compression_ratio >= target * MIN_COMPRESSION_RATIO,
                f"The compression ratio is {compression_ratio:.2f}x. The target is {target}x and "
                f"the minimum {target * MIN_COMPRESSION_RATIO:.2f}x.",
            )
        else:
            result.add_check(
                "compression_achieved", True, "Not required for the fidelity level RAW"
            )

        if fidelity_level.upper() != "RAW":
            result.add_check(
                "tokens_reduced",
                skeleton_tokens < original_tokens,
                f"The skeleton ({skeleton_tokens} tokens) must be smaller than the document "
                f"({original_tokens} tokens)",
            )
        else:
            result.add_check("tokens_reduced", True, "Not required for the fidelity level RAW")

        if node_map:
            valid_ids = all(
                isinstance(k, str) and len(k) > 0 and isinstance(v, str)
                for k, v in node_map.items()
            )
            result.add_check(
                "valid_node_ids",
                valid_ids,
                "The node map must contain only strings, and no node ID may be empty",
            )

        return result

    @staticmethod
    def check_composition_invariants(
        node_ids: List[str],
        edges: List[Tuple[str, str]],
        skeleton_text: str,
    ) -> ContractResult:
        """Check that the graph and the skeleton are consistent.

        - Every edge connects nodes of ``node_ids``.
        - No edge occurs more than once.
        - Every node that the skeleton refers to is in ``node_ids``.
        """
        result = ContractResult()
        node_set = set(node_ids)

        missing_nodes = set()
        for src, tgt in edges:
            if src not in node_set:
                missing_nodes.add(src)
            if tgt not in node_set:
                missing_nodes.add(tgt)

        result.add_check(
            "edge_endpoints_valid",
            len(missing_nodes) == 0,
            f"The edges refer to {len(missing_nodes)} unknown nodes: {list(missing_nodes)[:5]}",
        )

        edge_set = set(edges)
        result.add_check(
            "no_duplicate_edges",
            len(edge_set) == len(edges),
            f"The graph contains {len(edges) - len(edge_set)} duplicate edges",
        )

        # A reference has the form [node ID] or (node_...).
        node_refs = re.findall(r"\[([^\[\]]+)\]|\((node_[^()]+)\)", skeleton_text)
        if node_refs:
            flat_refs = [r[0] or r[1] for r in node_refs if r[0] or r[1]]
            invalid_refs = [r for r in flat_refs if r not in node_set]
            result.add_check(
                "skeleton_refs_valid",
                len(invalid_refs) == 0,
                f"The skeleton refers to {len(invalid_refs)} unknown nodes",
            )
        else:
            result.add_check("skeleton_refs_valid", True, "The skeleton does not refer to nodes")

        return result


class CompressionVerifier:
    """Verifies compressions from their data or from evidence bundles, and counts the results."""

    def __init__(self, compressor: Optional["SemanticCompressor"] = None):
        """Create a verifier. ``compressor`` is stored, but no check uses it."""
        self.compressor = compressor
        self._verification_count = 0
        self._passed_count = 0

    def check_preconditions(
        self,
        document: str,
        fidelity_level: str,
        file_path: Optional[str] = None,
    ) -> ContractResult:
        """Check the input with :meth:`CompressionContract.check_preconditions`."""
        return CompressionContract.check_preconditions(document, fidelity_level, file_path)

    def check_postconditions(
        self,
        skeleton_text: str,
        node_map: Dict[str, str],
        original_tokens: int,
        skeleton_tokens: int,
        fidelity_level: str,
        compression_ratio: float,
    ) -> ContractResult:
        """Check the output with :meth:`CompressionContract.check_postconditions`."""
        return CompressionContract.check_postconditions(
            skeleton_text,
            node_map,
            original_tokens,
            skeleton_tokens,
            fidelity_level,
            compression_ratio,
        )

    def verify_bundle(self, bundle: EvidenceBundle) -> VerificationResult:
        """Verify a compression from its evidence bundle.

        The hash of the bundle must match its content, and all recorded checks must have passed. The
        checks themselves are not repeated. Bundles with a wrong hash are not counted in the
        statistics.
        """
        start_time = time.time()
        result = VerificationResult(verified=False)

        if not bundle.verify_integrity():
            result.violations.append(
                ContractViolation(
                    contract_name="bundle_integrity",
                    contract_type=ContractType.INVARIANT,
                    expected="The hash matches the content",
                    actual="The hash does not match the content",
                    severity="error",
                    remediation="Use the original bundle, because this one was changed",
                )
            )
            result.verification_time_ms = (time.time() - start_time) * 1000
            return result

        result.preconditions = bundle.preconditions
        result.postconditions = bundle.postconditions

        for check in bundle.preconditions.checks:
            if check.status != ContractStatus.PASSED:
                result.violations.append(
                    ContractViolation(
                        contract_name=check.name,
                        contract_type=ContractType.PRECONDITION,
                        expected="The check passes",
                        actual=check.message or "Check failed",
                        severity="error" if check.status == ContractStatus.FAILED else "warning",
                    )
                )

        for check in bundle.postconditions.checks:
            if check.status != ContractStatus.PASSED:
                result.violations.append(
                    ContractViolation(
                        contract_name=check.name,
                        contract_type=ContractType.POSTCONDITION,
                        expected="The check passes",
                        actual=check.message or "Check failed",
                        severity="error" if check.status == ContractStatus.FAILED else "warning",
                    )
                )

        result.verified = bundle.contracts_satisfied and len(result.violations) == 0
        result.original_hash = bundle.bundle_hash

        self._verification_count += 1
        if result.verified:
            self._passed_count += 1

        result.verification_time_ms = (time.time() - start_time) * 1000
        return result

    def verify_compression_operation(
        self,
        document: str,
        skeleton_text: str,
        node_map: Dict[str, str],
        original_tokens: int,
        skeleton_tokens: int,
        fidelity_level: str,
        compression_ratio: float,
        edges: Optional[List[Tuple[str, str]]] = None,
    ) -> VerificationResult:
        """Verify a compression from its input and output.

        With ``edges``, the graph is checked as well. Errors in the graph are listed as warnings and
        do not change ``verified``.
        """
        start_time = time.time()
        result = VerificationResult(verified=False)

        result.preconditions = self.check_preconditions(document, fidelity_level)

        result.postconditions = self.check_postconditions(
            skeleton_text,
            node_map,
            original_tokens,
            skeleton_tokens,
            fidelity_level,
            compression_ratio,
        )

        if edges is not None:
            invariants = CompressionContract.check_composition_invariants(
                list(node_map.keys()), edges, skeleton_text
            )
            for check in invariants.checks:
                if check.status != ContractStatus.PASSED:
                    result.violations.append(
                        ContractViolation(
                            contract_name=check.name,
                            contract_type=ContractType.INVARIANT,
                            expected="The invariant holds",
                            actual=check.message or "Invariant violated",
                            severity="warning",
                        )
                    )

        for check in result.preconditions.checks:
            if check.status != ContractStatus.PASSED:
                result.violations.append(
                    ContractViolation(
                        contract_name=check.name,
                        contract_type=ContractType.PRECONDITION,
                        expected="The check passes",
                        actual=check.message or "Check failed",
                        severity="error",
                    )
                )

        for check in result.postconditions.checks:
            if check.status != ContractStatus.PASSED:
                result.violations.append(
                    ContractViolation(
                        contract_name=check.name,
                        contract_type=ContractType.POSTCONDITION,
                        expected="The check passes",
                        actual=check.message or "Check failed",
                        severity="error",
                    )
                )

        result.verified = result.all_contracts_passed
        self._verification_count += 1
        if result.verified:
            self._passed_count += 1

        result.verification_time_ms = (time.time() - start_time) * 1000
        return result

    def get_statistics(self) -> Dict[str, Any]:
        """Return the number of verifications and the share that passed."""
        return {
            "total_verifications": self._verification_count,
            "passed_verifications": self._passed_count,
            "pass_rate": self._passed_count / max(self._verification_count, 1),
        }

    def reset_statistics(self) -> None:
        """Set the counters to zero."""
        self._verification_count = 0
        self._passed_count = 0


class BatchVerifier:
    """Verifies several evidence bundles one after the other and summarizes the results."""

    def __init__(self, verifier: Optional[CompressionVerifier] = None):
        self.verifier = verifier or CompressionVerifier()

    def verify_bundles(
        self, bundles: List[EvidenceBundle]
    ) -> Tuple[List[VerificationResult], Dict[str, Any]]:
        """Verify the bundles and return the results and their statistics."""
        results = []
        for bundle in bundles:
            result = self.verifier.verify_bundle(bundle)
            results.append(result)

        stats = self._aggregate_statistics(results)
        return results, stats

    def _aggregate_statistics(self, results: List[VerificationResult]) -> Dict[str, Any]:
        """Return the pass rate, the mean time and the number of violations by check."""
        if not results:
            return {"count": 0}

        passed = sum(1 for r in results if r.verified)
        total_violations = sum(len(r.violations) for r in results)

        violation_types: Dict[str, int] = {}
        for result in results:
            for violation in result.violations:
                key = violation.contract_name
                violation_types[key] = violation_types.get(key, 0) + 1

        avg_time = sum(r.verification_time_ms for r in results) / len(results)

        return {
            "count": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "pass_rate": passed / len(results),
            "total_violations": total_violations,
            "violation_types": violation_types,
            "avg_verification_time_ms": avg_time,
        }
