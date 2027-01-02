"""Tests for the contracts of a compression and the verification of evidence bundles."""

from src.compression_verifier import (
    CompressionContract,
    CompressionVerifier,
    BatchVerifier,
    VerificationResult,
    ContractViolation,
    ContractType,
)
from src.evidence_bundle import (
    EvidenceBundle,
    ContractResult,
)


class TestCompressionContractPreconditions:
    def test_valid_input(self):
        result = CompressionContract.check_preconditions(
            document="This is a valid document with multiple words.", fidelity_level="BALANCED"
        )

        assert result.overall_passed
        assert result.passed_count >= 5

    def test_empty_document(self):
        result = CompressionContract.check_preconditions(document="", fidelity_level="BALANCED")

        assert not result.overall_passed
        failed_checks = [c for c in result.checks if c.status.value == "failed"]
        assert any("empty" in c.name.lower() for c in failed_checks)

    def test_invalid_fidelity(self):
        result = CompressionContract.check_preconditions(
            document="Valid document", fidelity_level="INVALID_LEVEL"
        )

        assert not result.overall_passed
        (failed,) = [c for c in result.checks if c.status.value == "failed"]
        assert failed.name == "valid_fidelity_level"
        levels = "ABSTRACT, BALANCED, DETAILED, OUTLINE, RAW, STRUCTURE"
        assert failed.message == f"The fidelity level must be one of {levels}"

    def test_null_bytes(self):
        result = CompressionContract.check_preconditions(
            document="Document with\x00null byte", fidelity_level="BALANCED"
        )

        assert not result.overall_passed

    def test_unsafe_file_path(self):
        result = CompressionContract.check_preconditions(
            document="Valid document", fidelity_level="BALANCED", file_path="../../../etc/passwd"
        )

        assert not result.overall_passed

    def test_valid_fidelity_levels(self):
        for level in ["ABSTRACT", "OUTLINE", "STRUCTURE", "DETAILED", "RAW", "BALANCED"]:
            result = CompressionContract.check_preconditions(
                document="Test document", fidelity_level=level
            )
            assert result.overall_passed, f"Failed for fidelity level: {level}"


class TestCompressionContractPostconditions:
    def test_valid_output(self):
        result = CompressionContract.check_postconditions(
            skeleton_text="Compressed skeleton output",
            node_map={"node1": "description"},
            original_tokens=100,
            skeleton_tokens=20,
            fidelity_level="BALANCED",
            compression_ratio=5.0,
        )

        assert result.overall_passed

    def test_empty_skeleton(self):
        result = CompressionContract.check_postconditions(
            skeleton_text="",
            node_map={"node1": "desc"},
            original_tokens=100,
            skeleton_tokens=0,
            fidelity_level="BALANCED",
            compression_ratio=0.0,
        )

        assert not result.overall_passed

    def test_skeleton_token_limit(self):
        result = CompressionContract.check_postconditions(
            skeleton_text="x" * 1000,
            node_map={"node1": "desc"},
            original_tokens=100,
            skeleton_tokens=60000,  # Above the limit of 50,000 tokens
            fidelity_level="BALANCED",
            compression_ratio=0.5,
        )

        assert not result.overall_passed

    def test_low_compression_ratio(self):
        result = CompressionContract.check_postconditions(
            skeleton_text="Almost same as original",
            node_map={"node1": "desc"},
            original_tokens=100,
            skeleton_tokens=90,
            fidelity_level="ABSTRACT",  # Expects a high compression ratio
            compression_ratio=1.1,
        )

        # The ratio of 1.1 is too low for ABSTRACT.
        assert not result.overall_passed

    def test_raw_fidelity_no_compression(self):
        """The RAW level does not require compression."""
        result = CompressionContract.check_postconditions(
            skeleton_text="Full original text here",
            node_map={},
            original_tokens=100,
            skeleton_tokens=100,
            fidelity_level="RAW",
            compression_ratio=1.0,
        )

        assert result.overall_passed


class TestCompressionContractInvariants:
    def test_valid_composition(self):
        result = CompressionContract.check_composition_invariants(
            node_ids=["n1", "n2", "n3"],
            edges=[("n1", "n2"), ("n2", "n3")],
            skeleton_text="[n1] connects to [n2]",
        )

        assert result.overall_passed

    def test_edge_to_missing_node(self):
        result = CompressionContract.check_composition_invariants(
            node_ids=["n1", "n2"],
            edges=[("n1", "n3")],
            skeleton_text="",  # The node n3 does not exist.
        )

        assert not result.overall_passed

    def test_duplicate_edges(self):
        result = CompressionContract.check_composition_invariants(
            node_ids=["n1", "n2"],
            edges=[("n1", "n2"), ("n1", "n2")],
            skeleton_text="",  # The same edge twice
        )

        assert not result.overall_passed


class TestCompressionVerifier:
    def test_verify_valid_operation(self):
        verifier = CompressionVerifier()

        result = verifier.verify_compression_operation(
            document="This is a test document with multiple sentences. "
            "It contains enough content to compress meaningfully.",
            skeleton_text="Test document with sentences.",
            node_map={"node1": "test content"},
            original_tokens=20,
            skeleton_tokens=5,
            fidelity_level="BALANCED",
            compression_ratio=4.0,
        )

        assert result.verified
        assert result.all_contracts_passed

    def test_verify_invalid_operation(self):
        verifier = CompressionVerifier()

        result = verifier.verify_compression_operation(
            document="",  # An empty document fails a precondition.
            skeleton_text="output",
            node_map={},
            original_tokens=0,
            skeleton_tokens=1,
            fidelity_level="BALANCED",
            compression_ratio=0.0,
        )

        assert not result.verified
        assert len(result.violations) > 0

    def test_verify_bundle(self):
        verifier = CompressionVerifier()

        pre = ContractResult()
        pre.add_check("check1", True)

        post = ContractResult()
        post.add_check("check2", True)

        bundle = EvidenceBundle.create(
            operation="ingest",
            input_data="test document",
            output_data="skeleton",
            input_token_count=10,
            output_token_count=5,
            parameters={"fidelity": "BALANCED"},
            preconditions=pre,
            postconditions=post,
        )

        result = verifier.verify_bundle(bundle)

        assert result.verified

    def test_verify_tampered_bundle(self):
        verifier = CompressionVerifier()

        bundle = EvidenceBundle.create(
            operation="ingest",
            input_data="test",
            output_data="out",
            input_token_count=5,
            output_token_count=2,
            parameters={},
        )

        # The hash of the bundle does not match the changed value.
        bundle.input_token_count = 999

        result = verifier.verify_bundle(bundle)

        assert not result.verified
        assert any(v.contract_name == "bundle_integrity" for v in result.violations)

    def test_statistics(self):
        verifier = CompressionVerifier()

        for i in range(5):
            verifier.verify_compression_operation(
                document=f"Document {i}",
                skeleton_text=f"Doc {i}",
                node_map={},
                original_tokens=10,
                skeleton_tokens=5,
                fidelity_level="BALANCED",
                compression_ratio=2.0,
            )

        stats = verifier.get_statistics()
        assert stats["total_verifications"] == 5

    def test_reset_statistics(self):
        verifier = CompressionVerifier()

        verifier.verify_compression_operation(
            document="Test",
            skeleton_text="T",
            node_map={},
            original_tokens=5,
            skeleton_tokens=1,
            fidelity_level="BALANCED",
            compression_ratio=5.0,
        )

        verifier.reset_statistics()
        stats = verifier.get_statistics()

        assert stats["total_verifications"] == 0


class TestBatchVerifier:
    def test_verify_multiple_bundles(self):
        batch_verifier = BatchVerifier()

        bundles = []
        for i in range(5):
            pre = ContractResult()
            pre.add_check("check", True)
            post = ContractResult()
            post.add_check("check", True)

            bundle = EvidenceBundle.create(
                operation=f"op{i}",
                input_data=f"input{i}",
                output_data=f"output{i}",
                input_token_count=10,
                output_token_count=5,
                parameters={},
                preconditions=pre,
                postconditions=post,
            )
            bundles.append(bundle)

        results, stats = batch_verifier.verify_bundles(bundles)

        assert len(results) == 5
        assert stats["count"] == 5
        assert stats["passed"] == 5

    def test_aggregate_statistics(self):
        batch_verifier = BatchVerifier()

        bundles = []
        for i in range(4):
            pre = ContractResult()
            pre.add_check("check", True)

            post = ContractResult()
            post.add_check("check", i < 3)  # The last bundle fails.

            bundle = EvidenceBundle.create(
                operation="op",
                input_data="in",
                output_data="out",
                input_token_count=10,
                output_token_count=5,
                parameters={},
                preconditions=pre,
                postconditions=post,
            )
            bundles.append(bundle)

        results, stats = batch_verifier.verify_bundles(bundles)

        assert stats["passed"] == 3
        assert stats["failed"] == 1
        assert stats["pass_rate"] == 0.75


class TestVerificationResult:
    def test_to_dict(self):
        result = VerificationResult(
            verified=True, preconditions=ContractResult(), postconditions=ContractResult()
        )

        d = result.to_dict()
        assert d["verified"] is True
        assert "all_contracts_passed" in d
        assert "preconditions" in d

    def test_all_contracts_passed(self):
        pre = ContractResult()
        pre.add_check("check", True)

        post = ContractResult()
        post.add_check("check", True)

        result = VerificationResult(verified=True, preconditions=pre, postconditions=post)

        assert result.all_contracts_passed

    def test_violations_tracking(self):
        result = VerificationResult(verified=False)
        result.violations.append(
            ContractViolation(
                contract_name="test",
                contract_type=ContractType.PRECONDITION,
                expected="pass",
                actual="fail",
            )
        )

        assert len(result.violations) == 1
        assert result.violations[0].contract_type == ContractType.PRECONDITION


class TestContractViolation:
    def test_to_dict(self):
        violation = ContractViolation(
            contract_name="empty_check",
            contract_type=ContractType.PRECONDITION,
            expected="non-empty",
            actual="empty",
            severity="error",
            remediation="Provide valid input",
        )

        d = violation.to_dict()
        assert d["contract_name"] == "empty_check"
        assert d["contract_type"] == "precondition"
        assert d["severity"] == "error"
        assert d["remediation"] == "Provide valid input"
