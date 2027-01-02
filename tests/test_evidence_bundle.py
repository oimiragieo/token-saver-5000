"""Tests for evidence bundles, contract checks and the hash chain of EvidenceStore."""

import json
import tempfile
import time
from pathlib import Path

from src.evidence_bundle import (
    EvidenceBundle,
    EvidenceStore,
    ContractResult,
    ContractCheck,
    ContractStatus,
    QualityMetrics,
    get_evidence_store,
    reset_evidence_store,
)
from unittest.mock import MagicMock
import pytest


class TestContractCheck:
    def test_create_passed_check(self):
        check = ContractCheck(name="test_check", status=ContractStatus.PASSED, message="All good")
        assert check.name == "test_check"
        assert check.status == ContractStatus.PASSED
        assert check.message == "All good"

    def test_create_failed_check(self):
        check = ContractCheck(
            name="validation",
            status=ContractStatus.FAILED,
            message="Validation failed",
            details={"field": "input", "reason": "empty"},
        )
        assert check.status == ContractStatus.FAILED
        assert check.details["field"] == "input"

    def test_to_dict(self):
        check = ContractCheck(name="test", status=ContractStatus.PASSED)
        d = check.to_dict()
        assert d["name"] == "test"
        assert d["status"] == "passed"

    def test_from_dict(self):
        data = {"name": "test", "status": "failed", "message": "Error"}
        check = ContractCheck.from_dict(data)
        assert check.name == "test"
        assert check.status == ContractStatus.FAILED


class TestContractResult:
    def test_empty_result(self):
        result = ContractResult()
        assert result.overall_passed
        assert result.passed_count == 0
        assert result.failed_count == 0

    def test_add_passing_check(self):
        result = ContractResult()
        result.add_check("check1", True, "Passed")
        result.add_check("check2", True)

        assert result.overall_passed
        assert result.passed_count == 2
        assert result.failed_count == 0

    def test_add_failing_check(self):
        result = ContractResult()
        result.add_check("check1", True)
        result.add_check("check2", False, "Failed!")

        assert not result.overall_passed
        assert result.passed_count == 1
        assert result.failed_count == 1

    def test_add_error_check(self):
        result = ContractResult()
        result.add_error("error_check", "Something went wrong")

        assert not result.overall_passed
        assert result.checks[0].status == ContractStatus.ERROR

    def test_serialization_roundtrip(self):
        result = ContractResult()
        result.add_check("check1", True)
        result.add_check("check2", False, "Failed")

        d = result.to_dict()
        restored = ContractResult.from_dict(d)

        assert restored.overall_passed == result.overall_passed
        assert len(restored.checks) == len(result.checks)


class TestQualityMetrics:
    def test_empty_metrics(self):
        metrics = QualityMetrics()
        assert metrics.ssim_score is None
        assert metrics.compression_ratio is None

    def test_partial_metrics(self):
        metrics = QualityMetrics(ssim_score=0.92, compression_ratio=5.5)
        assert metrics.ssim_score == 0.92
        assert metrics.embedding_similarity is None

    def test_custom_metrics(self):
        metrics = QualityMetrics(custom_metrics={"my_metric": 0.75})
        assert metrics.custom_metrics["my_metric"] == 0.75

    def test_to_dict_filters_none(self):
        metrics = QualityMetrics(ssim_score=0.9)
        d = metrics.to_dict()
        assert "ssim_score" in d
        assert "embedding_similarity" not in d

    def test_from_dict(self):
        data = {"ssim_score": 0.88, "compression_ratio": 7.5, "custom_metrics": {"test": 1.0}}
        metrics = QualityMetrics.from_dict(data)
        assert metrics.ssim_score == 0.88
        assert metrics.compression_ratio == 7.5
        assert metrics.custom_metrics["test"] == 1.0


class TestEvidenceBundle:
    def test_create_bundle(self):
        bundle = EvidenceBundle.create(
            operation="ingest",
            input_data="Hello world",
            output_data="skeleton",
            input_token_count=2,
            output_token_count=1,
            parameters={"fidelity": "BALANCED"},
        )

        assert bundle.operation == "ingest"
        assert bundle.input_token_count == 2
        assert bundle.output_token_count == 1
        assert bundle.bundle_hash is not None
        assert len(bundle.bundle_hash) == 64  # length of a SHA-256 digest in hexadecimal

    def test_hash_determinism(self):
        """The hashes of input and output depend only on their content, not on the time."""
        params = {
            "operation": "test",
            "input_data": "same input",
            "output_data": "same output",
            "input_token_count": 10,
            "output_token_count": 5,
            "parameters": {"key": "value"},
        }

        bundle1 = EvidenceBundle.create(**params)
        time.sleep(0.01)
        bundle2 = EvidenceBundle.create(**params)

        assert bundle1.input_hash == bundle2.input_hash
        assert bundle1.output_hash == bundle2.output_hash

    def test_integrity_verification(self):
        bundle = EvidenceBundle.create(
            operation="test",
            input_data="data",
            output_data="result",
            input_token_count=1,
            output_token_count=1,
            parameters={},
        )

        assert bundle.verify_integrity()

        bundle.input_token_count = 999

        assert not bundle.verify_integrity()

    def test_compression_achieved(self):
        bundle = EvidenceBundle.create(
            operation="compress",
            input_data="a" * 1000,
            output_data="summary",
            input_token_count=100,
            output_token_count=10,
            parameters={},
        )

        assert bundle.compression_achieved == 10.0

    def test_contracts_satisfied(self):
        pre = ContractResult()
        pre.add_check("pre1", True)

        post = ContractResult()
        post.add_check("post1", True)

        bundle = EvidenceBundle.create(
            operation="test",
            input_data="in",
            output_data="out",
            input_token_count=1,
            output_token_count=1,
            parameters={},
            preconditions=pre,
            postconditions=post,
        )

        assert bundle.contracts_satisfied

        post2 = ContractResult()
        post2.add_check("post1", False)

        bundle2 = EvidenceBundle.create(
            operation="test",
            input_data="in",
            output_data="out",
            input_token_count=1,
            output_token_count=1,
            parameters={},
            preconditions=pre,
            postconditions=post2,
        )

        assert not bundle2.contracts_satisfied

    def test_serialization_roundtrip(self):
        pre = ContractResult()
        pre.add_check("check1", True)

        post = ContractResult()
        post.add_check("check2", True)

        metrics = QualityMetrics(ssim_score=0.9, compression_ratio=5.0)

        bundle = EvidenceBundle.create(
            operation="test",
            input_data="input text here",
            output_data="output skeleton",
            input_token_count=100,
            output_token_count=20,
            parameters={"fidelity": "BALANCED", "threshold": 0.75},
            quality_metrics=metrics,
            preconditions=pre,
            postconditions=post,
            metadata={"source": "test"},
        )

        d = bundle.to_dict()
        json_str = json.dumps(d)

        d2 = json.loads(json_str)
        restored = EvidenceBundle.from_dict(d2)

        assert restored.operation == bundle.operation
        assert restored.input_hash == bundle.input_hash
        assert restored.bundle_hash == bundle.bundle_hash
        assert restored.quality_metrics.ssim_score == 0.9
        assert restored.metadata["source"] == "test"


class TestEvidenceStore:
    def test_empty_store(self):
        store = EvidenceStore()
        assert len(store) == 0
        assert store.chain_valid

    def test_append_bundle(self):
        store = EvidenceStore()

        bundle1 = EvidenceBundle.create(
            operation="op1",
            input_data="in1",
            output_data="out1",
            input_token_count=1,
            output_token_count=1,
            parameters={},
        )

        store.append(bundle1)
        assert len(store) == 1

    def test_chain_linking(self):
        store = EvidenceStore()

        bundle1 = EvidenceBundle.create(
            operation="op1",
            input_data="in1",
            output_data="out1",
            input_token_count=1,
            output_token_count=1,
            parameters={},
        )
        store.append(bundle1)

        bundle2 = EvidenceBundle.create(
            operation="op2",
            input_data="in2",
            output_data="out2",
            input_token_count=2,
            output_token_count=1,
            parameters={},
        )
        store.append(bundle2)

        assert bundle2.previous_bundle_hash == bundle1.bundle_hash

    def test_chain_verification(self):
        store = EvidenceStore()

        for i in range(5):
            bundle = EvidenceBundle.create(
                operation=f"op{i}",
                input_data=f"in{i}",
                output_data=f"out{i}",
                input_token_count=i + 1,
                output_token_count=1,
                parameters={},
            )
            store.append(bundle)

        is_valid, errors = store.verify_chain()
        assert is_valid
        assert len(errors) == 0

    def test_tampered_chain_detection(self):
        store = EvidenceStore()

        bundle1 = EvidenceBundle.create(
            operation="op1",
            input_data="in1",
            output_data="out1",
            input_token_count=1,
            output_token_count=1,
            parameters={},
        )
        store.append(bundle1)

        bundle2 = EvidenceBundle.create(
            operation="op2",
            input_data="in2",
            output_data="out2",
            input_token_count=2,
            output_token_count=1,
            parameters={},
        )
        store.append(bundle2)

        store._bundles[0].input_token_count = 999

        is_valid, errors = store.verify_chain()
        assert not is_valid
        assert len(errors) > 0

    def test_get_by_operation(self):
        store = EvidenceStore()

        for op in ["ingest", "ingest", "modulate", "search"]:
            bundle = EvidenceBundle.create(
                operation=op,
                input_data="data",
                output_data="result",
                input_token_count=1,
                output_token_count=1,
                parameters={},
            )
            store.append(bundle)

        ingest_bundles = store.get_by_operation("ingest")
        assert len(ingest_bundles) == 2

    def test_get_failed_contracts(self):
        store = EvidenceStore()

        good_post = ContractResult()
        good_post.add_check("check", True)

        good = EvidenceBundle.create(
            operation="good",
            input_data="in",
            output_data="out",
            input_token_count=1,
            output_token_count=1,
            parameters={},
            postconditions=good_post,
        )
        store.append(good)

        bad_post = ContractResult()
        bad_post.add_check("check", False)

        bad = EvidenceBundle.create(
            operation="bad",
            input_data="in",
            output_data="out",
            input_token_count=1,
            output_token_count=1,
            parameters={},
            postconditions=bad_post,
        )
        store.append(bad)

        failed = store.get_failed_contracts()
        assert len(failed) == 1
        assert failed[0].operation == "bad"

    def test_statistics(self):
        store = EvidenceStore()

        for i in range(10):
            bundle = EvidenceBundle.create(
                operation="ingest" if i < 7 else "search",
                input_data="data" * (i + 1),
                output_data="result",
                input_token_count=(i + 1) * 10,
                output_token_count=10,
                parameters={},
            )
            store.append(bundle)

        stats = store.get_statistics()
        assert stats["total_bundles"] == 10
        assert "ingest" in stats["operations"]
        assert stats["operations"]["ingest"]["count"] == 7

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "evidence.json"

            store1 = EvidenceStore(storage_path=path)
            for i in range(3):
                bundle = EvidenceBundle.create(
                    operation=f"op{i}",
                    input_data=f"in{i}",
                    output_data=f"out{i}",
                    input_token_count=i + 1,
                    output_token_count=1,
                    parameters={},
                )
                store1.append(bundle)

            store2 = EvidenceStore(storage_path=path)
            assert len(store2) == 3

            is_valid, errors = store2.verify_chain()
            assert is_valid

    def test_iteration(self):
        store = EvidenceStore()

        for i in range(3):
            bundle = EvidenceBundle.create(
                operation=f"op{i}",
                input_data=f"in{i}",
                output_data=f"out{i}",
                input_token_count=1,
                output_token_count=1,
                parameters={},
            )
            store.append(bundle)

        operations = [b.operation for b in store]
        assert operations == ["op0", "op1", "op2"]

    def test_indexing(self):
        store = EvidenceStore()

        bundle = EvidenceBundle.create(
            operation="test",
            input_data="in",
            output_data="out",
            input_token_count=1,
            output_token_count=1,
            parameters={},
        )
        store.append(bundle)

        assert store[0].operation == "test"


class TestGlobalStore:
    def setup_method(self):
        reset_evidence_store()

    def test_get_global_store(self):
        store1 = get_evidence_store()
        store2 = get_evidence_store()
        assert store1 is store2

    def test_reset_global_store(self):
        store1 = get_evidence_store()
        bundle = EvidenceBundle.create(
            operation="test",
            input_data="in",
            output_data="out",
            input_token_count=1,
            output_token_count=1,
            parameters={},
        )
        store1.append(bundle)

        reset_evidence_store()

        store2 = get_evidence_store()
        assert len(store2) == 0


class TestStoredBundles:
    """Bundles that are read from a file or contain values without a JSON form."""

    def _bundle(self, **parameters):
        return EvidenceBundle.create("compress", "in", "out", 10, 5, parameters=parameters)

    def test_bundle_without_stored_checks_can_be_read(self):
        data = self._bundle(ratio=0.2).to_dict()
        del data["preconditions"], data["postconditions"]
        assert EvidenceBundle.from_dict(data).preconditions.checks == []

    def test_outcome_of_stored_checks_is_derived_if_it_is_missing(self):
        failed = ContractCheck(name="c", status=ContractStatus.FAILED).to_dict()
        assert ContractResult.from_dict({"checks": [failed]}).overall_passed is False

    def test_parameters_without_a_json_form_do_not_destroy_the_file(self, tmp_path):
        path = tmp_path / "evidence.json"
        store = EvidenceStore(storage_path=path)
        store.append(self._bundle(ratio=0.2))
        store.append(self._bundle(source=Path("a.txt")))
        restored = EvidenceStore(storage_path=path)
        assert len(restored) == 2
        assert restored.verify_chain()[0] is True


class TestEvidenceBundleEdgeCases:
    def test_contract_check_from_dict(self):
        from src.evidence_bundle import ContractCheck, ContractStatus

        data = {"name": "test", "status": "passed", "message": "ok"}
        check = ContractCheck.from_dict(data)
        assert check.status == ContractStatus.PASSED

    def test_contract_result_add_error(self):
        from src.evidence_bundle import ContractResult

        cr = ContractResult()
        cr.add_error("check1", "something broke")
        assert not cr.overall_passed
        assert cr.failed_count == 0  # an error is counted separately from a failed check

    def test_contract_result_roundtrip(self):
        from src.evidence_bundle import ContractResult

        cr = ContractResult()
        cr.add_check("test1", True, "ok")
        cr.add_check("test2", False, "bad")
        d = cr.to_dict()
        cr2 = ContractResult.from_dict(d)
        assert cr2.passed_count == 1
        assert cr2.failed_count == 1

    def test_quality_metrics_roundtrip(self):
        from src.evidence_bundle import QualityMetrics

        qm = QualityMetrics(ssim_score=0.9, custom_metrics={"extra": 1.0})
        d = qm.to_dict()
        qm2 = QualityMetrics.from_dict(d)
        assert qm2.ssim_score == 0.9


class TestEvidenceBundle_boost4b:
    def test_quality_metrics_to_dict_partial(self):
        from src.evidence_bundle import QualityMetrics

        metrics = QualityMetrics(
            ssim_score=None,
            embedding_similarity=0.9,
            compression_ratio=None,
            token_reduction=0.5,
            structure_score=None,
            custom_metrics={"my_metric": 0.7},
        )
        d = metrics.to_dict()
        assert "embedding_similarity" in d
        assert "token_reduction" in d
        assert "custom_metrics" in d
        assert "ssim_score" not in d

    def test_compression_achieved_zero_input(self):
        from src.evidence_bundle import EvidenceBundle

        bundle = MagicMock(spec=EvidenceBundle)
        bundle.input_token_count = 0
        bundle.output_token_count = 50
        # The mock has no working property, so its getter is called directly.
        result = EvidenceBundle.compression_achieved.fget(bundle)
        assert result == 0.0

    def test_store_chain_integrity_violation(self):
        from src.evidence_bundle import EvidenceStore, EvidenceBundle

        store = EvidenceStore()
        b1 = MagicMock(spec=EvidenceBundle)
        b1.bundle_hash = "hash1"
        b1.previous_bundle_hash = None
        b1._compute_hash = MagicMock(return_value="hash1")
        store._bundles = [b1]

        b2 = MagicMock(spec=EvidenceBundle)
        b2.previous_bundle_hash = "wrong_hash"
        with pytest.raises(ValueError, match="Chain integrity"):
            store.append(b2)

    def test_verify_chain_with_broken_link(self):
        from src.evidence_bundle import EvidenceStore

        store = EvidenceStore()
        b1 = MagicMock()
        b1.verify_integrity.return_value = True
        b1.bundle_hash = "hash1"
        b1.bundle_id = "b1"
        b1.previous_bundle_hash = None

        b2 = MagicMock()
        b2.verify_integrity.return_value = True
        b2.bundle_hash = "hash2"
        b2.bundle_id = "b2"
        b2.previous_bundle_hash = "wrong_hash"

        store._bundles = [b1, b2]
        valid, errors = store.verify_chain()
        assert not valid
        assert len(errors) > 0

    def test_get_by_time_range(self):
        from src.evidence_bundle import EvidenceStore

        store = EvidenceStore()
        b1 = MagicMock()
        b1.timestamp = 100.0
        b2 = MagicMock()
        b2.timestamp = 200.0
        b3 = MagicMock()
        b3.timestamp = 300.0
        store._bundles = [b1, b2, b3]

        result = store.get_by_time_range(start_time=150.0, end_time=250.0)
        assert len(result) == 1
        assert result[0].timestamp == 200.0

    def test_time_range_without_limits_is_a_copy(self):
        from src.evidence_bundle import EvidenceStore

        store = EvidenceStore()
        store._bundles.append(MagicMock(timestamp=100.0))

        store.get_by_time_range().clear()

        assert len(store.get_by_time_range()) == 1

    def test_store_save_and_load(self, tmp_path):
        from src.evidence_bundle import EvidenceStore

        store = EvidenceStore(storage_path=tmp_path / "evidence.json")
        store._bundles = []
        store._save()
        assert (tmp_path / "evidence.json").exists()

    def test_store_load_failure(self, tmp_path):
        from src.evidence_bundle import EvidenceStore

        bad_file = tmp_path / "bad.json"
        bad_file.write_text("invalid json{{{")
        store = EvidenceStore(storage_path=bad_file)
        store._load()
        assert list(store._bundles) == []
        assert store._chain_valid is False

    def test_clear_with_storage(self, tmp_path):
        from src.evidence_bundle import EvidenceStore

        store_file = tmp_path / "evidence.json"
        store_file.write_text("{}")
        store = EvidenceStore(storage_path=store_file)
        store._bundles = [MagicMock()]
        store.clear()
        assert list(store._bundles) == []
        assert not store_file.exists()
