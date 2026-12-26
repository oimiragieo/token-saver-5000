"""benchmark guard — consolidated from coverage_boost1-4/4b (backlog N10 re-filing).

Moved verbatim (byte-for-byte class bodies); nothing reworded.
"""


class TestBenchmarkGuard:
    def test_missing_thresholds(self):
        from src.benchmark_guard import evaluate_report_against_thresholds

        violations = evaluate_report_against_thresholds(mode="unknown", report={}, thresholds={})
        assert len(violations) == 1
        assert "Missing thresholds" in violations[0].message

    def test_load_json(self, tmp_path):
        from src.benchmark_guard import load_json

        f = tmp_path / "test.json"
        f.write_text('{"key": "value"}')
        data = load_json(f)
        assert data["key"] == "value"
