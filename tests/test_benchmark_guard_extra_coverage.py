"""Further error cases of the benchmark guard."""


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
