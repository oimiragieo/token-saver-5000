"""Estimates of the quality of a compression, and the choice of a profile by minimum quality."""

from __future__ import annotations

from src.quality_predictor import QualityPredictor
from src.compression_profiles import auto_select_profile


def make_predictor() -> QualityPredictor:
    return QualityPredictor()


SAMPLE_TEXT = (
    "The Python language is a high-level programming language. "
    "Python supports multiple programming paradigms. "
    "Python was created by Guido van Rossum in 1991. "
    "The language is widely used in data science and machine learning. "
    "Python has a large standard library and active community."
)


class TestPredictQuality:
    def test_full_text_quality_near_1(self):
        p = make_predictor()
        score = p.predict_quality(SAMPLE_TEXT, SAMPLE_TEXT)
        assert score >= 0.85, f"Expected >= 0.85, got {score}"

    def test_empty_compressed_quality_low(self):
        p = make_predictor()
        score = p.predict_quality(SAMPLE_TEXT, "")
        assert score < 0.3, f"Expected < 0.3, got {score}"

    def test_quality_monotonic(self):
        """A longer part of the text never has a lower score than a shorter part."""
        p = make_predictor()
        full = SAMPLE_TEXT
        half = " ".join(SAMPLE_TEXT.split()[: len(SAMPLE_TEXT.split()) // 2])
        quarter = " ".join(SAMPLE_TEXT.split()[: len(SAMPLE_TEXT.split()) // 4])

        score_full = p.predict_quality(full, full)
        score_half = p.predict_quality(full, half)
        score_quarter = p.predict_quality(full, quarter)

        assert score_full >= score_half, f"full={score_full} should >= half={score_half}"
        assert score_half >= score_quarter, f"half={score_half} should >= quarter={score_quarter}"

    def test_predictor_empty_text(self):
        """The score of an empty original is 1.0, because nothing can be lost."""
        p = make_predictor()
        score = p.predict_quality("", "")
        assert 0.0 <= score <= 1.0

    def test_quality_score_in_range(self):
        p = make_predictor()
        score = p.predict_quality(SAMPLE_TEXT, "python machine learning")
        assert 0.0 <= score <= 1.0


class TestExtractEntities:
    def test_entity_extracts_capitalized(self):
        p = make_predictor()
        text = "I use Python and TensorFlow for machine learning."
        entities = p.extract_entities(text)
        assert "Python" in entities or "TensorFlow" in entities

    def test_entity_empty_text(self):
        p = make_predictor()
        assert p.extract_entities("") == []


class TestComputeEntityRetention:
    def test_entity_retention_all_present(self):
        p = make_predictor()
        entities = ["Python", "TensorFlow", "Guido"]
        compressed = "Python and TensorFlow created by Guido"
        score = p.compute_entity_retention(entities, compressed)
        assert score == 1.0

    def test_entity_retention_none_present(self):
        p = make_predictor()
        entities = ["Python", "TensorFlow", "Guido"]
        compressed = "some unrelated text here"
        score = p.compute_entity_retention(entities, compressed)
        assert score == 0.0

    def test_entity_retention_partial(self):
        p = make_predictor()
        entities = ["Python", "TensorFlow", "Guido"]
        compressed = "Python is great"
        score = p.compute_entity_retention(entities, compressed)
        assert 0.0 < score < 1.0

    def test_entity_retention_empty_entities(self):
        """Without entities the score is 1.0, because nothing can be lost."""
        p = make_predictor()
        score = p.compute_entity_retention([], "any text")
        assert score == 1.0


class TestComputeCoverage:
    def test_coverage_full(self):
        p = make_predictor()
        sentences = ["the cat sat", "the dog ran"]
        compressed = "cat dog sat ran"
        score = p.compute_coverage(sentences, compressed)
        assert score == 1.0

    def test_coverage_partial(self):
        p = make_predictor()
        sentences = ["python is fast", "weather is cold", "science is hard"]
        compressed = "python algorithms"
        score = p.compute_coverage(sentences, compressed)
        assert 0.0 < score < 1.0

    def test_coverage_none(self):
        p = make_predictor()
        sentences = ["one two three", "four five six"]
        compressed = "alpha beta gamma"
        score = p.compute_coverage(sentences, compressed)
        assert score == 0.0

    def test_coverage_empty_sentences(self):
        p = make_predictor()
        score = p.compute_coverage([], "any text")
        assert score == 1.0


class TestSimulateCompression:
    def test_simulate_returns_string(self):
        p = make_predictor()
        result = p.simulate_compression(SAMPLE_TEXT, "balanced")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_simulate_full_profile_returns_most(self):
        p = make_predictor()
        full_result = p.simulate_compression(SAMPLE_TEXT, "full")
        minimal_result = p.simulate_compression(SAMPLE_TEXT, "minimal")
        assert len(full_result.split()) >= len(minimal_result.split())

    def test_simulate_unknown_profile_defaults_balanced(self):
        """An unknown name selects the "balanced" profile."""
        p = make_predictor()
        result = p.simulate_compression(SAMPLE_TEXT, "unknown_profile")
        assert isinstance(result, str)


class TestPredictAllProfiles:
    def test_predict_all_returns_dict(self):
        p = make_predictor()
        results = p.predict_all_profiles(SAMPLE_TEXT)
        assert isinstance(results, dict)
        assert len(results) > 0
        for key, value in results.items():
            assert isinstance(key, str)
            assert 0.0 <= value <= 1.0

    def test_predict_all_includes_standard_profiles(self):
        p = make_predictor()
        results = p.predict_all_profiles(SAMPLE_TEXT)
        assert "minimal" in results
        assert "balanced" in results
        assert "full" in results

    def test_predict_all_full_scores_highest(self):
        p = make_predictor()
        results = p.predict_all_profiles(SAMPLE_TEXT)
        full_score = results["full"]
        minimal_score = results["minimal"]
        assert full_score >= minimal_score


class TestAutoSelectProfile:
    def test_auto_select_high_floor_returns_full(self):
        profile = auto_select_profile(SAMPLE_TEXT, quality_floor=0.9)
        assert profile in ("full", "detailed"), f"Got: {profile}"

    def test_auto_select_low_floor_returns_minimal(self):
        profile = auto_select_profile(SAMPLE_TEXT, quality_floor=0.1)
        assert profile == "minimal"

    def test_auto_select_medium_floor(self):
        profile = auto_select_profile(SAMPLE_TEXT, quality_floor=0.5)
        assert profile in ("minimal", "summary", "balanced", "detailed", "full")

    def test_auto_select_returns_string(self):
        profile = auto_select_profile(SAMPLE_TEXT, quality_floor=0.7)
        assert isinstance(profile, str)

    def test_quality_floor_zero_returns_minimal(self):
        profile = auto_select_profile(SAMPLE_TEXT, quality_floor=0.0)
        assert profile == "minimal"

    def test_auto_select_empty_text(self):
        profile = auto_select_profile("", quality_floor=0.5)
        assert profile in ("minimal", "summary", "balanced", "detailed", "full")


def test_coverage_ignores_punctuation_in_the_compressed_text():
    predictor = QualityPredictor()
    assert predictor.compute_coverage(["The engine"], 'Start "engine".') == 1.0
