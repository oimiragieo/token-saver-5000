"""`estimate_accuracy` depends on the relative error of the estimate.

An error of 1.5 is large for a ratio of 1.25 and small for a ratio of 16, so the difference
between the ratios alone does not describe the accuracy.
"""

from __future__ import annotations

import pytest

from src.handlers.compression_handlers import classify_estimate_accuracy


class TestMeasuredDocuments:
    """Estimated and measured ratios of two public documents."""

    def test_close_estimate_on_a_large_doc_is_excellent(self):
        # pgvector README: 0.8% relative error.
        assert classify_estimate_accuracy(actual=2.194, estimated=2.177) == "excellent"

    def test_the_124_percent_under_prediction_is_not_excellent(self):
        # The relative error is 55%, the absolute difference only 1.557.
        assert classify_estimate_accuracy(actual=2.810, estimated=1.253) != "excellent"


class TestScaleInvariance:
    """The same relative error gives the same grade for every ratio."""

    @pytest.mark.parametrize(
        "actual,estimated",
        [
            (2.0, 1.9),  # 5% off, low ratio
            (10.0, 9.5),  # 5% off, mid ratio
            (20.0, 19.0),  # 5% off, high ratio
        ],
    )
    def test_a_small_proportional_miss_grades_the_same_at_any_scale(self, actual, estimated):
        assert classify_estimate_accuracy(actual=actual, estimated=estimated) == "excellent"

    @pytest.mark.parametrize(
        "actual,estimated",
        [
            (2.0, 1.0),  # 50% off, low ratio
            (10.0, 5.0),  # 50% off, mid ratio
            (20.0, 10.0),  # 50% off, high ratio
        ],
    )
    def test_a_large_proportional_miss_grades_the_same_at_any_scale(self, actual, estimated):
        assert classify_estimate_accuracy(actual=actual, estimated=estimated) == "fair"


class TestBandsAreOrdered:
    def test_grades_degrade_monotonically_as_error_grows(self):
        grades = [classify_estimate_accuracy(actual=10.0, estimated=est) for est in (9.8, 7.5, 3.0)]
        assert grades == ["excellent", "good", "fair"]


class TestDegenerateInputs:
    """A grader that raises on the compression path is worse than a wrong grade."""

    def test_zero_actual_ratio_does_not_divide_by_zero(self):
        assert classify_estimate_accuracy(actual=0.0, estimated=1.0) == "fair"

    def test_both_zero_is_not_an_error(self):
        assert isinstance(classify_estimate_accuracy(actual=0.0, estimated=0.0), str)

    def test_negative_or_nonsense_input_still_returns_a_grade(self):
        assert isinstance(classify_estimate_accuracy(actual=-1.0, estimated=2.0), str)

    def test_over_prediction_is_graded_the_same_as_under_prediction(self):
        # The error is relative to `actual` in both directions.
        under = classify_estimate_accuracy(actual=10.0, estimated=5.0)
        over = classify_estimate_accuracy(actual=10.0, estimated=15.0)
        assert under == over == "fair"


class TestZeroAndInfiniteRatios:
    """Values for which a relative error cannot be computed directly."""

    def test_huge_int_does_not_raise(self):
        # math.isfinite(10**400) raises OverflowError.
        assert classify_estimate_accuracy(actual=10**400, estimated=1.0) == "fair"
        assert classify_estimate_accuracy(actual=2.0, estimated=10**400) == "fair"

    def test_an_exact_band_boundary_allows_for_rounding(self):
        # abs(3.0-4.2)/3.0 == 0.4000000000000001, which still counts as 40%.
        assert classify_estimate_accuracy(actual=3.0, estimated=4.2) == "good"

    def test_the_rounding_tolerance_is_small(self):
        # An error of more than 40% is "fair".
        assert classify_estimate_accuracy(actual=3.0, estimated=4.25) == "fair"
