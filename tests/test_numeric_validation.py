"""
Unit tests for numeric validation utilities.

Tests for percentile validation and processing functions extracted from main.py.
"""

import logging
from types import SimpleNamespace
from typing import cast

import pytest
from forecasting_tools.data_models.numeric_report import Percentile
from forecasting_tools.data_models.questions import NumericQuestion
from pydantic import ValidationError

from metaculus_bot.numeric.config import STANDARD_PERCENTILES
from metaculus_bot.numeric.validation import (
    detect_unit_mismatch,
    resolve_zero_point,
    sort_by_percentile_level,
    validate_percentile_count_and_values,
)


def _make_question(
    open_upper=False,
    open_lower=False,
    lower=0.0,
    upper=100.0,
    zero_point=None,
    cdf_size=201,
):
    return cast(
        NumericQuestion,
        SimpleNamespace(
            open_upper_bound=open_upper,
            open_lower_bound=open_lower,
            upper_bound=upper,
            lower_bound=lower,
            zero_point=zero_point,
            id_of_question=999,
            cdf_size=cdf_size,
        ),
    )


def _configured_percentiles() -> list[Percentile]:
    return [Percentile(percentile=percentile, value=percentile * 100) for percentile in STANDARD_PERCENTILES]


class TestUnitMismatchFailsShut:
    """``detect_unit_mismatch`` may never report "no mismatch" because it broke.

    It used to wrap its arithmetic in ``except (AttributeError, TypeError,
    ValueError): return False, ""`` — the same answer a passing check gives — so a
    crash inside the guard silently published the order-of-magnitude error the
    guard exists to block. Errors now propagate; every caller treats that the way
    it treats a detected mismatch (drop the forecaster, or fall back to MEDIAN on
    the stacker path).
    """

    def test_unparseable_value_propagates(self):
        question = _make_question()
        broken = cast(
            list[Percentile],
            [SimpleNamespace(percentile=p.percentile, value="not-a-number") for p in _configured_percentiles()],
        )

        with pytest.raises(ValueError, match="could not convert string to float"):
            detect_unit_mismatch(broken, question)

    def test_missing_value_attribute_propagates(self):
        question = _make_question()
        broken = cast(list[Percentile], [SimpleNamespace(percentile=0.5)])

        with pytest.raises(AttributeError):
            detect_unit_mismatch(broken, question)

    def test_empty_list_is_still_a_mismatch(self):
        """The one honest early return: nothing to judge means withhold."""
        mismatch, reason = detect_unit_mismatch([], _make_question())
        assert mismatch is True
        assert reason == "empty percentile values"

    def test_healthy_declaration_passes(self):
        assert detect_unit_mismatch(_configured_percentiles(), _make_question()) == (False, "")


class TestPercentileValidation:
    """Test percentile validation functions."""

    def test_validate_percentile_count_and_values_success(self):
        validate_percentile_count_and_values(_configured_percentiles())

    def test_validate_percentile_rejects_incomplete_sets(self):
        configured = _configured_percentiles()
        for incomplete in (configured[:-1], configured[:-2]):
            with pytest.raises(ValidationError):
                validate_percentile_count_and_values(incomplete)

    def test_validate_percentile_wrong_values(self):
        """Test validation fails with wrong percentile values (right count, wrong label)."""
        percentiles = _configured_percentiles()
        first, second = STANDARD_PERCENTILES[:2]
        percentiles[0] = Percentile(percentile=(first + second) / 2, value=percentiles[0].value)

        with pytest.raises(ValidationError):
            validate_percentile_count_and_values(percentiles)

    def test_sort_by_percentile_level(self):
        """Test sorting declarations by percentile level."""
        # Create unsorted percentiles
        percentiles = [
            Percentile(percentile=0.90, value=90.0),
            Percentile(percentile=0.05, value=5.0),
            Percentile(percentile=0.60, value=60.0),
            Percentile(percentile=0.20, value=20.0),
        ]

        sorted_percentiles = sort_by_percentile_level(percentiles)

        # Check they are sorted by percentile level
        expected_order = [0.05, 0.20, 0.60, 0.90]
        actual_order = [p.percentile for p in sorted_percentiles]

        assert actual_order == expected_order


class TestResolveZeroPoint:
    """``resolve_zero_point`` picks the ``zero_point`` every CDF for a question is built with."""

    @pytest.mark.parametrize("cdf_size", [201, 100, 451, 2001])
    def test_log_scaled_question_keeps_its_zero_point_on_any_grid(self, cdf_size):
        """The platform declares geometric bins on a ``zero_point`` question at every bin count.

        Until 2026-09 a non-201 grid forced ``None`` here, publishing probabilities computed on a
        linear axis against the platform's geometric bins.
        """
        question = _make_question(lower=10.0, zero_point=1.0, cdf_size=cdf_size)
        assert resolve_zero_point(question) == 1.0

    def test_linear_question_has_none(self):
        assert resolve_zero_point(_make_question(cdf_size=201)) is None

    def test_zero_point_at_the_lower_bound_falls_back_to_linear_and_says_so(self, caplog):
        """The geometric axis divides by ``lower - zero_point``, so this shape has no log grid."""
        question = _make_question(lower=0.0, zero_point=0.0, cdf_size=201)
        with caplog.at_level(logging.WARNING, logger="metaculus_bot.numeric.validation"):
            assert resolve_zero_point(question) is None
        assert "Forcing linear scale" in caplog.text
