from __future__ import annotations

from abc import ABC
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np
import pytest
from forecasting_tools.data_models.forecast_report import ForecastReport
from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from pydantic import Field

from metaculus_bot.numeric.config import PCHIP_CDF_POINTS, STANDARD_PERCENTILES, grid_step_constraints
from metaculus_bot.numeric.date_axis import as_epoch_question
from metaculus_bot.numeric.utils import (
    aggregate_binary_mean,
    aggregate_numeric,
    bound_messages,
    nominal_bounds,
    pmf_bound_messages,
)
from metaculus_bot.prompts import binary_prompt, multiple_choice_prompt, numeric_prompt
from metaculus_bot.structured_output_schema import MultipleChoiceStructured, NumericStructured, parse_structured_block
from metaculus_bot.utils.logging_utils import compact_log_report_summary
from tests.mantic_fakes import load_preseason_date_question
from tests.pipeline_test_helpers import assert_server_accepts_cdf, cdf_heights, distribution_from_heights

if TYPE_CHECKING:
    from forecasting_tools.helpers.metaculus_client import MetaculusClient


def _open_time() -> datetime:
    return datetime.now() - timedelta(days=30)


def _resolve_time() -> datetime:
    return datetime.now() + timedelta(days=365)


# ---------- Prompt builders -------------------------------------------------


def test_binary_prompt_contains_inputs():
    question = BinaryQuestion(
        id_of_question=2,
        id_of_post=2,
        page_url="example",
        question_text="Will it rain tomorrow?",
        background_info="Some background",
        resolution_criteria="Criteria",
        fine_print="Fine print",
        published_time=None,
        close_time=None,
        open_time=_open_time(),
        scheduled_resolution_time=_resolve_time(),
    )
    prompt = binary_prompt(question, "research snippet")
    assert "Will it rain tomorrow?" in prompt
    assert "research snippet" in prompt


def test_multiple_choice_prompt_contains_options():
    question = MultipleChoiceQuestion(
        id_of_question=3,
        id_of_post=3,
        page_url="example",
        question_text="Who will win?",
        options=["A", "B"],
        background_info="",
        resolution_criteria="",
        fine_print="",
        published_time=None,
        close_time=None,
        open_time=_open_time(),
        scheduled_resolution_time=_resolve_time(),
    )
    prompt = multiple_choice_prompt(question, "mc research")
    assert "Who will win?" in prompt
    block = parse_structured_block(prompt, "multiple_choice")
    assert isinstance(block, MultipleChoiceStructured)
    assert set(block.option_probs) == set(question.options)


def test_numeric_prompt_bounds_and_research():
    question = NumericQuestion(
        id_of_question=4,
        id_of_post=4,
        page_url="example",
        question_text="How many widgets?",
        background_info="",
        resolution_criteria="",
        fine_print="",
        published_time=None,
        close_time=None,
        open_time=_open_time(),
        scheduled_resolution_time=_resolve_time(),
        lower_bound=0,
        upper_bound=100,
        open_lower_bound=False,
        open_upper_bound=False,
        unit_of_measure="widgets",
        zero_point=None,
    )
    prompt = numeric_prompt(question, "num research", "lower", "upper")
    assert "widgets" in prompt
    assert "num research" in prompt


def test_numeric_prompt_percentile_block_round_trips_through_the_parser():
    question = NumericQuestion(
        id_of_question=5,
        id_of_post=5,
        page_url="example",
        question_text="Test numeric question",
        background_info="",
        resolution_criteria="",
        fine_print="",
        published_time=None,
        close_time=None,
        open_time=_open_time(),
        scheduled_resolution_time=_resolve_time(),
        lower_bound=0,
        upper_bound=100,
        open_lower_bound=False,
        open_upper_bound=False,
        unit_of_measure="",
        zero_point=None,
    )
    prompt = numeric_prompt(question, "research", "", "")

    block = parse_structured_block(prompt, "numeric")
    assert isinstance(block, NumericStructured)
    assert set(block.declared_percentiles or {}) == set(STANDARD_PERCENTILES)


# ---------- Numeric utils ---------------------------------------------------


def test_aggregate_numeric_mean_and_median():
    question = NumericQuestion(
        id_of_question=1,
        id_of_post=1,
        page_url="example",
        question_text="?",
        background_info="",
        resolution_criteria="",
        fine_print="",
        published_time=None,
        close_time=None,
        lower_bound=0,
        upper_bound=100,
        open_lower_bound=False,
        open_upper_bound=False,
        unit_of_measure="",
        zero_point=None,
    )
    # Interior anchors only: the distribution adds the 0% and 100% points itself.
    percentiles = [Percentile(value=v, percentile=p) for v, p in zip([10, 50, 90], [0.1, 0.5, 0.9], strict=True)]
    dist_a = NumericDistribution(declared_percentiles=percentiles, **question.model_dump())
    dist_b = NumericDistribution(declared_percentiles=percentiles, **question.model_dump())

    mean_result = aggregate_numeric([dist_a, dist_b], question, "mean")
    median_result = aggregate_numeric([dist_a, dist_b], question, "median")

    # Two identical members aggregate to their own interpolated CDF, so P50 is unchanged under either rule.
    mean_p50 = next(p for p in mean_result.declared_percentiles if p.value == 50)
    median_p50 = next(p for p in median_result.declared_percentiles if p.value == 50)

    assert mean_p50.percentile == pytest.approx(0.5)
    assert median_p50.percentile == pytest.approx(0.5)


def test_aggregate_binary_mean():
    assert aggregate_binary_mean([0.4, 0.6]) == 0.5


def test_bound_messages_include_the_question_bounds():
    q = NumericQuestion(
        id_of_question=5,
        id_of_post=5,
        page_url="example",
        question_text="?",
        background_info="",
        resolution_criteria="",
        fine_print="",
        published_time=None,
        close_time=None,
        lower_bound=0,
        upper_bound=10,
        open_lower_bound=True,
        open_upper_bound=False,
        unit_of_measure="",
        zero_point=None,
    )
    upper, lower = bound_messages(q)
    upper_bound, lower_bound = nominal_bounds(q)
    assert str(upper_bound) in upper
    assert str(lower_bound) in lower


def test_bound_messages_uses_nominal_bounds():
    q = NumericQuestion(
        id_of_question=6,
        id_of_post=6,
        page_url="example",
        question_text="?",
        background_info="",
        resolution_criteria="",
        fine_print="",
        published_time=None,
        close_time=None,
        lower_bound=0,
        upper_bound=100,
        open_lower_bound=False,
        open_upper_bound=False,
        unit_of_measure="",
        zero_point=None,
        nominal_lower_bound=5,
        nominal_upper_bound=42,
    )

    upper, lower = bound_messages(q)
    assert "42" in upper
    assert "5" in lower


def test_bound_messages_discrete_fallback():
    """Test that bound_messages derives nominal bounds for discrete questions when missing."""
    # Create a discrete question (cdf_size != 201) without nominal bounds
    q = NumericQuestion(
        id_of_question=7,
        id_of_post=7,
        page_url="example",
        question_text="Discrete question",
        background_info="",
        resolution_criteria="",
        fine_print="",
        published_time=None,
        close_time=None,
        lower_bound=-0.5,  # API bounds are typically off by 0.5 for discrete
        upper_bound=9.5,  # Representing 0-9 discrete values
        open_lower_bound=False,
        open_upper_bound=False,
        unit_of_measure="",
        zero_point=None,
        cdf_size=11,  # 10 discrete values + 1 = 11
    )

    upper, lower = bound_messages(q)
    # Half-step derivation: step 1.0, so the displayed bounds are 0.0 and 9.0.
    assert "9.0" in upper
    assert "0.0" in lower


class TestPmfBoundMessages:
    """The per-bin twin of ``bound_messages``: the same bounds, worded for the reserved keys instead of percentiles."""

    @staticmethod
    def _question(*, open_lower: bool, open_upper: bool, cdf_size: int = 11) -> NumericQuestion:
        return NumericQuestion(
            id_of_question=9,
            id_of_post=9,
            page_url="example",
            question_text="How many?",
            background_info="",
            resolution_criteria="",
            fine_print="",
            published_time=None,
            close_time=None,
            lower_bound=-0.5,
            upper_bound=9.5,
            open_lower_bound=open_lower,
            open_upper_bound=open_upper,
            unit_of_measure="",
            zero_point=None,
            cdf_size=cdf_size,
        )

    def test_the_displayed_bounds_are_the_ones_bound_messages_shows(self) -> None:
        """Same nominal-bound derivation, same ``(upper, lower)`` order, so the two prompts name one grid."""
        question = self._question(open_lower=False, open_upper=True)
        pmf_upper, pmf_lower = pmf_bound_messages(question)
        percentile_upper, percentile_lower = bound_messages(question)
        assert "9.0" in pmf_upper
        assert "9.0" in percentile_upper
        assert "0.0" in pmf_lower
        assert "0.0" in percentile_lower

    def test_a_date_question_reads_as_dates_on_the_adapter(self) -> None:
        upper, lower = pmf_bound_messages(as_epoch_question(load_preseason_date_question()))
        assert "2026-09-19" in upper
        assert "2026-09-08" in lower
        assert "1789776000" not in upper


def _numeric_bounds_q(
    *,
    lower_bound: float = 0.0,
    upper_bound: float = 100.0,
    cdf_size: int = PCHIP_CDF_POINTS,
) -> NumericQuestion:
    return NumericQuestion(
        id_of_question=20,
        id_of_post=20,
        page_url="example",
        question_text="?",
        background_info="",
        resolution_criteria="",
        fine_print="",
        published_time=None,
        close_time=None,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        open_lower_bound=True,
        open_upper_bound=True,
        unit_of_measure="",
        zero_point=None,
        cdf_size=cdf_size,
    )


def test_nominal_bounds_continuous_returns_raw_bounds():
    """Continuous open question with no nominal_* attrs → raw (upper, lower)."""
    q = _numeric_bounds_q(lower_bound=0.0, upper_bound=100.0)
    upper, lower = nominal_bounds(q)
    assert (upper, lower) == (100.0, 0.0)


def test_nominal_bounds_discrete_half_step_derivation():
    """Discrete question (cdf_size != PCHIP_CDF_POINTS, no nominal attrs) → half-step derived."""
    # Q38195-class: raw bounds [-0.5, 7.5], cdf_size 9 (0..7 = 8 values + 1) → step 1.0.
    q = _numeric_bounds_q(lower_bound=-0.5, upper_bound=7.5, cdf_size=9)
    upper, lower = nominal_bounds(q)
    assert (upper, lower) == (7.0, 0.0)


def test_nominal_bounds_cdf_size_equals_pchip_points_returns_raw():
    """When cdf_size == PCHIP_CDF_POINTS the half-step branch is skipped → raw bounds."""
    q = _numeric_bounds_q(lower_bound=-0.5, upper_bound=7.5, cdf_size=PCHIP_CDF_POINTS)
    upper, lower = nominal_bounds(q)
    assert (upper, lower) == (7.5, -0.5)


# ---------- Compact logger --------------------------------------------------


class DummyQuestion(MetaculusQuestion, ABC):
    pass


class DummyReport(ForecastReport):
    """A minimal valid ``ForecastReport`` for the compact logger: abstract methods stubbed, required fields filled."""

    question: MetaculusQuestion = DummyQuestion(
        id_of_question=99,
        id_of_post=99,
        page_url="dummy_url",
        question_text="?",
        background_info="",
        resolution_criteria="",
        fine_print="",
        published_time=None,
        close_time=None,
    )
    explanation: str = "# Dummy"
    prediction: list[str] = Field(default_factory=list)

    @classmethod
    def make_readable_prediction(cls, prediction: list[str]) -> str:
        return "N/A"

    @classmethod
    async def aggregate_predictions(cls: type, predictions: list, question: MetaculusQuestion) -> DummyReport:
        raise NotImplementedError()

    async def publish_report_to_metaculus(self, metaculus_client: MetaculusClient | None = None) -> None:
        """Matches the 0.2.92 base signature; this double never publishes, so the client is accepted and ignored."""
        raise NotImplementedError()


def test_compact_logger_no_exception(caplog: pytest.LogCaptureFixture) -> None:
    """Test that the compact logger runs without exceptions on a dummy report."""
    compact_log_report_summary([DummyReport()])  # should not raise


# ---------- Ensemble ramp trigger ----------------------------------------------


def _twelve_bin_closed_question() -> NumericQuestion:
    return NumericQuestion(
        id_of_question=912,
        id_of_post=912,
        page_url="https://competitions.mantic.com/questions/912/",
        question_text="How many?",
        background_info="",
        resolution_criteria="",
        fine_print="",
        published_time=None,
        close_time=None,
        lower_bound=-0.5,
        upper_bound=11.5,
        open_lower_bound=False,
        open_upper_bound=False,
        unit_of_measure="",
        zero_point=None,
        cdf_size=13,
    )


def _heights_with_one_step_at(deficient_step: float, question: NumericQuestion) -> np.ndarray:
    """Every in-range step exactly at the grid's min step except bin 5, which gets ``deficient_step``; the last bin takes the rest."""
    min_step, _ = grid_step_constraints(question.cdf_size)
    steps = np.full(question.cdf_size - 1, min_step)
    steps[5] = deficient_step
    steps[-1] = 1.0 - steps[:-1].sum()
    return np.concatenate(([0.0], np.cumsum(steps)))


def _ramp_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "Ensemble CDF ramp smoothing" in r.getMessage()]


class TestTheEnsembleRampFiresOnTheServersRoundedPmf:
    """The ramp is for steps the SERVER would reject, so it reads the PMF the way the server does: rounded to 9 decimals.

    A pointwise mean of members whose steps sit exactly at the min step carries one-ULP noise, and the
    unrounded comparison read that noise as a violation, adding a ramp of up to ``3 * min_step``
    across the whole grid (0.0023 of reshaped tail on a 12-bin grid; codex Wave C review, 2026-09-09).
    """

    def test_a_one_ulp_deficit_the_server_accepts_does_not_ramp(self, caplog: pytest.LogCaptureFixture) -> None:
        question = _twelve_bin_closed_question()
        min_step, _ = grid_step_constraints(question.cdf_size)
        heights = _heights_with_one_step_at(np.nextafter(min_step, 0.0), question)
        member = distribution_from_heights(heights, question)

        with caplog.at_level("WARNING", logger="metaculus_bot.numeric.utils"):
            pooled = cdf_heights(aggregate_numeric([member, member, member], question, "mean"))

        assert _ramp_lines(caplog) == []
        assert pooled == pytest.approx(heights, abs=1e-12)
        assert_server_accepts_cdf(pooled, cdf_size=question.cdf_size, open_lower=False, open_upper=False)

    def test_a_deficit_the_server_would_reject_still_ramps(self, caplog: pytest.LogCaptureFixture) -> None:
        question = _twelve_bin_closed_question()
        min_step, _ = grid_step_constraints(question.cdf_size)
        heights = _heights_with_one_step_at(min_step - 1e-6, question)
        member = distribution_from_heights(heights, question)

        with caplog.at_level("WARNING", logger="metaculus_bot.numeric.utils"):
            pooled = cdf_heights(aggregate_numeric([member, member, member], question, "mean"))

        assert len(_ramp_lines(caplog)) == 1
        assert_server_accepts_cdf(pooled, cdf_size=question.cdf_size, open_lower=False, open_upper=False)
