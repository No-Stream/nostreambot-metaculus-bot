"""High-cardinality multiple-choice ballots through the bot's own clamp and forecasting-tools' validator.

A ballot with one dominant option and many near-floor ones is where forecasting-tools'
``PredictedOptionList`` used to raise at publish time (0.2.92 clamped to 0.01 itself and refused a
move of more than 0.05). Since 0.3.x its floor is 0.001, and these tests check that every such shape
publishes with OUR ``[MC_PROB_MIN, MC_PROB_MAX]`` bounds.
"""

from __future__ import annotations

import asyncio
import json
from typing import ClassVar
from unittest.mock import MagicMock

import pytest
from forecasting_tools.data_models.multiple_choice_report import (
    PredictedOption,
    PredictedOptionList,
)

from metaculus_bot.aggregation_strategies import AggregationStrategy, combine_multiple_choice_predictions
from metaculus_bot.constants import MC_PROB_MAX, MC_PROB_MIN
from metaculus_bot.mc_processing import build_mc_prediction, clamp_and_renormalize_probs
from metaculus_bot.numeric.utils import clamp_and_renormalize_mc
from metaculus_bot.simple_types import OptionProbability
from metaculus_bot.value_extraction import extract_mc

# A 7-option ballot: one dominant option plus six near-floor options. ">=6
# options" is the cardinality the seam calls out. The near-floor share (0.006)
# sits BELOW the MC_PROB_MIN=0.01 floor, so the pre-construction clamp
# floors it to MC_PROB_MIN -- the drift-free repair keeps the floored siblings at
# exactly 0.01 even under the dominant option's renormalization pull.
_DOMINANT = "Alpha"
_NEAR_FLOOR = ["Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf"]
_OPTIONS = [_DOMINANT, *_NEAR_FLOOR]


def _block_rationale(option_probs: dict[str, float]) -> str:
    """A forecaster rationale whose LAST content is a schema-valid MC STRUCTURED FORECAST block.

    Built so ``extract_mc`` resolves on rung 1 (deterministic block parse) with
    zero parser-LLM calls: the block keys map case-insensitively onto ``_OPTIONS``
    and ``option_probs`` sums to 1.0, so ``parse_structured_block`` ->
    ``_make_mc_from_block`` -> ``_validate_mc`` all pass without touching the
    network. This mirrors how production forecasts arrive (a fenced ```json block
    appended to the rationale).
    """
    payload = {"question_type": "multiple_choice", "option_probs": option_probs}
    return "Free-text reasoning about the options.\n\n```json\n" + json.dumps(payload) + "\n```\n"


def _near_floor_ballot(floor_share: float) -> dict[str, float]:
    """Ballot with each near-floor option at ``floor_share``; the dominant option takes the remainder.

    By construction the probabilities sum to exactly 1.0, so the block parser's
    renormalize-to-1.0 step is an identity and the near-floor magnitudes reach
    the clamp untouched.
    """
    dominant = 1.0 - floor_share * len(_NEAR_FLOOR)
    return {_DOMINANT: dominant, **dict.fromkeys(_NEAR_FLOOR, floor_share)}


class TestHighCardinalityMcSurvivesRealPipeline:
    """INVARIANT PIN: a >=6-option near-floor ballot survives extract -> clamp -> aggregate, bounded.

    The whole prod path yields a valid ``PredictedOptionList`` whose every option
    respects OUR ``[MC_PROB_MIN, MC_PROB_MAX]`` bounds, so no raw/unclamped list
    escapes to publish.

    The near-floor share is 0.006, BELOW ``MC_PROB_MIN``
    (0.01), so the clamp floors those options exactly to ``MC_PROB_MIN``. The
    drift-free repair in ``clamp_and_renormalize_probs`` is what guarantees they
    stay at 0.01 rather than dividing back under it when the dominant option keeps
    the post-clamp total above 1 — the exact renormalize-below-floor drift this
    pipeline used to have.
    """

    @pytest.fixture
    def parser_llm(self) -> MagicMock:
        # Rung 1 (block) must satisfy every extraction with zero parser calls. If
        # the ladder ever fell through to the LLM rung, parse_structured would
        # invoke this and the side_effect would surface it -- but the load-bearing
        # proof is the ``outcome.rung == "block"`` assertion below.
        llm = MagicMock()
        llm.invoke.side_effect = AssertionError("parser LLM must not be called; the block rung must win")
        return llm

    def _extract_and_clamp(self, option_probs: dict[str, float], parser_llm: MagicMock) -> PredictedOptionList:
        """Run the per-model prod path: extract_mc (block rung) -> clamp_and_renormalize_mc."""
        outcome = asyncio.run(
            extract_mc(
                _block_rationale(option_probs),
                list(_OPTIONS),
                parser_llm,
                question_id=4242,
                model_name="pin-model",
            )
        )
        assert outcome.rung == "block", f"expected the deterministic block rung, got {outcome.rung!r}"
        assert outcome.block_present is True
        return clamp_and_renormalize_mc(outcome.value.option_list)

    def test_per_model_extract_and_clamp_is_bounded(self, parser_llm: MagicMock) -> None:
        """One model's extract+clamp keeps all options in [MC_PROB_MIN, MC_PROB_MAX] for the near-floor ballot."""
        pol = self._extract_and_clamp(_near_floor_ballot(0.006), parser_llm)

        assert {o.option_name for o in pol.predicted_options} == set(_OPTIONS)
        assert sum(o.probability for o in pol.predicted_options) == pytest.approx(1.0)
        for option in pol.predicted_options:
            assert MC_PROB_MIN <= option.probability <= MC_PROB_MAX, (
                f"option {option.option_name!r} probability {option.probability} outside [{MC_PROB_MIN}, {MC_PROB_MAX}]"
            )

        # Non-vacuity: the near-floor options were sub-0.01 on input (0.006) and are
        # floored exactly to MC_PROB_MIN (0.01) -- so the clamp bites, the seam is
        # exercised, not dodged by accidentally comfortable probabilities.
        near_floor_probs = [o.probability for o in pol.predicted_options if o.option_name in _NEAR_FLOOR]
        assert near_floor_probs, "expected the near-floor options to be present"
        assert all(p == pytest.approx(MC_PROB_MIN) for p in near_floor_probs), (
            f"sub-0.01 near-floor options must floor to MC_PROB_MIN (0.01); got {near_floor_probs}"
        )

    def test_full_path_extract_clamp_median_is_bounded(self, parser_llm: MagicMock) -> None:
        """Full prod MC path across three models: extract -> per-model clamp -> MEDIAN combine, all bounded."""
        per_model = [self._extract_and_clamp(_near_floor_ballot(share), parser_llm) for share in (0.006, 0.007, 0.005)]

        aggregated = combine_multiple_choice_predictions(per_model, AggregationStrategy.MEDIAN)

        assert {o.option_name for o in aggregated.predicted_options} == set(_OPTIONS)
        assert sum(o.probability for o in aggregated.predicted_options) == pytest.approx(1.0)
        for option in aggregated.predicted_options:
            assert MC_PROB_MIN <= option.probability <= MC_PROB_MAX, (
                f"aggregated option {option.option_name!r} probability {option.probability} outside "
                f"[{MC_PROB_MIN}, {MC_PROB_MAX}]"
            )

        dominant_prob = next(o.probability for o in aggregated.predicted_options if o.option_name == _DOMINANT)
        near_floor_probs = [o.probability for o in aggregated.predicted_options if o.option_name in _NEAR_FLOOR]
        # Still a dominant-plus-near-floor shape, not smeared into a uniform.
        assert dominant_prob > 0.9, f"dominant option should remain dominant after MEDIAN combine; got {dominant_prob}"
        assert all(p == pytest.approx(MC_PROB_MIN) for p in near_floor_probs), (
            f"aggregated sub-0.01 near-floor options must floor to MC_PROB_MIN (0.01); got {near_floor_probs}"
        )


class TestSubFloorBallotIsClampedBeforeConstruction:
    """A dominant option beside eight 0.002 options publishes at our floor, not at the validator's 0.001."""

    _DOMINANT = 0.984
    _SUB_FLOOR = 0.002
    # 8 near-floor options -> the >=6-option raise regime
    _NEAR_FLOOR_NAMES: ClassVar[list[str]] = [f"opt{i}" for i in range(8)]

    def test_pipeline_clamps_sub_floor_shape_before_construction(self) -> None:
        """build_mc_prediction clamps the same shape BEFORE construction, so it lands in bounds without raising."""
        options = ["Dominant", *self._NEAR_FLOOR_NAMES]
        raw = [
            OptionProbability(option_name="Dominant", probability=self._DOMINANT),
            *[OptionProbability(option_name=name, probability=self._SUB_FLOOR) for name in self._NEAR_FLOOR_NAMES],
        ]

        pol = build_mc_prediction(raw, options)  # must not raise

        assert {o.option_name for o in pol.predicted_options} == set(options)
        assert sum(o.probability for o in pol.predicted_options) == pytest.approx(1.0)
        for option in pol.predicted_options:
            assert MC_PROB_MIN <= option.probability <= MC_PROB_MAX, (
                f"option {option.option_name!r} probability {option.probability} outside [{MC_PROB_MIN}, {MC_PROB_MAX}]"
            )
        # The eight sub-floor options are floored to MC_PROB_MIN; the dominant stays dominant.
        near_floor_probs = [o.probability for o in pol.predicted_options if o.option_name in self._NEAR_FLOOR_NAMES]
        assert all(p == pytest.approx(MC_PROB_MIN) for p in near_floor_probs), (
            f"sub-floor options must floor to MC_PROB_MIN (0.01); got {near_floor_probs}"
        )
        dominant_prob = next(o.probability for o in pol.predicted_options if o.option_name == "Dominant")
        assert dominant_prob > 0.9, f"dominant option should stay dominant; got {dominant_prob}"


class TestFloorFeasibilityBoundary:
    """Pin where ``clamp_and_renormalize_probs``'s in-bounds guarantee actually stops.

    Both its docstring and ``clamp_and_renormalize_mc``'s used to promise in-bounds sum-1
    output unconditionally. That is arithmetically impossible past ``n * MC_PROB_MIN >=
    1.0``: 101 options each at least 0.01 already exceed 1. These pin the real contract so
    a future reader trusts the boundary rather than the old blanket claim, and so a change
    to MC_PROB_MIN or to the degenerate branch surfaces here.

    None of this is reachable on today's Metaculus ballots (option counts are far below
    100); it is documented because the docstrings are what a caller reads.
    """

    def test_guarantee_holds_at_the_feasibility_limit(self) -> None:
        # n=100 at a 0.01 floor is exactly feasible (100 * 0.01 == 1.0 is the degenerate
        # branch's trigger, but a uniform ballot lands exactly ON the floor), so the
        # boundary for uniform input is n > 100, not n >= 100.
        out = clamp_and_renormalize_probs([1 / 100] * 100)
        assert sum(out) == pytest.approx(1.0)
        for probability in out:
            assert MC_PROB_MIN <= probability <= MC_PROB_MAX

    def test_beyond_the_limit_returns_sub_floor_values_by_necessity(self) -> None:
        # 200 uniform options: no in-bounds sum-1 solution exists, so the honest output is
        # sub-floor rather than a sum that isn't 1. Pin the value so the contract is
        # concrete.
        out = clamp_and_renormalize_probs([1 / 200] * 200)
        assert sum(out) == pytest.approx(1.0)
        assert all(probability == pytest.approx(0.005) for probability in out)
        assert min(out) < MC_PROB_MIN, "past the feasibility limit the floor cannot be honored"

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param([1 / 200] * 200, id="200-options-uniform"),
            pytest.param([0.9] + [0.1 / 199] * 199, id="200-options-one-dominant"),
            pytest.param([0.5, 0.3] + [0.2 / 118] * 118, id="120-options-two-dominant"),
        ],
    )
    def test_ballots_past_the_limit_still_construct(self, raw: list[float]) -> None:
        """Sub-floor output is not a publish-time failure: forecasting-tools leaves it as we send it."""
        out = clamp_and_renormalize_probs(raw)
        pol = PredictedOptionList(
            predicted_options=[PredictedOption(option_name=f"o{i}", probability=p) for i, p in enumerate(out)]
        )
        assert [option.probability for option in pol.predicted_options] == pytest.approx(out)
