"""Log diagnostic information for numeric prediction processing."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from itertools import pairwise

from forecasting_tools import NumericDistribution
from forecasting_tools.data_models.numeric_report import Percentile
from forecasting_tools.data_models.questions import NumericQuestion

from metaculus_bot.numeric.config import MAX_CDF_PROB_STEP, OPEN_BOUND_PILING_THRESHOLD, grid_step_constraints

logger = logging.getLogger(__name__)


def log_cdf_diagnostics_on_error(prediction: NumericDistribution, question: NumericQuestion, error: Exception) -> None:
    """Log rich diagnostics when CDF construction fails."""
    declared = prediction.declared_percentiles
    bounds = {
        "lower_bound": question.lower_bound,
        "upper_bound": question.upper_bound,
        "open_lower_bound": question.open_lower_bound,
        "open_upper_bound": question.open_upper_bound,
        "zero_point": question.zero_point,
        "cdf_size": question.cdf_size,
    }
    vals = [float(p.value) for p in declared]
    prcs = [float(p.percentile) for p in declared]
    deltas_val = [b - a for a, b in pairwise(vals)]
    deltas_pct = [b - a for a, b in pairwise(prcs)]

    logger.error(
        "Numeric CDF spacing assertion for Q %s | URL %s | error=%s\n"
        "Bounds=%s\n"
        "Declared percentiles (p%% -> v): %s\n"
        "Value deltas: %s | Percentile deltas: %s",
        question.id_of_question,
        question.page_url,
        error,
        bounds,
        [(p, v) for p, v in zip(prcs, vals, strict=True)],
        deltas_val,
        deltas_pct,
    )


def validate_cdf_construction(prediction: NumericDistribution, question: NumericQuestion) -> None:
    """Validate CDF construction for non-PCHIP distributions."""
    # Skip CDF validation for PCHIP distributions since they enforce constraints internally.
    # PchipNumericDistribution is defined locally in pchip_processing.py and can't be imported,
    # so we check for the distinguishing attribute directly.
    if getattr(prediction, "_pchip_cdf_values", None) is not None:
        logger.debug(f"Question {question.id_of_question}: Skipping CDF validation for PCHIP distribution")
        return

    try:
        # Force CDF construction to surface any issues
        _ = prediction.get_cdf()
    except (AssertionError, ValueError, ZeroDivisionError) as e:
        # 0.2.92's get_cdf() validators raise ValueError (0.2.54 raised AssertionError
        # from an inline min-spacing assert); catch both so a degenerate CDF is logged
        # and re-raised to drop the question rather than escaping unlogged.
        log_cdf_diagnostics_on_error(prediction, question, e)
        raise


def log_final_prediction(prediction: NumericDistribution, question: NumericQuestion) -> None:
    """Log the final prediction for debugging purposes."""
    logger.info(f"Forecasted URL {question.page_url} as {prediction.declared_percentiles}")


def log_open_bound_piling_diagnostics(
    prediction: NumericDistribution,
    question: NumericQuestion,
    model_name: str,
    declared_percentiles: Sequence[Percentile],
    *,
    threshold: float = OPEN_BOUND_PILING_THRESHOLD,
) -> None:
    """WARN when probability mass piles onto the terminal bin of an OPEN bound.

    On an open bound, the displayed edge is not a hard cap: mass beyond it is expressed
    by placing percentiles past the edge. When a model instead crams the terminal bin and
    keeps every declared percentile inside the range, it is treating the open edge as a
    hard limit — the prompt-contradiction bug this detector surfaces.

    ``declared_percentiles`` must be the MODEL-DECLARED (sanitized, pre-CDF-build) values,
    not ``prediction.declared_percentiles``: on discrete questions the resample in
    ``build_numeric_distribution`` overwrites that field with a grid on
    ``[lower_bound, upper_bound]``, pinning the max declared value at exactly the raw
    bound and false-firing on models that correctly placed percentiles above the ceiling.
    Terminal-bin mass is still read from the built ``prediction.cdf``.

    ``threshold`` is calibrated against the 201-point grid, where one bin may hold up to
    ``MAX_CDF_PROB_STEP``. On a finer grid the platform's per-bin cap is lower (0.0889 at
    451 points, 0.02 at 2,001) and the max-step repair clips a crammed terminal bin down
    to it, so a fixed 0.10 could never fire there; the trigger scales with the cap
    instead, and stays at ``threshold`` on the 201-point and every coarser grid.

    Diagnostics only: never raises, never mutates the prediction.
    """
    if not question.open_upper_bound and not question.open_lower_bound:
        return

    cdf = prediction.cdf
    if not cdf or len(cdf) < 2 or not declared_percentiles:
        return

    _, grid_max_step = grid_step_constraints(len(cdf))
    threshold = threshold * min(1.0, grid_max_step / MAX_CDF_PROB_STEP)
    declared_values = [p.value for p in declared_percentiles]

    def _warn(bound: str, bin_mass: float, declared_edge: float, bound_value: float) -> None:
        logger.warning(
            "OPEN_BOUND_PILING: question=%s model=%s bound=%s bin_mass=%.3f declared_edge=%.6g bound_value=%.6g",
            question.id_of_question,
            model_name,
            bound,
            bin_mass,
            declared_edge,
            bound_value,
        )

    if question.open_upper_bound:
        top_bin_mass = cdf[-1].percentile - cdf[-2].percentile
        max_declared = max(declared_values)
        if top_bin_mass >= threshold and max_declared <= question.upper_bound:
            _warn("upper", top_bin_mass, max_declared, question.upper_bound)

    if question.open_lower_bound:
        bottom_bin_mass = cdf[1].percentile - cdf[0].percentile
        min_declared = min(declared_values)
        if bottom_bin_mass >= threshold and min_declared >= question.lower_bound:
            _warn("lower", bottom_bin_mass, min_declared, question.lower_bound)


def log_pchip_fallback(question: NumericQuestion, error: Exception) -> None:
    """Log when PCHIP CDF construction fails and fallback is used."""
    logger.warning(
        f"Question {question.id_of_question}: PCHIP CDF construction failed ({error!s}), "
        "falling back to forecasting-tools default"
    )
