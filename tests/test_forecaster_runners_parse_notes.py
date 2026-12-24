"""Tests for formatting numeric extraction notes from runtime question inputs."""

from __future__ import annotations

from unittest.mock import MagicMock

from forecasting_tools import NumericQuestion

from metaculus_bot.forecaster_runners import build_parse_notes


def _numeric_question(
    *,
    lower: float,
    upper: float,
    open_lower: bool,
    open_upper: bool,
    unit: str = "USD",
) -> NumericQuestion:
    q = MagicMock(spec=NumericQuestion)
    q.lower_bound = lower
    q.upper_bound = upper
    q.open_lower_bound = open_lower
    q.open_upper_bound = open_upper
    q.unit_of_measure = unit
    return q


class TestBuildParseNotes:
    def test_bound_openness_changes_the_parser_notes(self):
        closed = build_parse_notes(
            _numeric_question(lower=75_000_000, upper=150_000_000, open_lower=False, open_upper=False)
        )
        for open_lower, open_upper in ((True, False), (False, True), (True, True)):
            notes = build_parse_notes(
                _numeric_question(
                    lower=75_000_000,
                    upper=150_000_000,
                    open_lower=open_lower,
                    open_upper=open_upper,
                )
            )
            assert notes != closed

    def test_parse_notes_includes_unit_and_conversion(self):
        """Question-provided units and bounds reach the extraction formatter."""
        for open_lower, open_upper in [(False, False), (True, False), (False, True), (True, True)]:
            q = _numeric_question(
                lower=75_000_000,
                upper=150_000_000,
                open_lower=open_lower,
                open_upper=open_upper,
                unit="widgets",
            )
            notes = build_parse_notes(q)

            assert all(value in notes for value in ("widgets", str(q.lower_bound), str(q.upper_bound)))
