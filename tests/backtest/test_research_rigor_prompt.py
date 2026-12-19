import re
from datetime import UTC, datetime
from typing import Any

import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion

from metaculus_bot.backtest.live.rigor import schemas
from metaculus_bot.backtest.live.rigor.prompt import build_rigor_system_prompt
from metaculus_bot.numeric.config import STANDARD_PERCENTILES
from metaculus_bot.numeric.pmf_grid import pmf_grid
from metaculus_bot.prompts import _percentile_label
from metaculus_bot.research.agentic.driver_prompt import SupportedQuestion, build_user_brief
from metaculus_bot.research.agentic.protocol import _summarize_dry_run
from tests.pipeline_test_helpers import (
    make_count_question,
    make_real_binary_question,
    make_real_date_question,
    make_real_mc_question,
    make_real_numeric_question,
    metaculus_url,
)


class TestBuildRigorSystemPrompt:
    @pytest.fixture
    def prompt(self) -> str:
        return build_rigor_system_prompt("2026-12-19")

    def test_contains_the_date(self, prompt: str) -> None:
        assert "2026-12-19" in prompt

    def test_has_no_unfilled_placeholders(self, prompt: str) -> None:
        assert re.search(r"\{\w*\}", prompt) is None

    def test_names_every_internal_tool(self, prompt: str) -> None:
        missing = [name for name in schemas.INTERNAL_TOOL_NAMES if name not in prompt]
        assert missing == []


def _count_question(page_url: str | None = None):
    return make_count_question(12, page_url=page_url).model_copy(
        update={
            "open_time": datetime(2026, 1, 1, tzinfo=UTC),
            "scheduled_resolution_time": datetime(2026, 12, 31, tzinfo=UTC),
        }
    )


class TestRigorDryRun:
    @pytest.mark.parametrize(
        ("question", "kind"),
        [
            (make_real_binary_question(), "binary"),
            (make_real_mc_question(), "multiple_choice"),
            (make_real_numeric_question(open_lower_bound=True), "numeric"),
            (_count_question(metaculus_url(700)), "numeric"),
            (make_real_date_question().model_copy(update={"page_url": metaculus_url(4001)}), "date"),
            (_count_question(), "pmf"),
        ],
        ids=["binary", "multiple-choice", "numeric", "discrete", "date", "per-bin"],
    )
    def test_plan_forecast_round_trip(self, question: SupportedQuestion, kind: str) -> None:
        prompt = build_rigor_system_prompt("2026-12-19")
        brief = build_user_brief(question, "research")
        plan = next(
            tool["function"]
            for tool in schemas.internal_tool_schemas()
            if tool["function"]["name"] == "set_research_plan"
        )
        fields = plan["parameters"]["properties"]
        forecast_fields = [name for name, spec in fields.items() if spec["type"] == "object" and name in prompt]
        assert forecast_fields == ["dry_run_forecast"]

        forecast: dict[str, Any] = {"question_type": kind}
        if isinstance(question, BinaryQuestion):
            forecast["posterior_prob"] = 0.4
        elif isinstance(question, MultipleChoiceQuestion):
            forecast["option_probs"] = dict.fromkeys(question.options, 1 / len(question.options))
        elif isinstance(question, NumericQuestion) and kind == "pmf":
            keys = pmf_grid(question).keys
            forecast["bin_probs"] = dict.fromkeys(keys, 1 / len(keys))
        else:
            forecast["declared_percentiles"] = {
                _percentile_label(p): f"2026-09-{8 + int(11 * p):02d}" if kind == "date" else 10 * p
                for p in STANDARD_PERCENTILES
            }
            if question.open_lower_bound:
                forecast["prob_below_lower_bound"] = 0.001
            if question.open_upper_bound:
                forecast["prob_above_upper_bound"] = 0.002

        assert f"question_type={kind}" in brief
        for field, value in forecast.items():
            assert field in brief
            if isinstance(value, dict):
                assert all(key in brief for key in value)
        parsed = _summarize_dry_run(forecast)
        assert parsed is not None
        assert parsed["qtype"] == kind
