import re
from datetime import UTC, datetime
from typing import Any

import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion

from metaculus_bot.backtest.live.rigor.prompt import build_rigor_system_prompt
from metaculus_bot.backtest.live.rigor.protocol import RigorProtocol
from metaculus_bot.numeric.config import STANDARD_PERCENTILES
from metaculus_bot.numeric.pmf_grid import pmf_grid
from metaculus_bot.prompts import _percentile_label
from metaculus_bot.research.agentic.driver_prompt import SupportedQuestion
from metaculus_bot.research.agentic.loop import run_agentic_loop
from tests.agentic_fakes import FakeLlm, loop_config, response, tool_call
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
            (make_real_numeric_question(open_lower_bound=True, open_upper_bound=True), "numeric"),
            (make_real_numeric_question(open_lower_bound=False, open_upper_bound=False), "numeric"),
            (_count_question(metaculus_url(700)), "numeric"),
            (
                make_real_date_question(open_lower_bound=True, open_upper_bound=True).model_copy(
                    update={"page_url": metaculus_url(4001)}
                ),
                "date",
            ),
            (
                make_real_date_question(open_lower_bound=False, open_upper_bound=False).model_copy(
                    update={"page_url": metaculus_url(4001)}
                ),
                "date",
            ),
            (_count_question(), "pmf"),
        ],
        ids=[
            "binary",
            "multiple-choice",
            "numeric-open",
            "numeric-closed",
            "discrete",
            "date-open",
            "date-closed",
            "per-bin",
        ],
    )
    async def test_plan_forecast_round_trip(self, question: SupportedQuestion, kind: str) -> None:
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

        for protocol, tool, payload in (
            (
                RigorProtocol(),
                "set_research_plan",
                {"gaps": [{"id": "gap", "question": "What?"}], "dry_run_forecast": forecast},
            ),
            (None, "private_forecast", forecast),
        ):
            llm = FakeLlm(
                [response(tool_calls=[tool_call("prior", tool, payload)]), response("done"), response("stop")]
            )
            result = await run_agentic_loop("system", "brief", [], loop_config(), llm_call=llm, protocol=protocol)
            assert result.telemetry.pre_forecast == "recorded"
            assert result.pre_research_forecast == forecast
            if result.continuation_context:
                await result.continuation_context.cleanup()
