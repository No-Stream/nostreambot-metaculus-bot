from unittest.mock import AsyncMock

import pytest
from forecasting_tools import GeneralLlm

from metaculus_bot.constants import PREDICTION_MARKETS_ENABLED_ENV
from metaculus_bot.prompts import targeted_search_prompt, web_research_prompt
from metaculus_bot.research import orchestrator as orchestrator_module
from metaculus_bot.research import prediction_market
from metaculus_bot.research.market_retrieval.types import MarketSnapshot
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from tests.pipeline_test_helpers import make_real_binary_question


def test_research_prompts_render_caller_inputs() -> None:
    question = "QUESTION_INPUT_7ac91"
    criteria = "CRITERIA_INPUT_b321e"
    fine_print = "FINE_PRINT_INPUT_8d40a"
    crux = "CRUX_INPUT_a219b"

    web_prompt = web_research_prompt(
        question,
        resolution_criteria=criteria,
        fine_print=fine_print,
        is_benchmarking=True,
    )
    targeted_prompt = targeted_search_prompt(crux, question, is_benchmarking=True)

    assert all(value in web_prompt for value in (question, criteria, fine_print))
    assert question in targeted_prompt
    assert crux in targeted_prompt


def test_benchmarking_changes_both_research_prompts() -> None:
    question = "Will the agency publish at least one report during 2027?"
    crux = "Whether the agency's budget was approved"
    live = web_research_prompt(question, resolution_criteria="Any report counts.", fine_print="")
    replay = web_research_prompt(
        question, resolution_criteria="Any report counts.", fine_print="", is_benchmarking=True
    )

    assert replay != live
    assert targeted_search_prompt(crux, question, is_benchmarking=True) != targeted_search_prompt(crux, question)


@pytest.mark.asyncio
async def test_benchmark_market_data_does_not_reach_forecaster_research(monkeypatch: pytest.MonkeyPatch) -> None:
    benchmark_market_odds = "MARKET_ODDS_INPUT_63d0f"
    fetch_snapshot = AsyncMock(return_value=MarketSnapshot())
    monkeypatch.setattr(orchestrator_module, "env_flag_enabled", lambda name: name == PREDICTION_MARKETS_ENABLED_ENV)
    monkeypatch.setattr(prediction_market, "fetch_market_snapshot", fetch_snapshot)
    monkeypatch.setattr(
        prediction_market, "format_snapshot_for_research", lambda *_args, **_kwargs: benchmark_market_odds
    )

    async def _empty_primary(_question) -> str:
        return ""

    orchestrator = ResearchOrchestrator(
        default_llm=GeneralLlm(model="test-default"),
        summarizer_llm=GeneralLlm(model="test-summarizer"),
        custom_provider=_empty_primary,
        is_benchmarking=True,
    )

    research = await orchestrator.run_research(make_real_binary_question())

    assert benchmark_market_odds not in research
    fetch_snapshot.assert_not_awaited()
