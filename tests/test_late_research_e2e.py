"""Research that Opus does during its forecast turn, run through the whole offline pipeline.

Real providers, research loop, tools, prompts, parsing and aggregation, on the network and model fakes
of ``test_offline_e2e_forecast``. Each test scripts only what Opus does after its research report.
"""

from __future__ import annotations

import asyncio
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock

import litellm
import pytest
from forecasting_tools import BinaryQuestion
from forecasting_tools.ai_models import general_llm as ft_general_llm
from forecasting_tools.data_models.binary_report import BinaryReport
from PIL import Image

from metaculus_bot import forecaster
from metaculus_bot.forecaster import TemplateForecaster
from metaculus_bot.llm_configs import FORECASTER_LLMS, MANTIC_FALLBACK_FORECASTER, OPUS_FORECASTER, forecaster_role
from metaculus_bot.prompts import (
    _MARKET_READING_RULES,
    MARKET_SNAPSHOT_SECTION_HEADER,
    TS_ANCHOR_SECTION_HEADER,
    _ts_anchor_evidence_clause,
)
from metaculus_bot.research.agentic import llm as agentic_llm
from metaculus_bot.research.fetch_ladder import guard
from tests.pipeline_test_helpers import on_mantic
from tests.test_offline_e2e_forecast import (
    _CANNED_NUMERIC,
    _binary_question,
    _FakeHttpResponse,
    _FakeHttpSession,
    _install_env,
    _install_llm_router,
    _install_provider_stubs,
    _make_bot,
    _messages_text,
    _numeric_question,
)

LATE_URL = "https://data.example.gov/benchmark-revision"
CHART_URL = "https://data.example.gov/chart.png"
STALLED_URL = "https://stalled.example.com/page"  # another host, because fetches to one host queue
LATE_FACT = "The annual benchmark revision raised the April rate to 4.7 percent"
OPUS_REASONING = "Opus thinks the revision settles it."
OPUS_FORECAST = 0.0731
SIMULATED = "simulated median 6.283"
PRIVATE_PLOT = "my_forecast.png"
PLOT_FORECAST = f"from PIL import Image\nImage.new('RGB', (40, 30), 'blue').save({PRIVATE_PLOT!r})"
PEERS = [llm.model for llm in FORECASTER_LLMS if llm.model != OPUS_FORECASTER.model]


class _StalledResponse(_FakeHttpResponse):
    async def __aenter__(self) -> _FakeHttpResponse:
        await asyncio.Event().wait()
        return self


class _LateSourceSession(_FakeHttpSession):
    def get(self, url: str, **kwargs: Any) -> _FakeHttpResponse:
        default = super().get(url, **kwargs)
        if url == LATE_URL:
            page = f"<html><body><article><h1>Benchmark revision</h1><p>{LATE_FACT}. {'Tables follow. ' * 60}</p></article></body></html>"
            return _FakeHttpResponse(200, body=page.encode(), content_type="text/html; charset=utf-8")
        if url == CHART_URL:
            png = io.BytesIO()
            Image.new("RGB", (40, 30), "red").save(png, format="PNG")
            return _FakeHttpResponse(200, body=png.getvalue(), content_type="image/png")
        return _StalledResponse() if url == STALLED_URL else default


def call(name: str, **arguments: Any) -> dict[str, Any]:
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {"id": f"late-{name}-{abs(hash(function['arguments']))}", "type": "function", "function": function}


def forecast(probability: float) -> str:
    return f'{OPUS_REASONING}\n```json\n{{"question_type": "binary", "posterior_prob": {probability}}}\n```'


@dataclass
class Pipeline:
    """What each model was sent, and what Opus says on each turn of its forecast."""

    opus_script: list[Any] = field(default_factory=list)
    opus_requests: list[list[dict[str, Any]]] = field(default_factory=list)
    forecast_requests: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    publish: AsyncMock = field(default_factory=AsyncMock)

    def prompt(self, model: str) -> str:
        return _messages_text({"messages": self.forecast_requests[model]})

    async def run(self, bot: TemplateForecaster, question: Any = None) -> Any:
        bot.publish_reports_to_metaculus = True
        (report,) = await bot.forecast_questions([question or _binary_question()])
        self.publish.assert_awaited_once()
        return report


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> Pipeline:
    _install_env(monkeypatch)
    _install_llm_router(monkeypatch)
    _install_provider_stubs(monkeypatch)
    monkeypatch.setattr(guard, "_get_session", _LateSourceSession)
    state = Pipeline()
    monkeypatch.setattr(BinaryReport, "publish_report_to_metaculus", state.publish)
    research_completion = agentic_llm.acompletion
    single_call_completion = ft_general_llm.acompletion

    async def opus(**kwargs: Any) -> Any:
        if agentic_llm.call_role.get() != forecaster_role(OPUS_FORECASTER.model):
            return await research_completion(**kwargs)
        state.opus_requests.append(kwargs["messages"])
        turn = state.opus_script[min(len(state.opus_requests), len(state.opus_script)) - 1]
        if isinstance(turn, Exception):
            raise turn
        text, *calls = turn if isinstance(turn, tuple) else (turn,)
        extra = {"mock_tool_calls": calls} if calls else {}
        return await litellm.acompletion(**kwargs, mock_response=text, **extra)

    async def single_call(**kwargs: Any) -> Any:
        if "STRUCTURED FORECAST" in _messages_text(kwargs):
            state.forecast_requests[kwargs["model"]] = kwargs["messages"]
        return await single_call_completion(**kwargs)

    monkeypatch.setattr(agentic_llm, "acompletion", opus)
    monkeypatch.setattr(ft_general_llm, "acompletion", single_call)
    return state


def _leave_budget(monkeypatch: pytest.MonkeyPatch, bot: TemplateForecaster, seconds: float) -> None:
    """Pretend that research used the question's whole time budget except the last ``seconds``."""
    research = bot.run_research_with_loop

    async def slow_research(question: Any, time_budget: Any = None) -> Any:
        result = await research(question, time_budget=time_budget)
        object.__setattr__(time_budget, "started_at", time.monotonic() - time_budget.total_s + seconds)
        return result

    monkeypatch.setattr(bot, "run_research_with_loop", slow_research)


@pytest.mark.asyncio
@pytest.mark.e2e
class TestLateResearch:
    async def test_late_sources_reach_every_forecaster_but_opus_stays_private(self, pipeline: Pipeline) -> None:
        pipeline.opus_script = [
            (
                f"{OPUS_REASONING} My forecast is {OPUS_FORECAST}, but I want to check one page.",
                call("fetch", url=LATE_URL),
                call("view_image", images=[{"url": CHART_URL}, {"url": CHART_URL}]),
                call("run_python", code=f"print({SIMULATED!r})\n{PLOT_FORECAST}"),
            ),
            ("", call("view_image", images=[{"url": PRIVATE_PLOT}])),
            forecast(OPUS_FORECAST),
        ]
        bot = _make_bot()
        report = await pipeline.run(bot)

        assert bot.alertable_count == 0
        after_fetch = pipeline.opus_requests[1]
        assert LATE_FACT in str(after_fetch)
        assert SIMULATED in str(after_fetch)
        assert str(after_fetch[-1]).count("data:image/png;base64,") == 1
        assert "data:image/png;base64," in str(pipeline.opus_requests[2][-1])
        assert after_fetch[: len(pipeline.opus_requests[0]) - 1] == pipeline.opus_requests[0][:-1]

        assert sorted(pipeline.forecast_requests) == sorted(PEERS)
        first, second = (pipeline.forecast_requests[model] for model in PEERS)
        assert first == second
        for model in PEERS:
            prompt = pipeline.prompt(model)
            assert LATE_FACT in prompt
            assert str(pipeline.forecast_requests[model]).count("data:image/png;base64,") == 1
            for private in (OPUS_REASONING, str(OPUS_FORECAST), SIMULATED, PRIVATE_PLOT):
                assert private not in prompt
        assert report.prediction == pytest.approx((OPUS_FORECAST + 0.22 + 0.22) / 3, abs=1e-3)

    @pytest.mark.parametrize("failure", ["stalled_fetch", "api_error", "never_answers"])
    async def test_opus_failing_after_a_late_fetch_still_publishes_with_everyone(
        self, pipeline: Pipeline, monkeypatch: pytest.MonkeyPatch, failure: str
    ) -> None:
        fetch = call("fetch", url=LATE_URL)
        pipeline.opus_script = {
            "stalled_fetch": [("", fetch, call("fetch", url=STALLED_URL))],
            "api_error": [("", fetch), ValueError("provider rejected the request")],
            "never_answers": [("", fetch)],
        }[failure]
        if failure == "stalled_fetch":
            monkeypatch.setattr(forecaster, "FORECASTER_SOFT_DEADLINE", 4)
        bot = _make_bot()
        report = await pipeline.run(bot)

        assert bot._forecaster_drops == []
        assert sorted(pipeline.forecast_requests) == sorted([*PEERS, OPUS_FORECASTER.model])
        for model in pipeline.forecast_requests:
            assert LATE_FACT in pipeline.prompt(model)
        assert report.prediction == pytest.approx(0.22)

    async def test_peers_keep_their_full_deadline_when_time_is_short(
        self, pipeline: Pipeline, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With only one soft deadline left, waiting for Opus would push the peers past the wall clock."""
        monkeypatch.setattr(forecaster, "FORECASTER_SOFT_DEADLINE", 3)
        pipeline.opus_script = [("", call("fetch", url=STALLED_URL))]
        completion = ft_general_llm.acompletion

        async def slow_member(**kwargs: Any) -> Any:
            if kwargs["model"] in PEERS and "STRUCTURED FORECAST" in _messages_text(kwargs):
                await asyncio.to_thread(time.sleep, 2)  # the provider stubs make asyncio.sleep instant
            return await completion(**kwargs)

        monkeypatch.setattr(ft_general_llm, "acompletion", slow_member)
        bot = _make_bot()
        _leave_budget(monkeypatch, bot, seconds=3)
        report = await pipeline.run(bot)

        assert not {drop.model for drop in bot._forecaster_drops} & set(PEERS)
        assert sorted(set(PEERS) & set(pipeline.forecast_requests)) == sorted(PEERS)
        assert report.prediction == pytest.approx(0.22)

    @pytest.mark.parametrize("opus_answers", [True, False])
    async def test_mantic_solo(self, pipeline: Pipeline, monkeypatch: pytest.MonkeyPatch, opus_answers: bool) -> None:
        pipeline.opus_script = [
            ("", call("fetch", url=LATE_URL)),
            forecast(OPUS_FORECAST) if opus_answers else ValueError("provider rejected the request"),
        ]
        bot = _make_bot()
        bot._forecaster_llms = [OPUS_FORECASTER]
        original = bot._make_prediction

        async def predict(question: BinaryQuestion, research: str, llm: Any, *args: Any, **kwargs: Any) -> Any:
            if llm is OPUS_FORECASTER:
                raise ValueError("the single call fails too")
            return await original(question, research, llm, *args, **kwargs)

        monkeypatch.setattr(bot, "_make_prediction", predict)
        report = await pipeline.run(bot, on_mantic(_binary_question()))

        assert LATE_FACT in str(pipeline.opus_requests[1])
        if opus_answers:
            assert pipeline.forecast_requests == {}
            assert report.prediction == pytest.approx(OPUS_FORECAST)
        else:
            assert list(pipeline.forecast_requests) == [MANTIC_FALLBACK_FORECASTER.model]
            assert LATE_FACT in pipeline.prompt(MANTIC_FALLBACK_FORECASTER.model)
            assert report.prediction == pytest.approx(0.22)


@pytest.mark.asyncio
@pytest.mark.e2e
@pytest.mark.parametrize("has_sections", [True, False])
async def test_every_forecaster_gets_guidance_for_the_sections_in_the_briefing(
    pipeline: Pipeline, monkeypatch: pytest.MonkeyPatch, has_sections: bool
) -> None:
    briefing = "## News\nThe rate was 4.1 percent."
    if has_sections:
        briefing += f"\n\n{MARKET_SNAPSHOT_SECTION_HEADER}\n| market |\n\n{TS_ANCHOR_SECTION_HEADER}\nP50 4.1"
    bot = _make_bot()
    monkeypatch.setattr(bot._research, "_run_providers_parallel", AsyncMock(return_value=(briefing, [], "")))
    pipeline.opus_script = [_CANNED_NUMERIC]
    await bot.forecast_questions([_numeric_question()])

    assert len(pipeline.opus_requests) == 1
    prompts = [_messages_text({"messages": pipeline.opus_requests[0][-1:]}), *map(pipeline.prompt, PEERS)]
    for prompt in prompts:
        assert (_MARKET_READING_RULES in prompt) == has_sections
        assert (_ts_anchor_evidence_clause() in prompt) == has_sections
