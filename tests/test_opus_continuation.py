import asyncio
import logging
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from forecasting_tools import GeneralLlm

import metaculus_bot.forecaster as forecaster_module
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.forecaster import ContinuationForecaster, PeerHandoff, _can_continue
from metaculus_bot.llm_configs import OPUS_FORECASTER
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.types import ContinuationContext
from metaculus_bot.research.gap_fill_stages import run_gap_fill_passes
from metaculus_bot.time_budget import QuestionTimeBudget
from tests.agentic_fakes import FakeLlm, loop_config, response, tool_call
from tests.pipeline_test_helpers import CANNED_BINARY_REASONING, make_e2e_bot, make_real_binary_question
from tests.test_agentic_gap_fill import BUNDLE, _happy_path_llm, _patch_loop_internals


class TestContinuationForecaster:
    @pytest.mark.asyncio
    async def test_preserves_conversation_and_tools(self) -> None:
        transport = FakeLlm([response(content="forecast")])
        messages: list[dict[str, Any]] = [{"role": "user", "content": "research"}]
        tools = [{"type": "function", "function": {"name": "search"}}]
        context = ContinuationContext(messages, tools, transport, "vendor/model")
        member = ContinuationForecaster("openrouter/vendor/model", context)

        assert await member.invoke("production prompt") == "forecast"
        assert transport.calls[0]["messages"][:-1] == messages
        assert "production prompt" in transport.calls[0]["messages"][-1]["content"]
        assert transport.calls[0]["tools"] == tools

    @pytest.mark.asyncio
    async def test_research_tool_call_returns_error_and_forecast_continues(self) -> None:
        transport = FakeLlm([response(tool_calls=[tool_call("id", "search")]), response(content="forecast")])
        context = ContinuationContext([], [], transport, "vendor/model")
        member = ContinuationForecaster("vendor/model", context)

        assert await member.invoke("production prompt") == "forecast"
        assert transport.calls[1]["messages"][-1]["tool_call_id"] == "id"
        assert transport.calls[1]["messages"][-1]["role"] == "tool"


class TestResearchResult:
    @pytest.mark.asyncio
    async def test_loop_result_reaches_gap_fill_outcome(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        transport = _happy_path_llm()
        llm_patch, tools_patch = _patch_loop_internals(transport)
        with llm_patch, tools_patch:
            outcome = await run_gap_fill_passes(
                make_real_binary_question(), BUNDLE, fast_path=False, is_benchmarking=False, time_budget=None
            )
        assert len(transport.calls) == 3
        assert outcome.v2_result is not None
        assert outcome.v2_result.continuation_context is not None
        assert "Research agent transcript" in outcome.v2_result.peer_transcript
        assert outcome.v2_result.findings in outcome.research


class TestContinuationSelection:
    def test_only_matching_driver_can_continue(self) -> None:
        context = ContinuationContext([], [], FakeLlm([]), OPUS_FORECASTER.model.removeprefix("openrouter/"))
        assert _can_continue(OPUS_FORECASTER, context)
        context.driver_model = "other/model"
        assert not _can_continue(OPUS_FORECASTER, context)


class TestContinuationFallback:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["stall", "unparseable"])
    async def test_failed_continuation_uses_real_research_with_remaining_time(
        self, failure: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        clock = [0.0]
        timeouts: list[float] = []
        real_wait = asyncio.wait

        async def controlled_wait(tasks, **kwargs):
            timeout = kwargs["timeout"]
            timeouts.append(timeout)
            if len(timeouts) == 1 and failure == "stall":
                await asyncio.sleep(0)
                clock[0] += timeout
                return set(), set(tasks)
            done, pending = await real_wait(tasks, timeout=1)
            if len(timeouts) == 1:
                clock[0] += 15
            return done, pending

        async def stalled_transport(messages, tools):
            await asyncio.Event().wait()

        transport = stalled_transport if failure == "stall" else FakeLlm([response(content="unparseable")])
        context = ContinuationContext([{"role": "user", "content": "earlier"}], [], transport, OPUS_FORECASTER.model)
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        question = make_real_binary_question()
        llm = GeneralLlm(model=OPUS_FORECASTER.model)
        prompts: list[str] = []

        async def single_call(_self, prompt):
            prompts.append(prompt)
            return CANNED_BINARY_REASONING

        monkeypatch.setattr(forecaster_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        monkeypatch.setattr(
            forecaster_module,
            "asyncio",
            SimpleNamespace(
                create_task=asyncio.create_task, wait=controlled_wait, gather=asyncio.gather, Event=asyncio.Event
            ),
        )
        monkeypatch.setattr(GeneralLlm, "invoke", single_call)
        monkeypatch.setattr("metaculus_bot.value_extraction.parse_structured", AsyncMock(side_effect=ValueError("bad")))
        caplog.set_level(logging.INFO)
        budget = cast(QuestionTimeBudget, SimpleNamespace(remaining_s=lambda: 500.0 - clock[0]))
        with patch.object(bot, "_get_notepad", return_value=Mock(total_predictions_attempted=0)):
            prediction = await bot._continuation_with_fallback(
                question,
                "bundle",
                llm,
                context=context,
                peers=PeerHandoff(lambda: ("bundle and transcript", None, ()), hold=True),
                time_budget=budget,
                chart_b64=None,
            )
        assert prediction.prediction_value == pytest.approx(0.22)
        assert "bundle and transcript" in prompts[0]
        assert timeouts == [300.0, 200.0 if failure == "stall" else 485.0]
        assert any("forecast_method=fallback" in record.getMessage() for record in caplog.records)

    @pytest.mark.asyncio
    async def test_both_attempts_failing_record_the_fallback_drop(self) -> None:
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        llm = GeneralLlm(model=OPUS_FORECASTER.model)
        bot._forecaster_llms = [llm]
        question = make_real_binary_question()
        budget = bot._build_time_budget(question)
        context = ContinuationContext([], [], FakeLlm([]), llm.model)
        with patch.object(bot, "_make_prediction", new=AsyncMock(side_effect=ValueError("failure"))):
            task = bot._continuation_with_fallback(
                question,
                "research",
                llm,
                context=context,
                peers=PeerHandoff(lambda: ("research", None, ()), hold=True),
                time_budget=budget,
                chart_b64=None,
            )
            assert question.id_of_question is not None
            valid, errors, _ = await bot._gather_predictions_with_wall_clock([task], question.id_of_question, budget)
        assert not valid
        assert errors
        assert bot._forecaster_drops[0].cause == "continuation_fallback"


class TestLoopExitCause:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("reply", "expected"),
        [
            (RuntimeError("failed"), "error"),
            (response("complete"), "briefing_only"),
            (response(tool_calls=[tool_call("last", "fetch")]), "step_limit"),
            (response(), "empty"),
        ],
    )
    async def test_distinguishes_loop_exits(self, reply, expected):
        result = await run_agentic_loop("system", "brief", [], loop_config(max_steps=1), llm_call=FakeLlm([reply]))
        assert result.telemetry.stop_reason == expected
        if result.continuation_context is not None:
            await result.continuation_context.cleanup()
