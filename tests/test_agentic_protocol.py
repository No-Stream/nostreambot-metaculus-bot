from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from metaculus_bot.research.agentic import loop
from metaculus_bot.research.agentic.loop_state import _LoopState
from metaculus_bot.research.agentic.protocol import Finalization, SimpleProtocol
from metaculus_bot.research.agentic.types import ToolOutcome
from tests.agentic_fakes import FakeLlm, loop_config, prior_call, response, tool_call, tool_spec


@pytest.mark.asyncio
class TestProtocolSeam:
    async def test_default_protocol_returns_opening_forecast(self) -> None:
        update = tool_call("update", "private_forecast", {"question_type": "binary", "posterior_prob": 0.8})
        llm = FakeLlm([response(tool_calls=[prior_call()]), response(tool_calls=[update]), response("report")])
        result = await loop.run_agentic_loop("system", "brief", [], loop_config(), llm_call=llm)
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()
        assert result.pre_research_forecast is not None
        assert result.pre_research_forecast["posterior_prob"] == 0.375

    async def test_text_turn_nudge_continues_once(self) -> None:
        class Nudge(SimpleProtocol):
            def on_text_turn(self, state: _LoopState, text: str) -> str | None:
                return "use tools" if state.telemetry.steps == 1 else super().on_text_turn(state, text)

        llm = FakeLlm([response("first"), response("second")])
        result = await loop.run_agentic_loop("system", "brief", [], loop_config(), llm_call=llm, protocol=Nudge())
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()
        assert len(llm.calls) == 2
        assert result.raw_messages[-2] == llm.calls[1]["messages"][-1] == {"role": "user", "content": "use tools"}

    async def test_should_stop_ends_loop(self) -> None:
        class Stop(SimpleProtocol):
            def should_stop(self, state: _LoopState) -> bool:
                return state.telemetry.pre_forecast == "recorded"

        llm = FakeLlm([response(tool_calls=[prior_call()]), response("unused")])
        result = await loop.run_agentic_loop("system", "brief", [], loop_config(), llm_call=llm, protocol=Stop())
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()
        assert len(llm.calls) == 1
        assert result.telemetry.steps == 1

    async def test_finalize_controls_interruption_note_and_continuation_messages(self) -> None:
        class Custom(SimpleProtocol):
            def finalize(self, state: _LoopState) -> Finalization:
                return Finalization("findings", None, state.messages[:2])

            def archive(self) -> dict[str, Any]:
                return {"saved": True}

        llm = FakeLlm([response(tool_calls=[prior_call()])])
        result = await loop.run_agentic_loop(
            "system", "brief", [], loop_config(max_steps=1), llm_call=llm, protocol=Custom()
        )
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()
        assert result.continuation_context.messages == llm.calls[0]["messages"]
        assert result.raw_messages[-1]["role"] == "tool"
        assert result.findings_markdown == "findings"
        assert result.protocol_archive == {"saved": True}

    async def test_tool_observer_sees_each_executed_call(self) -> None:
        outcome = ToolOutcome(content_markdown="page")
        fetch = AsyncMock(return_value=outcome)
        observe = Mock()
        args = {"url": "https://example.org"}
        calls = [prior_call(), tool_call("1", "fetch", args), tool_call("2", "fetch", {"url": "https://example.net"})]
        llm = FakeLlm([response(tool_calls=calls), response("report")])
        result = await loop.run_agentic_loop(
            "system",
            "brief",
            [tool_spec("fetch", fetch)],
            loop_config(max_tool_calls=1),
            llm_call=llm,
            tool_observer=observe,
        )
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()
        fetch.assert_awaited_once_with(**args)
        observe.assert_called_once_with("fetch", args, outcome)
