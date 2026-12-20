from unittest.mock import AsyncMock

import pytest

from metaculus_bot.research.agentic import dispatch, loop
from metaculus_bot.research.agentic.dispatch import _append_tool_messages
from metaculus_bot.research.agentic.loop_state import _LoopState, _ToolCall, _ToolExecutionResult
from metaculus_bot.research.agentic.tools import build_gap_fill_tools
from metaculus_bot.research.agentic.types import ToolOutcome
from tests.agentic_fakes import FakeLlm, loop_config, response, tool_call


class TestStoredResultCap:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["ok", "error"])
    async def test_registered_and_internal_tools(self, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
        specs = {spec.name: spec for spec in build_gap_fill_tools("topic")}
        names = list(specs)
        config = loop_config(max_result_chars=8000)
        state = _LoopState(messages=[], started_at_s=0, deadline_at_s=100)
        monkeypatch.setattr(
            dispatch,
            "_run_tool_handler",
            AsyncMock(return_value=ToolOutcome(content_markdown="x" * 20000, status=status)),
        )
        calls = [_ToolCall(str(index), name, "{}") for index, name in enumerate(names)]
        results = [await dispatch.execute_external_call(call, specs, config) for call in calls]
        _append_tool_messages(
            calls, {r.tool_call_id: r for r in results}, state=state, config=config, budget_line="\n[budget]"
        )
        assert len(state.messages) == len(names)
        assert all(len(message["content"]) <= config.max_result_chars for message in state.messages)
        assert all("truncated" in message["content"] for message in state.messages)

    def test_final_wrapper_caps_oversized_content(self) -> None:
        config = loop_config(max_result_chars=8000)
        state = _LoopState(messages=[], started_at_s=0, deadline_at_s=100)
        call = _ToolCall("1", "run_python", "{}")
        result = _ToolExecutionResult(
            tool_call_id="1",
            tool_name="run_python",
            content="x" * 20000,
            outcome=ToolOutcome(content_markdown="large output"),
        )
        _append_tool_messages(
            [call],
            {call.id: result},
            state=state,
            config=config,
            budget_line="\n[budget]",
        )
        assert len(state.messages[0]["content"]) <= config.max_result_chars

    @pytest.mark.asyncio
    async def test_real_python_output_is_capped_in_transcript(self, monkeypatch: pytest.MonkeyPatch) -> None:
        llm = FakeLlm(
            [
                response(tool_calls=[tool_call("python", "run_python", {"code": "print('x' * 20000)"})]),
                response("done"),
            ]
        )
        config = loop_config(max_result_chars=2000, wall_deadline_s=10)
        result = await loop.run_agentic_loop("system", "brief", build_gap_fill_tools("topic"), config, llm_call=llm)
        assert result.continuation_context is not None
        await result.continuation_context.cleanup()
        python_message = next(message for message in result.transcript if message.get("tool_call_id") == "python")
        assert len(python_message["content"]) <= config.max_result_chars
        assert "truncated" in python_message["content"]
