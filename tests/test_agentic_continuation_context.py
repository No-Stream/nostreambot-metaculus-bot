from __future__ import annotations

import asyncio
from typing import Any

import pytest

from metaculus_bot.research.agentic.loop import run_agentic_loop
from tests.agentic_fakes import FakeLlm, loop_config, response, tool_call, tool_spec


class TestContinuationContext:
    @pytest.mark.asyncio
    async def test_context_is_available_after_a_private_forecast_step(self) -> None:
        config = loop_config(max_steps=1)
        result = await run_agentic_loop(
            "system",
            "brief",
            [],
            config,
            llm_call=FakeLlm(
                [
                    response(
                        tool_calls=[
                            tool_call(
                                "forecast1", "private_forecast", {"question_type": "binary", "posterior_prob": 0.5}
                            )
                        ]
                    )
                ]
            ),
        )

        assert result.continuation_context is not None
        assert result.continuation_context.driver_model == config.model
        assert result.continuation_context.messages == result.transcript
        assert result.continuation_context.tools_json

    @pytest.mark.asyncio
    async def test_deadline_supplies_a_result_for_cancelled_tool_calls(self) -> None:
        async def stalled(**_: Any) -> None:
            await asyncio.Event().wait()

        config = loop_config(wall_deadline_s=0.05, conclude_threshold_s=0.001)
        fake = FakeLlm(
            [
                response(
                    tool_calls=[
                        tool_call("forecast1", "private_forecast", {"question_type": "binary", "posterior_prob": 0.5})
                    ]
                ),
                response(tool_calls=[tool_call("fetch1", "fetch")]),
            ]
        )
        result = await run_agentic_loop(
            "system", "brief", [tool_spec("fetch", stalled, timeout_s=5)], config, llm_call=fake
        )

        assert result.telemetry.deadline_hit
        assert result.continuation_context is not None
        cancelled_fetch = next(
            message
            for message in result.continuation_context.messages
            if message.get("role") == "tool" and message.get("tool_call_id") == "fetch1"
        )
        assert cancelled_fetch["name"] == "fetch"
        assert cancelled_fetch["content"]

    @pytest.mark.asyncio
    async def test_step_limit_does_not_end_with_an_unanswered_nudge(self) -> None:
        result = await run_agentic_loop(
            "system", "brief", [], loop_config(max_steps=1), llm_call=FakeLlm([response(content="thinking")])
        )
        assert result.continuation_context is not None
        assert result.continuation_context.messages[-1] == {"role": "assistant", "content": "thinking"}
