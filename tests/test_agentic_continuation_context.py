from __future__ import annotations

import asyncio
from typing import Any

import pytest

from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.types import ToolOutcome
from tests.agentic_fakes import FakeLlm, loop_config, response, tool_call, tool_spec


class TestContinuationContext:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("followup_report", "max_steps", "expected_report"),
        [
            ("", 5, "The agency published a 12-point increase."),
            (
                "The subsequent report supersedes the update.",
                5,
                "The subsequent report supersedes the update.",
            ),
            (None, 4, "The agency published a 12-point increase."),
        ],
    )
    async def test_private_update_prose_is_redacted_and_yields_to_a_tool_free_report(
        self, followup_report: str | None, max_steps: int, expected_report: str
    ) -> None:
        async def search(**_: Any) -> ToolOutcome:
            return ToolOutcome(content_markdown="Source reports a 12-point increase.", status="ok")

        fake = FakeLlm(
            [
                response(
                    content="Opening private note.",
                    tool_calls=[
                        tool_call("forecast1", "private_forecast", {"question_type": "binary", "posterior_prob": 0.5})
                    ],
                ),
                response(
                    tool_calls=[tool_call("research1", "search")],
                ),
                response(
                    content="Interim private note.",
                    tool_calls=[tool_call("update1", "private_forecast", {"explanation": "tool payload secret"})],
                ),
                response(
                    "The agency published a 12-point increase. My forecast is 37%.",
                    tool_calls=[tool_call("update2", "private_forecast", {"explanation": "final tool secret"})],
                ),
                response(followup_report),
            ]
        )

        result = await run_agentic_loop(
            "system",
            "brief",
            [tool_spec("search", search)],
            loop_config(max_steps=max_steps),
            llm_call=fake,
        )

        assert len(fake.calls) == max_steps
        assert result.telemetry.steps == max_steps
        assert result.telemetry.tool_calls == 1
        assert result.continuation_context is not None
        assert result.continuation_context.messages[-1]["role"] == ("assistant" if followup_report else "user")
        assert expected_report in result.findings_markdown
        assert "37%" not in result.findings_markdown
        assert "Opening private note." not in result.findings_markdown
        assert "Interim private note." not in result.findings_markdown
        assert "tool payload secret" not in result.findings_markdown
        assert "final tool secret" not in result.findings_markdown
        if followup_report:
            assert "The agency published a 12-point increase." not in result.findings_markdown
        assert any(
            message.get("name") == "search" and "Source reports a 12-point increase." in message["content"]
            for message in result.transcript
        )

    @pytest.mark.asyncio
    async def test_new_research_calls_clear_a_private_update_report_candidate(self) -> None:
        async def search(**_: Any) -> ToolOutcome:
            return ToolOutcome(content_markdown="Search result.", status="ok")

        fake = FakeLlm(
            [
                response(
                    tool_calls=[
                        tool_call("forecast1", "private_forecast", {"question_type": "binary", "posterior_prob": 0.5})
                    ]
                ),
                response(tool_calls=[tool_call("research1", "search", {"query": "source"})]),
                response(
                    "A provisional public note.",
                    tool_calls=[tool_call("update1", "private_forecast", {"explanation": "private update"})],
                ),
                response(tool_calls=[tool_call("research2", "search", {"query": "follow up"})]),
                response(),
            ]
        )

        result = await run_agentic_loop(
            "system",
            "brief",
            [tool_spec("search", search)],
            loop_config(max_steps=5),
            llm_call=fake,
        )

        assert result.telemetry.tool_calls == 2
        assert result.findings_markdown == ""

    @pytest.mark.asyncio
    async def test_private_updates_without_research_do_not_create_a_report(self) -> None:
        result = await run_agentic_loop(
            "system",
            "brief",
            [],
            loop_config(max_steps=2),
            llm_call=FakeLlm(
                [
                    response(
                        content="Opening estimate is 91%.",
                        tool_calls=[
                            tool_call(
                                "forecast1", "private_forecast", {"question_type": "binary", "posterior_prob": 0.5}
                            )
                        ],
                    ),
                    response(
                        "The source reports a 12-point increase.",
                        tool_calls=[tool_call("update1", "private_forecast", {"explanation": "private update"})],
                    ),
                ]
            ),
        )

        assert result.telemetry.tool_calls == 0
        assert result.findings_markdown == ""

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
                        content="Opening estimate is 91%.",
                        tool_calls=[
                            tool_call(
                                "forecast1", "private_forecast", {"question_type": "binary", "posterior_prob": 0.5}
                            )
                        ],
                    )
                ]
            ),
        )

        assert result.continuation_context is not None
        assert result.continuation_context.driver_model == config.model
        assert result.continuation_context.messages == result.transcript
        assert result.continuation_context.tools_json
        assert result.findings_markdown == ""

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
