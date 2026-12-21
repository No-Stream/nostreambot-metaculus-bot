from __future__ import annotations

import asyncio
import json
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.constants import CONTINUATION_MAX_PYTHON_CALLS, CONTINUATION_MAX_STEPS
from metaculus_bot.forecaster import ContinuationForecaster, PeerHandoff
from metaculus_bot.llm_configs import OPUS_FORECASTER
from metaculus_bot.llm_retry import invoke_with_broad_retry
from metaculus_bot.member_forecast import continuation_cache_usage
from metaculus_bot.research.agentic import python_tool
from metaculus_bot.research.agentic.types import ContinuationContext, ToolOutcome
from metaculus_bot.research.workspace import PythonWorkspace
from metaculus_bot.time_budget import QuestionTimeBudget
from tests.agentic_fakes import FakeLlm, response, tool_call
from tests.pipeline_test_helpers import make_e2e_bot, make_real_binary_question


class TestContinuationCacheTelemetry:
    @pytest.mark.asyncio
    async def test_non_python_call_is_rejected_and_next_turn_recovers(self):
        transport = FakeLlm(
            [
                response(tool_calls=[tool_call("call", "fetch", {"url": "https://example.com"})]),
                response(content="forecast"),
            ]
        )
        context = ContinuationContext([], [], transport, "driver")
        assert await ContinuationForecaster("driver", context).invoke("question") == "forecast"
        assert transport.calls[1]["messages"][-1]["tool_call_id"] == "call"
        assert "status: error" in transport.calls[1]["messages"][-1]["content"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["python_cap", "step_cap", "wall"])
    async def test_limits_and_timeout_trigger_fallback(self, failure, monkeypatch):
        temp_dir = tempfile.TemporaryDirectory()
        directory = Path(temp_dir.name)
        workspace = PythonWorkspace(directory)
        name = "fetch" if failure == "step_cap" else "run_python"
        code = "import time; time.sleep(30)" if failure == "wall" else "print(1)"
        transport = FakeLlm(
            [response(tool_calls=[tool_call(str(i), name, {"code": code})]) for i in range(CONTINUATION_MAX_STEPS)]
        )
        context = ContinuationContext([], [], transport, OPUS_FORECASTER.model, workspace, temp_dir)
        monkeypatch.setattr("metaculus_bot.forecaster.FORECASTER_SOFT_DEADLINE", 4.0 if failure == "wall" else 600)
        bot = make_e2e_bot(AggregationStrategy.MEAN, min_forecasters_to_publish=1)
        budget = QuestionTimeBudget(
            total_s=5 if failure == "wall" else 60,
            started_at=asyncio.get_running_loop().time(),
            close_time=None,
            close_limited=True,
        )

        async def predict(_question, _research, llm, _chart, *, peer_images=()):
            if isinstance(llm, ContinuationForecaster):
                return await llm.invoke("question")
            return "fallback"

        try:
            with (
                patch.object(bot, "_make_prediction", side_effect=predict),
                patch.object(python_tool, "run_python", new=AsyncMock(wraps=python_tool.run_python)) as run_python,
            ):
                result = await bot._continuation_with_fallback(
                    make_real_binary_question(),
                    "research",
                    OPUS_FORECASTER,
                    context=context,
                    peers=PeerHandoff(lambda: ("research", None, ()), hold=True),
                    time_budget=budget,
                    chart_b64=None,
                )
            assert result == "fallback"
            if failure == "python_cap":
                assert run_python.await_count == CONTINUATION_MAX_PYTHON_CALLS
        finally:
            await context.cleanup()
        assert not directory.exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("arguments", ["{", "[]", "{}", '{"code":"print(1)","unknown":1}'])
    async def test_invalid_python_arguments_allow_retry(self, tmp_path, arguments):
        call = tool_call("bad", "run_python", {})
        call.function.arguments = arguments
        transport = FakeLlm([response(tool_calls=[call]), response(content="forecast")])
        context = ContinuationContext([], [], transport, "driver", workspace=PythonWorkspace(tmp_path))
        assert await ContinuationForecaster("driver", context).invoke("question") == "forecast"
        assert "status: error" in transport.calls[1]["messages"][-1]["content"]

    @pytest.mark.asyncio
    async def test_python_timeout_goes_back_to_the_model_which_recovers(self, tmp_path, monkeypatch):
        transport = FakeLlm(
            [
                response(tool_calls=[tool_call("slow", "run_python", {"code": "import time; time.sleep(5)"})]),
                response(content="forecast"),
            ]
        )
        context = ContinuationContext([], [], transport, "driver", workspace=PythonWorkspace(tmp_path))
        monkeypatch.setattr("metaculus_bot.forecaster.PYTHON_TIMEOUT_S", 0.2)
        assert await ContinuationForecaster("driver", context).invoke("question") == "forecast"
        reply = transport.calls[1]["messages"][-1]
        assert reply["tool_call_id"] == "slow"
        assert "status: error" in reply["content"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_file", [True, False])
    async def test_python_turn_replays_thinking_and_accumulates_usage(self, tmp_path, with_file):
        workspace = PythonWorkspace(tmp_path)
        calls = []
        tool_schema = [{"name": "run_python"}]
        code = "print(2 + 3)"
        values = (2, 3)
        if with_file:
            body = "\n".join(map(str, values)).encode() + b"\n"
            filename = workspace.save("https://example.com/data.csv", body, "text/csv")
            assert filename is not None
            code = f"print(sum(map(int, open({filename!r}))))"
        arguments: dict[str, Any] = {"code": code}
        thinking = [{"type": "thinking", "thinking": "reason", "signature": "signed"}]

        async def llm_call(messages, tools_json):
            calls.append((list(messages), tools_json))
            if len(calls) == 1:
                message = {
                    "content": None,
                    "thinking_blocks": thinking,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "run_python", "arguments": json.dumps(arguments)},
                        }
                    ],
                }
            else:
                message = {"content": "forecast"}
            return {"choices": [{"message": message}], "usage": {"cache_read_input_tokens": 3}}

        context = ContinuationContext(
            [],
            tool_schema,
            llm_call,
            "driver",
            workspace=workspace,
        )
        usage = {"cache_read_tokens": 0, "cache_write_tokens": 0}
        token = continuation_cache_usage.set(usage)
        try:
            assert await ContinuationForecaster("driver", context).invoke("question") == "forecast"
        finally:
            continuation_cache_usage.reset(token)
            await context.cleanup()
        assert all(tools is tool_schema for _, tools in calls)
        assert calls[1][0][-2]["thinking_blocks"] == thinking
        assert calls[1][0][-1]["tool_call_id"] == "c1"
        assert calls[1][0][-1]["content"].splitlines()[-1] == str(sum(values))
        assert usage["cache_read_tokens"] == 6

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("usage", "expected"),
        [
            (
                {"prompt_tokens_details": {"cached_tokens": 31, "cache_write_tokens": 47}},
                {"cache_read_tokens": 31, "cache_write_tokens": 47},
            ),
            (
                {"cache_read_input_tokens": 53, "cache_creation_input_tokens": 59},
                {"cache_read_tokens": 53, "cache_write_tokens": 59},
            ),
        ],
    )
    async def test_continuation_usage_shapes_reach_member_telemetry(
        self, usage: dict[str, Any], expected: dict[str, int]
    ) -> None:
        async def llm_call(
            messages: list[dict[str, Any]],
            tools_json: list[dict[str, Any]] | None,
            /,
        ) -> Any:
            del messages, tools_json
            return {"choices": [{"message": {"content": "forecast"}}], "usage": usage}

        context = ContinuationContext(messages=[], tools_json=[], llm_call=llm_call, driver_model="claude-opus-5.5")
        token_usage = {"cache_read_tokens": 0, "cache_write_tokens": 0}
        token = continuation_cache_usage.set(token_usage)
        try:
            result = await ContinuationForecaster("claude-opus-5.5", context).invoke("question")
        finally:
            continuation_cache_usage.reset(token)

        assert result == "forecast"
        assert token_usage == expected


class TestContinuationRetry:
    @pytest.mark.asyncio
    async def test_retry_resumes_messages_and_preserves_python_cap(self, tmp_path, monkeypatch):
        monkeypatch.setattr("metaculus_bot.forecaster.CONTINUATION_MAX_PYTHON_CALLS", 2)
        snapshots = []
        schemas = []
        schema = [{"name": "run_python"}]

        async def transport(messages, tools_json):
            snapshots.append(deepcopy(messages))
            schemas.append(tools_json)
            turn = len(snapshots)
            if turn == 3:
                raise RuntimeError("transient")
            if turn <= 5:
                return response(tool_calls=[tool_call(str(turn), "run_python", {"code": "print(1)"})])
            return response(content="forecast")

        run = AsyncMock(return_value=ToolOutcome(content_markdown="1", status="ok", method="internal"))
        monkeypatch.setattr(python_tool, "run_python", run)
        context = ContinuationContext([], schema, transport, "driver", workspace=PythonWorkspace(tmp_path))
        forecaster = ContinuationForecaster("driver", context)
        result = await invoke_with_broad_retry(
            lambda: forecaster.invoke("question"), wall_timeout=10, label="test", backoffs=(0,)
        )
        assert result == "forecast"
        assert snapshots[2] == snapshots[3]
        assert all(item is schema for item in schemas)
        assert run.await_count == 2
        assert snapshots[-1][-1]["tool_call_id"] == "5"
        assert snapshots[-1][-1]["content"] != snapshots[-1][-5]["content"]

    @pytest.mark.asyncio
    async def test_failed_tool_turn_leaves_no_dangling_call(self, tmp_path, monkeypatch):
        snapshots = []

        async def transport(messages, tools_json):
            snapshots.append(deepcopy(messages))
            if len(snapshots) == 1:
                return response(tool_calls=[tool_call("one", "run_python", {"code": "print(1)"})])
            return response(content="forecast")

        monkeypatch.setattr(python_tool, "run_python", AsyncMock(side_effect=RuntimeError("interrupted")))
        context = ContinuationContext([], [], transport, "driver", workspace=PythonWorkspace(tmp_path))
        forecaster = ContinuationForecaster("driver", context)
        with pytest.raises(RuntimeError):
            await forecaster.invoke("question")
        assert await forecaster.invoke("question") == "forecast"
        assert snapshots[0] == snapshots[1]

    @pytest.mark.asyncio
    async def test_retry_rejects_different_prompt(self):
        async def transport(messages, tools_json):
            raise RuntimeError("transient")

        forecaster = ContinuationForecaster("driver", ContinuationContext([], [], transport, "driver"))
        with pytest.raises(RuntimeError):
            await forecaster.invoke("first")
        with pytest.raises(ValueError, match=r".+"):
            await forecaster.invoke("second")

    @pytest.mark.asyncio
    async def test_retry_does_not_reset_step_limit(self, monkeypatch):

        monkeypatch.setattr("metaculus_bot.forecaster.CONTINUATION_MAX_STEPS", 2)
        calls = 0
        wrapper_invocations = 0

        async def transport(messages, tools_json):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("transient")
            return response(tool_calls=[tool_call(str(calls), "fetch", {})])

        async def invoke_continuation():
            nonlocal wrapper_invocations
            wrapper_invocations += 1
            return await forecaster.invoke("question")

        forecaster = ContinuationForecaster("driver", ContinuationContext([], [], transport, "driver"))
        with pytest.raises(ValueError, match=r".+"):
            await invoke_with_broad_retry(invoke_continuation, wall_timeout=10, label="test", backoffs=(0, 0, 0))
        assert calls == 3
        assert wrapper_invocations == 2
